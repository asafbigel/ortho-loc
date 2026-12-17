"""Small CPU-only regression tests; no real-world datasets or model weights."""
import math
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from ortholoc import match, ndt


class MatchTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_fft_matches_direct_cross_correlation(self):
        g = torch.Generator().manual_seed(14)
        m = torch.randn(2, 11, 13, generator=g)
        s = torch.randn(3, 2, 5, 5, generator=g)
        w = torch.tensor([3., 1.])
        expected = F.conv2d((m * w[:, None, None])[None], s)[0]
        torch.testing.assert_close(match.correlate(m, s, w), expected, atol=2e-5, rtol=1e-5)

    def test_rotation_sign(self):
        b = torch.zeros(1, 16, 16)
        b[0, 7, 11] = 1
        out = match.rotate_bev(b, torch.tensor([math.pi / 2]))[0, 0]
        # A point to the east of the sensor moves north at positive yaw.
        self.assertEqual(np.unravel_index(int(out.argmax()), out.shape), (4, 7))

    def test_constant_map_has_no_yaw_preference(self):
        b = torch.zeros(2, 160, 160)
        b[0, 80, 120] = 1000
        y = torch.tensor([0., math.pi / 8, math.pi / 4, math.pi / 2])
        rotated = match.rotate_bev(b, y)
        torch.testing.assert_close(rotated.sum((-2, -1)), b.sum((-2, -1)).expand(4, -1))
        m = torch.full((2, 162, 162), -1.)
        scores = match.correlate(m, rotated, torch.ones(2))
        torch.testing.assert_close(scores, torch.full_like(scores, -1000.), atol=1e-3, rtol=1e-5)

    def test_one_stage_rank_sum_does_not_double_score(self):
        b = np.zeros((3, 80, 80), np.float32)
        b[0, 40, 40] = 1
        m = match.MapLayers(torch.full((3, 90, 90), -1.), 1., -45., 45.)
        prior = match.Prior(0., 0., 1., 0., 0.)
        kwargs = dict(w=(1., 0., 0.), k=1, bevs={1.: b})
        a = match.localize(None, prior, [(m, 2.)], rank="coarse", **kwargs)
        z = match.localize(None, prior, [(m, 2.)], rank="sum", **kwargs)
        self.assertAlmostEqual(a["score"], z["score"], places=5)


class NDTTests(unittest.TestCase):
    def test_empty_level_is_no_evidence(self):
        level = ndt.Level(dict(keys=np.empty(0, np.int64),
                               mean=np.empty((0, 3)), inv=np.empty((0, 3, 3))), 1.)
        points = np.ones((12, 3))
        ids, hit = level.lookup(points)
        self.assertEqual(len(ids), len(points))
        self.assertFalse(hit.any())
        self.assertEqual(level.score(points), 0.)
        pose, iters = level.refine(points, np.eye(4), 5)
        np.testing.assert_array_equal(pose, np.eye(4))
        self.assertEqual(iters, 0)


if __name__ == "__main__":
    unittest.main()
