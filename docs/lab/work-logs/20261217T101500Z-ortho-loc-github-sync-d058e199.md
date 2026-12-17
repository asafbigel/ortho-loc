# Log: 20261217T101500Z-ortho-loc-github-sync-d058e199
Central card: [card](/home/asafb2/WORKSPACE-INDEX/work/items/20261217T101500Z-ortho-loc-github-sync-d058e199.md)

- 2026-12-17T10:09:39Z: start. Diff source (experiments/ortho_loc) vs publish clone via rsync -c. Merge style.css/explorer.js/export_static_demo.py 3-way (base = publish commits 645822d/09861f1). Vendor Trajectory (boreas_prepare, unpublished repo) as fallback in ortholoc/. Add lab docs (knowledge pack, SKILL, work logs/cards, claims) under docs/lab/.
- 2026-12-17T10:12:03Z: done. Pushed 95a0447 (+ records commit). Verified: rsync -c source→clone empty except live log; all code/doc paths present in remote tree; live server smoke test on tum OK; vendored Trajectory transforms identical.
  Re-sync: rsync -rc --exclude data/ --exclude .venv/ --exclude __pycache__/ --exclude '*.pyc' --exclude /.gitignore experiments/ortho_loc/ ~/projects/ortho-loc-publish/ ; then copy docs/lab sources (knowledge/algorithms/ortho-loc, .github/skills/ortho-loc, docs/ai-work/*ortho*, work items *ortho*, claims C-0146..0152, H-0017). Push must use the asafbigel gh account (gh auth token --user asafbigel), not the active GH_TOKEN.
