# Lab records for Ortho-Loc

Copies of the research-lab records that document this algorithm (source of truth: the private `research-lab` repo; paths inside these files refer to that workstation).

| path | content |
|---|---|
| `knowledge/card.md` | algorithm card: pipeline, parameters, results, pitfalls |
| `knowledge/impl.md` | implementation: code map, venv, weights sha256, CLI with tuned flags |
| `knowledge/open_questions.md` | open research questions |
| `SKILL.md` | agent skill used to consult on Ortho-Loc |
| `claims/C-0146…C-0152.yaml`, `claims/H-0017.yaml` | lab claims (all *preliminary*) and the driving hypothesis, with evidence pointers |
| `work-cards/`, `work-logs/` | task cards and detailed work logs of every Ortho-Loc session (main study, Munich, GitHub, deck, skill, generalization, this sync) |
| `paper_aerial-imagery-lidar-loc.meta.yaml` | metadata of the related paper (the PDF/text are not redistributed) |

Not here (by design): Boreas raw scans, the Toronto test split, trained weights (`seg_model.pt`, sha256 in `knowledge/impl.md`), large generated data (`data/`, ~25 GB).
