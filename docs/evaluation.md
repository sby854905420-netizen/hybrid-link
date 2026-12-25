# Evaluation and archived experiments

The [evaluator](../evaluation/) accepts all seven method IDs. It measures database selection separately from schema linking. FR-T and FR-C are full-recall rates over required tables and columns. P-T is table precision. R-C and P-C measure column recall and precision. Efficiency includes per-phase elapsed time, calls and tokens. A cross-database AutoLink result has no single selected database, so database accuracy does not apply.

After a complete benchmark run, score its prediction file against the [prepared targets](../data/README.md). The scorer checks every question and ID in paper order. The following path assumes the tag `study`.

```bash
.venv/bin/python -m evaluation run/experiments/study/BIRD/hybridlink/seed_10619609/prediction.json
```

Custom questions, the demo and limited runs have no matching full benchmark targets. For a synthetic scoring example see [the metric tests](../evaluation/tests/test_evaluation.py).

Replaying the nine paired interventions, recomputing the full paper reports and checking the historical migration require the original private run ledger, manifests, predictions and evidence. Those commands use the archived `run/` layout, independently of live `run/experiments/` outputs. Run them only when the corresponding archive is present. PDF export also requires Playwright Chromium and Poppler utilities.

```bash
.venv/bin/python -m hybridlink.ablation
.venv/bin/python -m evaluation
.venv/bin/python -m evaluation.aggregate
.venv/bin/python -m evaluation.matched_tables
.venv/bin/python -m evaluation.tables
.venv/bin/python -m evaluation.verify
```
