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

## Current ablations

Use identical question positions and the same three root seeds for every paired comparison. Compare each variant to dense routing, V1 prompts and Top-9/30. The archived four-channel replay keeps its original labels, which differ from the current D1.

| ID | Intervention | Reuse |
|---|---|---|
| D1 | Add BM25 to database retrieval and fusion | Share downstream outputs for identical routes |
| D2 | Use BM25 alone for retrieval with reranking | Same rule as D1 |
| D3 | Skip database reranking | Take the first dense candidate |
| T1 | Disable one-hop expansion | Reuse unchanged pools |
| T2 | Top-K tables, K from LLM | Replace the selection with the first K candidates, then complete bridges |
| T3 | Disable bridge completion | Use the selected tables directly |
| C1 | Disable column pruning | Apply key completion to the candidate columns |
| C2 | Disable key completion | Use the pruned columns |
| C3 | Disable both | Use the candidate columns |

The [intervention helpers](../evaluation/interventions.py) compute T1–T3 inputs and replay C1–C3 from stage outputs. A changed table list requires a new column prediction with the paired call index. FR-T and P-T refer to the table stage. Score columns after the variant's key rule and empty-table removal. A wrong database contributes zero to quality. Dropping these calls cannot provide full-cohort cost estimates.
