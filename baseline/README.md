# Baseline sources

The experiment names and budgets follow the final MDBLink paper matrix. Each link leads to the paper, source code and local changes for one baseline.

| Method | Source to cite | Adaptation in this study |
|---|---|---|
| [BM25 Top 20](bm25/README.md) | Chen and Jagadish, OADD-Bench. Robertson and Zaragoza for BM25. | Two-stage database and column retrieval |
| [Embedding Top 20](embedding/README.md) | Zhang et al., Qwen3 Embedding | Project retrieval control with a frozen encoder |
| [SXFMR](sxfmr/README.md) | Wang et al., DBCopilot, Table 3. Reimers and Gurevych for Sentence-BERT. | Global retrieval of 20 tables |
| [Single-Prompt](single_prompt/README.md) | Project-built school baseline, source revision documented | Two separate prompts, one for each stage |
| [LinkAlign](linkalign/README.md) | Wang, Liu and Yang, EMNLP 2025 | Pinned author procedure and a shared generation endpoint |
| [AutoLink](autolink/README.md) | Wang et al., AutoLink | Global index and read-only SQL exploration across databases |

The project uses `link` as the original method ID for LinkAlign. Each method uses the same ordered, opaque question IDs. Only the evaluator opens the paper targets. See [the study protocol](../hybridlink/protocol.json) and [the experiment matrix](../README.md#experiment-matrix).
