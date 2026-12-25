# SXFMR · 20 tables

Tianshu Wang et al., [DBCopilot: Natural Language Querying over Massive Databases via Schema Routing](https://arxiv.org/pdf/2312.03463#page=8), EDBT 2025, Table 3, zero-shot SXFMR comparison. For the embedding approach see Nils Reimers and Iryna Gurevych, [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/), EMNLP-IJCNLP 2019.

The [DBCopilot code](https://github.com/tshu-w/DBCopilot/tree/17a75d46008e1935854b4f03bece8cf6079797ab) used a larger table budget. HybridLink adapted this comparison to 20 global table hits with frozen `all-mpnet-base-v2`. Only the question is encoded. The database with the highest mean hit score wins. Its retrieved tables contribute all physical columns. The column count can exceed 20.

[Implementation](__init__.py) and [runner](runner.py) from `MDBLink/scripts/sxfmr/` and `MDBLink/scripts/q4_sxfmr.py`, originally ported from `HybridLink/baselines/sxfmr/`. [License](LICENSE)
