# BM25 Top 20

Houming Chen and H. V. Jagadish, [From Research Questions to Columns: Operationalization-Aware Data Discovery](https://arxiv.org/abs/2608.04536), 2026. The [OADD-Bench retrieval code](https://github.com/umich-dbgroup/OADD-Bench/blob/cb60f8951075980ff8c76d3e95f201d11de6030d/Methods/retrieval.py#L288-L323) supplies the field weighting. For the scoring function see S. Robertson and H. Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019), 2009.

HybridLink revision `78f590d` adapted group retrieval to selecting a database and then columns. The current MDBLink version uses SQLite FTS5 with weights 2, 3, 1.5 and 0.5 for column name, column description, value description and table name. The study caps the output at 20 physical columns.

[Adapter](adapter.py) from `MDBLink/baseline/bm25/adapter.py` · [two-stage retrieval](../../tool/retrieval.py) · [run entry](../../tool/retrieval_runner.py)
