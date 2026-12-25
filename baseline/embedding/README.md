# Embedding Top 20

Yanzhao Zhang et al., [Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models](https://arxiv.org/abs/2506.05176), 2025.

The citation covers the encoder. The two-stage Top 20 control was designed in the project. It uses the same retrieval task and fields as BM25. It embeds complete columns in chunks with `Qwen/Qwen3-Embedding-0.6B`, pools at the last token, normalizes the vectors and weights chunks by column count. Cosine retrieval selects one database and up to 20 columns.

[Adapter](adapter.py) from `MDBLink/baseline/embedding/adapter.py` · [retriever](../../tool/retrieval.py) · [encoder](../../tool/llm/embedding_model_loader.py)
