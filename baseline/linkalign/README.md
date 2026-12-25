# LinkAlign

Yihan Wang, Peiyu Liu and Xin Yang, [LinkAlign: Scalable Schema Linking for Real-World Large-Scale Multi-Database Text-to-SQL](https://aclanthology.org/2025.emnlp-main.51/), EMNLP 2025.

[Author code](https://github.com/Satissss/LinkAlign/tree/c036f38e0930843de9f000bf69b0bf79df79733a) at revision `c036f38e0930843de9f000bf69b0bf79df79733a`. The [loader](q4_upstream.py) verifies the four files in [upstream](upstream/) before extracting the required definitions. The upstream entry point is never invoked. Set `LINKALIGN_ROOT` only to use a separate copy of the same revision.

The study retains multi-database localization, the author-defined size thresholds, filtering, additional retrieval and fixed subsampling. Qwen4 Low supplies generation. BGE vectors and LlamaIndex semantics drive retrieval. The original final-generation option stays off. The source adapters are `MDBLink/baseline/link/q4_upstream.py` and `MDBLink/baseline/link/adapter.py`. The original prediction ID is `link`.
