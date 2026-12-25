# Single-Prompt

**Project-built baseline.** The source is the school version at revision `68e9a012f54a67d98bf23272fdfb9a15db27dc92`, in `Baseline/baseline_database_retrieval.py` and `Baseline/baseline_schema_linking.py`. No separate research paper is attributed to this method.

The Qwen4 implementation in `MDBLink/mdb_link/qwen4_linking.py` supplies the [adapter](adapter.py). It first selects one database from all summaries, then selects columns from that database's complete schema. Each stage uses one prompt. There is no separate table selector or fallback to the gold database. An invalid first selection stops the second request. Context overflows retain actual usage and count as empty schema predictions.

[Database summaries](baseline_database_retrieval.py) · [database prompt](templates/qwen4/single_database.txt) · [column prompt](templates/qwen4/single_column.txt) · [shared renderer](../../tool/selection_contract.py)
