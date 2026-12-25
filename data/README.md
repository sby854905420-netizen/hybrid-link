# Input contract

To generate an example without credentials or downloads, run `python3 examples/catalog.py` from the repository root. Inspect `run/example/` and pass `--input-dir run/example --dataset BIRD` to select its SQLite profile. The example does not contain benchmark questions.

## Custom catalog

- `db_info.json` is an array of objects with unique string `db_id`, ordered `table_names` and parallel `column_names`, `column_types` and `column_descriptions`. Each column is a pair of zero-based table index and name. An optional wildcard entry uses `[-1,"*"]`. Supply `primary_keys`, `foreign_keys` as column indices and index pairs, plus `sample_rows` keyed by table when available. HybridLink requires at least five candidate databases.
- `questions.json` is a nonempty array of objects containing `question`, optional unique string `id` and optional `external_knowledge`. Provide a different file with `--questions` or a single string with `--question`. Do not include labels, database answers or gold SQL in these objects.
- Single-Prompt requires `summaries.json` mapping every database ID to a nonempty description. LiveSQLBench requires `knowledge.json` mapping every database to its public knowledge records.
- SQLite AutoLink requires `databases/<db_id>.sqlite` for each database. The [example generator](../examples/catalog.py) creates these files. LiveSQLBench AutoLink uses the fixed Large snapshot and does not accept a custom catalog.

## Benchmark layout

| Folder | Profile | Paper questions |
|---|---|---:|
| [BIRD](BIRD/README.md) | SQLite | 1,534 |
| [MMQA](MMQA/README.md) | SQLite | 3,128 |
| [Spider2](Spider2/README.md) | Snowflake names, AutoLink excluded | 120 |
| [LiveSQLBench](LiveSQLBench/README.md) | PostgreSQL | 331 |

For the exact paper schedule, supply the prepared snapshots locally in these directories. Raw upstream downloads need conversion to the format above. The default loader additionally checks the original order of opaque 32-character IDs, the projected catalog and the SHA-256 entries in `paper/manifest.json` for `paper/questions.json`, `paper/db_info.json` and `paper/knowledge.json`. The scorer needs `paper/targets.json`. See [cohort loading](../tool/cohort.py) and [evaluation](../docs/evaluation.md). Without those snapshots, use the custom input interface.

LiveSQLBench AutoLink needs an unprivileged Linux user, the original `databases/postgre_table_dumps_large.zip` matching the [archive checksum](../baseline/autolink/database/live_archive.py) and PostgreSQL 16.16 binaries. Set `HYBRIDLINK_PG_BIN` to the directory containing `initdb`, `pg_ctl` and `postgres`. The default directory is `tool/cache/postgres16/usr/lib/postgresql/16/bin`. The first run restores the template under `tool/cache/postgres-data`. Each run creates a private Unix socket and serves read-only queries.
