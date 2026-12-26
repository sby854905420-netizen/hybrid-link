# AV-SQL v2 on a linked schema

Run from the repository root after [single-GPU setup](../docs/deployment.md). This adaptation of [AV-SQL](https://arxiv.org/abs/2604.07041) uses one intermediate query, a plan, SQL synthesis and review. No additional training is needed. A retry can repair invalid intermediate or final SQL. The reviewer can keep the answer or supply a replacement.

Use a fresh linking tag. The SQL reader checks the HybridLink seal, seed, dense router, V1 prompt and Top-9/30 parameters. It never expands the predicted schema. The first command below assumes a completed BIRD experiment tagged `study` and prints a preview without making requests. The second command **incurs OpenRouter charges**. Set OPENROUTER_API_KEY in the environment. The last command scores the generated subset locally.

```bash
.venv/bin/python -B 'SQL Generation/run.py' --dataset BIRD --linking-tag study --seed 10619609 --show-prompt
.venv/bin/python -B 'SQL Generation/run.py' --dataset BIRD --linking-tag study --seed 10619609 --generate --tag study_sql
.venv/bin/python -B 'SQL Generation/evaluate.py' --linking-tag study --tag study_sql
```

Use `--method` for other linking methods. Use `--start` and `--limit` to specify the zero-based range. The default is one question. For generation on custom data, supply the same `--input-dir` and question source as the upstream run. Evaluation requires the full benchmark input order and local reference files. Keep a distinct SQL tag for each linking tag and configuration.

| Dataset and templates | Dialect | Execution |
|---|---|---|
| [BIRD](prompts/BIRD.md) and [MMQA](prompts/MMQA.md) | SQLite | Read-only authorization callback |
| [LiveSQLBench Large](prompts/LiveSQLBench.md) | PostgreSQL | Restricted views on the prepared local snapshot |
| [Spider2-Snow](prompts/Spider2.md) | Snowflake | Use `--static` for generation without feedback or EX |

The renderer includes hints, knowledge and nested fields when available. Functions are checked per dialect. Every input to a function must also resolve within the linked scope. SQL-only timing and input/output tokens cover all generation rounds. EX requires the correct database and matching execution results, respecting duplicates and requested row order. Failed references are excluded. No benchmark database, reference SQL or credentials are distributed.

SQLite evaluation uses `gold_sql.json` keyed by original ID plus the paper ID map. LiveSQLBench evaluation uses the separately supplied Large v1 reference file under `data/LiveSQLBench/private/`, checked in [live_score.py](live_score.py). See the [input guide](../data/README.md) for benchmark preparation. Export the templates with `.venv/bin/python -B 'SQL Generation/export_prompts.py'`. Run offline tests with `.venv/bin/python -B -m unittest discover -s 'SQL Generation/tests'`.
