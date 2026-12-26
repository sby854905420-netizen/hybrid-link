# Single-GPU deployment

Use the [quick start](../README.md#try-it) for a complete example. Shell commands assume the project root unless a path is given explicitly.

## Host and runtime

- Use Linux x86-64 or WSL2 with Python 3, Bash, util-linux (`flock`), SQLite FTS5, GCC and G++. The tested server used NVIDIA driver 620.73.04 with an RTX PRO 6000 Blackwell Max-Q. The Python lock supplies CUDA 13 libraries. Check host GPU visibility with `nvidia-smi`.
- Plan for at least 120 GiB of free disk for packages, models and caches. Allow additional space for datasets, temporary database copies, indexes and output. An initial run can take several minutes to compile kernels.
- `./run.sh` uses uv to create a Python 3.11 `.venv`, synchronizes [237 pinned packages](../requirements.txt) and checks their versions. If uv is missing, a [verified executable](../tool/bootstrap.py) is fetched automatically. Do not copy a virtual environment between machines.
- The project downloads pinned model revisions on demand. [Model metadata](../tool/models.py) pins the three embedding checkpoints. [The FP8 manifest](../hybridlink/checkpoint.json) covers 33 shards and seven supporting files. Use `CUDA_VISIBLE_DEVICES=0` to select a device. Change the index when another card is preferred.

## What runs where

HybridLink runs GPU retrieval, FP8 reranking and schema linking in sequence. Each stage uses a fresh process in the same environment. The router combines the mean of normalized dense column, table and database scores with the five answer probabilities at equal retrieval and model weights. Local Qwen4 Low inference measures raw A–E scores at the final answer position. It stores scores and usage without generated reasoning text. Reranking requires a vLLM memory budget of at least 68 GiB after reserved headroom. The engine shuts down before the linking process starts.

Table retrieval keeps up to nine tables per channel and query before union and one-hop expansion. Column retrieval keeps structural keys and up to 30 other columns per table, channel and query. Only these two stages use BM25. V1 selects tables and prunes columns. Bridge completion can add one table in the candidate pool. Final key completion runs within the completed table set before dropping empty tables. Change the experiment tag when migrating from older runs.

OpenRouter handles generated replies for HybridLink, Single-Prompt, LinkAlign and AutoLink. The configured model is `qwen/qwen4-35b-a3b` via `primeintellect/flex` with FP8 and provider fallback disabled. The [OpenRouter reasoning option](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) uses Low effort. HybridLink hides reasoning content in its structured selection responses. All six parameters match the [Qwen4 Thinking Mode recommendation](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8#best-practices).

| temperature | top_p | top_k | min_p | presence_penalty | repetition_penalty |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 |

Provide `OPENROUTER_API_KEY` securely at runtime or store a single key in `~/.config/openrouter/api_key` with mode 600. Prompts can include questions, schema excerpts, sample values, knowledge and SQL tool responses. Use only data authorized for that provider. Keep generated files and credentials private. Token counting, FTS5, SQL tools, file operations and offline evaluation use the CPU.

## Running and resuming

```bash
./run.sh --dataset BIRD --input-dir run/example --method embedding --tag local
./run.sh --dataset BIRD --input-dir run/example --method hybridlink --question 'Which orders have shipped?' --seed 10619609 --tag one
./run.sh --dataset MMQA --method single_prompt --limit 5 --workers 2 --seed 68092266 --tag trial
```

The first two commands require the demo catalog. The third requires a prepared MMQA snapshot. Generation incurs charges. The seeds are 10619609, 68092266 and 60285154. `--workers` controls concurrent API questions and defaults to one. `--plan` lists destinations without inspecting inputs or contacting external services.

Repeat an identical command with the same tag to resume. Output lives in `run/experiments/<tag>/<dataset>/<method>/single_run/` or `seed_<seed>/`. The final file is `prediction.json` with a matching `sealed.json`. Indexes belong to the experiment tag. Use a new tag after changing code, configurations or input. Check API billing before resuming an interrupted network call. A missing final answer or length-capped router response is recorded as a failed sample.

## Verification scope

The single-GPU deployment was tested on a five-database synthetic catalog with all seven methods. The cloud run used real GPU retrieval and FP8 reranking with simulated generation responses. Two FP8 runs produced identical answer logits. The final run returned to its initial free memory after shutdown. Two real OpenRouter requests on a separate host used the matching synthetic route for table and column selection. The other methods' API routing was verified using intercepted HTTP requests. No full paid rerun was performed.

The local validation also covered all 1,534 BIRD BM25 predictions, 18 restored PostgreSQL databases, 57 archived main runs and 153,390 paired ablation rows. These private artifacts are not part of the public checkout.
