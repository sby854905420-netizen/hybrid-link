# HybridLink

HybridLink selects a database, tables and columns for a natural-language question. It retrieves five database candidates, combines three dense retrieval scores with local FP8 model scores, then uses OpenRouter for table selection and column pruning. The output is a linked schema with per-stage usage records.

[Single-GPU deployment](docs/deployment.md) · [Data preparation](data/README.md) · [Baseline citations](baseline/README.md) · [Evaluation](docs/evaluation.md) · [中文指南](docs/zh.md)

Use [AV-SQL v2](SQL%20Generation/README.md) on sealed predictions for multi-round SQL generation. The linked schema bounds every query and execution preview. See the [paired ablations](docs/evaluation.md#current-ablations) for stage definitions.

## Try it

On x86-64 Linux or WSL2, start with Bash, Python 3, `flock`, internet access and enough disk space for the shared CUDA environment. The example creates five tiny SQLite databases and runs BM25 without a GPU, API key or paid requests. The first installation still downloads the full project environment.

```bash
git clone https://github.com/sby854905420-netizen/hybrid-link.git
cd hybrid-link
./examples/demo.sh
cat run/experiments/demo/BIRD/bm25/single_run/prediction.json
```

For HybridLink, use a CUDA 13 compatible NVIDIA driver, GCC, G++ and a GPU with sufficient free memory. The tested device is an RTX PRO 6000 Blackwell 96 GB. The following command reuses the example catalog and **makes billable OpenRouter requests**. Enter your key at the hidden prompt.

```bash
read -rsp 'OpenRouter API key: ' OPENROUTER_API_KEY && echo
export OPENROUTER_API_KEY
./run.sh --dataset BIRD --input-dir run/example --method hybridlink --seed 10619609 --tag demo
unset OPENROUTER_API_KEY
```

## Experiment matrix

| CLI method | Local computation | Generated text |
|---|---|---|
| [HybridLink](hybridlink/) · `hybridlink` | Qwen3 embeddings, GPU search, Qwen4 FP8 choice logits | OpenRouter |
| [BM25 Top 20](baseline/bm25/) · `bm25` | SQLite FTS5 | None |
| [Embedding Top 20](baseline/embedding/) · `embedding` | Qwen3 embeddings and GPU search | None |
| [SXFMR](baseline/sxfmr/) · `sxfmr` | MPNet table retrieval | None |
| [Single-Prompt](baseline/single_prompt/) · `single_prompt` | Tokenization and prompt construction | OpenRouter |
| [LinkAlign](baseline/linkalign/) · `linkalign` | BGE retrieval | OpenRouter |
| [AutoLink](baseline/autolink/) · `autolink` | BGE retrieval and read-only SQL | OpenRouter |

All seven methods share [one dependency lock](requirements.txt) and [one experiment protocol](hybridlink/protocol.json). Every generation turn uses Qwen4-35B-A3B with Low reasoning and the official Thinking Mode sampling settings. The three deterministic baselines run once. The other four methods use three paired seeds unless one is specified.

```bash
# Preview 57 runs. No installation, inference or API calls.
./run.sh --dataset all --method all --plan

# With your local benchmark inputs and a configured key, run the matrix.
./run.sh --dataset all --method all --tag study
```

The public release includes source, tests, a synthetic catalog generator and the benchmark input contracts. Benchmark snapshots, database dumps, model weights, predictions, raw requests and credentials stay outside Git. The full matrix needs the [prepared benchmark files](data/README.md). Use a fresh tag for changed inputs or settings.

## Tests

After the first setup, the following suite uses synthetic inputs and intercepted HTTP requests.

```bash
.venv/bin/python -m unittest discover -s evaluation/tests -v
```

See [verification scope](docs/deployment.md#verification-scope) and [third-party sources](THIRD_PARTY.md).
