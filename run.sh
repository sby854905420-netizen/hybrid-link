#!/usr/bin/env bash
set -euo pipefail
umask 077
root="$(cd -- "$(dirname -- "$0")" && pwd -P)"
export HYBRIDLINK_CALLER="$PWD"
cd "$root"
unset PYTHONHOME VIRTUAL_ENV
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$root"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export TOKENIZERS_PARALLELISM=false TRITON_F32_DEFAULT=ieee NVIDIA_TF32_OVERRIDE=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_NO_USAGE_STATS=1
export HF_MODULES_CACHE="$root/tool/cache/hf_modules" TIKTOKEN_CACHE_DIR="$root/tool/cache/tiktoken"
export CUDA_HOME="$root/.venv/lib/python3.11/site-packages/nvidia/cu13"
py="$root/.venv/bin/python"
for arg in "$@"; do
    if [[ "$arg" == --plan || "$arg" == --help || "$arg" == -h ]]; then
        if [[ -x "$py" ]]; then exec "$py" -m hybridlink "$@"; fi
        exec python3 -m hybridlink "$@"
    fi
done
(
    flock 9
    if [[ ! -x "$py" ]] || ! "$py" tool/environment.py >/dev/null 2>&1; then
        if ! command -v uv >/dev/null; then
            export PATH="$root/tool/cache/bin:$PATH"
            [[ -x tool/cache/bin/uv ]] || python3 tool/bootstrap.py
        fi
        if [[ ! -x "$py" ]]; then uv venv --python 3.11 .venv; fi
        uv pip sync --python "$py" --only-binary :all: requirements.txt
        uv pip check --python "$py"
        "$py" tool/environment.py
    fi
    [[ -f "$CUDA_HOME/lib/libcudart.so.13" ]] || { echo "Missing CUDA 13 runtime" >&2; exit 1; }
    [[ -f "$CUDA_HOME/lib/libcudart.so" ]] || ln -sfn libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
    [[ -e "$CUDA_HOME/lib64" ]] || ln -sfn lib "$CUDA_HOME/lib64"
) 9<"$root/run.sh"
export PATH="$root/.venv/bin:$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$py" -m hybridlink "$@"
