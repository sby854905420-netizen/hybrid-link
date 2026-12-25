"""BF16 and embedding engine checks for the paper retrievers."""
import os
from threading import RLock


def require_bf16():
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("vLLM inference requires a CUDA GPU with native BF16 support")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    # Conda's compiler executables can have only a target-prefixed name.
    from pathlib import Path
    import shutil
    import sys
    for key, compiler in (("CC", "gcc"), ("CXX", "g++")):
        binary = Path(sys.base_prefix) / "bin" / ("x86_64-conda-linux-gnu-" + compiler)
        if not shutil.which(compiler) and binary.is_file():
            os.environ.setdefault(key, str(binary))
            os.environ["PATH"] = str(binary.parent) + os.pathsep + os.environ["PATH"]


def verify_engine(engine, precision="bfloat16"):
    import torch
    cfg = engine.llm_engine.model_config
    if cfg.dtype != getattr(torch, precision) or cfg.quantization is not None:
        raise RuntimeError(f"Expected unquantized {precision} weights")


TOKENIZER_LOCK = RLock()
