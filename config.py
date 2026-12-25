"""Project-wide settings and filesystem locations.

All repository-owned paths are derived from this file so commands do not
depend on the caller's current working directory.
"""

from pathlib import Path
from typing import Union


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
TEMPLATES_ROOT = PROJECT_ROOT / "baseline" / "single_prompt" / "templates"
RESULTS_ROOT = PROJECT_ROOT / "run"
MODEL_CACHE_ROOT = PROJECT_ROOT / "tool" / "cache"




def dataset_root(dataset_name: str) -> Path:
    """Return the repository data directory for one dataset."""

    return DATA_ROOT / dataset_name


def resolve_project_path(path: Union[str, Path]) -> Path:
    """Resolve a CLI path relative to the repository root, not the shell cwd."""

    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate

BGE_MODEL_NAME = "BAAI/bge-large-en-v1.5"
EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
QWEN_EMBEDDING_ENCODING = "tokenizer-special-tokens-v1"

MODEL_REVISIONS = {
    BGE_MODEL_NAME: "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
    EMBEDDING_MODEL_NAME: "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
}
MAX_GENERATION_TOKENS = 2048

