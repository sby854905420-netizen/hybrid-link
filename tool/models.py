"""Resolve the exact public checkpoint in the project cache or the local Hub."""
from functools import lru_cache
from pathlib import Path
import json
import os
from config import PROJECT_ROOT, MODEL_CACHE_ROOT, MODEL_REVISIONS, BGE_MODEL_NAME, EMBEDDING_MODEL_NAME
from tool.provenance import sha256

MPNET = "sentence-transformers/all-mpnet-base-v2"
SPECS = {
    BGE_MODEL_NAME:(MODEL_REVISIONS[BGE_MODEL_NAME],"45e1954914e29bd74080e6c1510165274ff5279421c89f76c418878732f64ae7"),
    EMBEDDING_MODEL_NAME:(MODEL_REVISIONS[EMBEDDING_MODEL_NAME],"0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"),
    MPNET:("e8c3b32edf5434bc2275fc9bab85f82640a19130","78c0197b6159d92658e319bc1d72e4c73a9a03dd03815e70e555c5ef05615658"),
}


CHECKPOINT = json.loads((PROJECT_ROOT/'hybridlink/checkpoint.json').read_bytes())
EMBED_FILES = ['model.safetensors','config.json','tokenizer.json','tokenizer_config.json']


def select_pooling_cache(repo):
    """Bind vLLM's Hub link validator to the root of a complete checkpoint before import."""
    revision = MODEL_REVISIONS[repo]
    rel = Path('models--'+repo.replace('/','--'))/'snapshots'/revision
    home = Path(os.getenv('HF_HOME',Path(os.getenv('XDG_CACHE_HOME',Path.home()/'.cache'))/'huggingface'))
    hub = Path(os.getenv('HF_HUB_CACHE',home/'hub'))
    for base in (MODEL_CACHE_ROOT,hub):
        if all((base/rel/name).is_file() for name in EMBED_FILES):
            os.environ['HF_HUB_CACHE'] = str(base.resolve())
            return
    os.environ['HF_HUB_CACHE'] = str(MODEL_CACHE_ROOT.resolve())


def locate(repo, revision, files, patterns):
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    rel = Path('models--'+repo.replace('/','--'))/'snapshots'/revision
    for base in (MODEL_CACHE_ROOT,Path(HF_HUB_CACHE)):
        path = base/rel
        if all((path/f).is_file() for f in files):
            return path
    path = Path(snapshot_download(repo_id=repo,revision=revision,cache_dir=MODEL_CACHE_ROOT,
                                  allow_patterns=patterns,token=False))
    if path.name!=revision or not all((path/f).is_file() for f in files):
        raise FileNotFoundError(f'Incomplete snapshot for {repo}@{revision}')
    return path


@lru_cache
def embedding(repo):
    revision, expected = SPECS[repo]
    files = EMBED_FILES.copy()
    if repo == MPNET:
        files.extend(['vocab.txt','special_tokens_map.json'])
    path = locate(repo,revision,files,['model.safetensors','*.json','*.txt'])
    if sha256(path/'model.safetensors') != expected:
        raise ValueError(f'Checkpoint checksum mismatch for {repo}')
    return path


def reranker(spec):
    repo, rev = spec['model'], spec['revision']
    index = 'model.safetensors.index.json'
    path = locate(repo,rev,list(CHECKPOINT),list(CHECKPOINT))
    for name, checksum in CHECKPOINT.items():
        if sha256(path/name) != checksum:
            raise ValueError(f'Checkpoint checksum mismatch for {name}')
    config = json.loads((path/'config.json').read_bytes())['quantization_config']
    if config['quant_method']!='fp8' or config['weight_block_size'] != [128,128]:
        raise ValueError("Expected the pinned block FP8 weights")
    shards = set(json.loads((path/index).read_bytes())['weight_map'].values())
    if shards != {name for name in CHECKPOINT if name.endswith('.safetensors')}:
        raise ValueError("Unexpected FP8 shard inventory")
    return path
