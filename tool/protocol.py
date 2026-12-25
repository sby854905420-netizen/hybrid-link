"""Paper method IDs are retained in the prediction files."""
import json
from config import PROJECT_ROOT, RESULTS_ROOT

ROOT = RESULTS_ROOT
PROFILE = json.loads((PROJECT_ROOT / 'hybridlink/protocol.json').read_bytes())
SEEDS = PROFILE['seeds']
DATASETS = PROFILE['datasets']
METHODS = {'bm25': 'bm25', 'embedding': 'embedding', 'sxfmr': 'sxfmr',
           'single_prompt': 'single_prompt', 'link': 'linkalign',
           'autolink': 'autolink', 'hybrid_link': 'hybridlink'}
FIXED = {'bm25', 'embedding', 'sxfmr'}


def directory(dataset, method, seed=None, variant=None, root=ROOT):
    if dataset not in DATASETS or method not in METHODS or method in PROFILE['excluded_methods'].get(dataset, []):
        raise ValueError(f'Unscheduled combination {dataset}/{method}')
    if (method in FIXED and seed is not None) or (method not in FIXED and seed not in SEEDS):
        raise ValueError(f'Wrong seed {method}/{seed}')
    dest = root / dataset / METHODS[method] / ('single_run' if seed is None else f'seed_{seed}')
    if variant is not None:
        if method != 'hybrid_link' or variant not in PROFILE['variants']:
            raise ValueError(f'Unknown ablation {variant}')
        if variant != 'Full':
            dest = dest / 'ablation' / variant
    return dest
