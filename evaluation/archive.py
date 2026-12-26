"""Read-only verification of the historical four-GPU paper receipts."""
import hashlib
import math
from config import dataset_root
from hybridlink.low import MODEL, REV, CAP, ROOT_SEED, SAMPLING, digest
from hybridlink.router import LABELS, TASK, METHOD, fuse_scores
from tool.protocol import ROOT, PROFILE
from tool.json_utils import load_json
from tool.provenance import sha256

CARDS = 4
OUTPUT = ROOT / 'evidence'


def fuse(row, logits):
    """Only the sealed paper runs used four scores, including in D1 fusion."""
    return fuse_scores(row, logits, channel_count=4)


def check(job):
    if (job['sampling']!=SAMPLING or job['root_seed']!=ROOT_SEED or job['effort']!='low'
        or job['revision']!=REV or job['model']!=MODEL or len(set(job['labels']))!=5
        or len(job['rows']) not in (5113, 7779) or any(row['i']!=i or not row['ids'] or len(row['ids'])+CAP>49152
                                       for i,row in enumerate(job['rows']))):
        raise ValueError('Incorrect Low job')


def validate_receipts(job, output):
    check(job)
    seen = set()
    slots = {row['i']:i%CARDS for i,row in enumerate(sorted(job['rows'],key=lambda q:-len(q['ids'])))}
    for row,a in zip(job['rows'],output,strict=True):
        key = (a['slot'],a['request_id'])
        if (key in seen or a['slot']!=slots[row['i']] or a['key']!=digest(row) or a['i']!=row['i']
                or a['status']!='success' or a['finish']!='stop'
                or len(a['logits'])!=5 or not all(map(math.isfinite,a['logits']))
                or a['input_tokens']!=len(row['ids']) or a['llm_calls']!=1
                or not 0<=a['thinking_tokens']<=a['output_tokens']-2<=CAP-2
                or a['total_tokens']!=a['input_tokens']+a['output_tokens']
                or not a['elapsed_seconds']>0
                or a['elapsed_seconds']!=(a['finished_ns']-a['submitted_ns'])/1e9):
            raise ValueError(f"Invalid timed response {row['i']}")
        seen.add(key)


def candidates(name):
    file = OUTPUT/'candidates'/(name+'.json')
    data = load_json(file)
    meta = data['meta']
    if meta['dataset'] != name or meta['method'] != METHOD or meta['labels'] != LABELS or len(data['rows']) != PROFILE['datasets'][name]:
        raise ValueError('Incomplete or stale Top-5 candidates')
    qs = load_json(dataset_root(name)/'paper'/'questions.json')
    for row,q in zip(data['rows'],qs,strict=True):
        if row['id'] != q['id'] or not row['prompt'].startswith(TASK+'\n'):
            raise ValueError('Candidate order or instruction changed')
        fuse(row,[0.]*5)
    return dict(meta,candidates_sha256=sha256(file)),data['rows']




def decisions(name):
    timed = OUTPUT / "timed"
    seal = load_json(timed / "selection/sealed.json")
    path = timed / "selection" / (name + ".json")
    if (seal["source"] != "hybrid_top5_low_timed" or seal["effort"] != "low"
            or sha256(path) != seal["files"][name] or sha256(timed/"answers.json") != seal["answers"]):
        raise ValueError("Invalid timed Low route seal")
    routes = load_json(path)
    _, top = candidates(name)
    for c, row in zip(top, routes, strict=True):
        event, = row["efficiency"]["requests"]
        if (c["id"] != row["id"] or fuse(c, event["logits"]) != row["predicted_db_id"]
                or hashlib.sha256(c["prompt"].encode()).hexdigest() != event["prompt_sha256"]):
            raise ValueError("Timed selection differs from Top-5 evidence")
    return routes
