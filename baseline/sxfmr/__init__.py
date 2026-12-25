"""Zero-shot SXFMR, ported from HybridLink baselines/sxfmr (MIT, see LICENSE)."""
from collections import defaultdict
import re
from statistics import fmean
from time import perf_counter

import numpy as np

from tool.catalog import physical
from tool.dense import dot, index
from tool.columns import final, rank

MODEL = "sentence-transformers/all-mpnet-base-v2"
REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
K = 20
SPEC = dict(model=MODEL, revision=REVISION, max_length=128, pooling="mean",
            dtype="float32", batch_size=32, query="question_only",
            documents="db_raw_table_columns_normalized_v1", unit="table", k=K,
            route="mean_hit_score", columns="expand_hit_tables_of_top_database")


def normalized(name):
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)
    return " ".join(name.replace("_", " ").lower().split())


def unit(vectors):
    a = np.asarray(vectors, dtype=np.float32)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("Invalid SXFMR matrix")
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    if not np.all(norms > 0):
        raise ValueError("Empty vector")
    return a / norms


class Encoder:
    def __init__(self, path, device):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.float32).to(device).eval()

    def __call__(self, texts):
        import torch
        batches = []
        with torch.inference_mode():
            for start in range(0, len(texts), SPEC["batch_size"]):
                items = [s.strip() for s in texts[start:start + SPEC["batch_size"]]]
                x = self.tokenizer(items, padding=True, truncation=True, max_length=SPEC["max_length"],
                                   return_tensors="pt").to(self.device)
                hidden = self.model(**x).last_hidden_state
                mask = x["attention_mask"].unsqueeze(-1)
                mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                batches.append(torch.nn.functional.normalize(mean.float(), dim=-1).cpu().numpy())
        return np.concatenate(batches)


def catalog(databases):
    groups = {}
    for db in databases:
        name = db["db_id"]
        for table in db["table_names"]:
            if (name,table) in groups:
                raise ValueError("Duplicate physical table")
            groups[name,table] = []
        for _, table, column in physical(db):
            groups[name,table].append(column)
    return groups


def documents(groups):
    return [" ".join([db, normalized(t), *(normalized(c) for c in cols)])
            for (db,t),cols in groups.items()]


class SXFMR:
    def __init__(self, groups, encode, matrix):
        self.keys = list(groups)
        self.groups, self.encode, self.matrix = groups, encode, index(matrix)
        if not self.keys or len(self.keys) != len(matrix):
            raise ValueError("SXFMR requires one vector per table")

    def predict(self, question, evidence):
        # HybridLink's MPNet query uses the question alone, even on BIRD.
        start = perf_counter()
        scores = dot(self.matrix, unit(self.encode([question]))[0])
        hits = rank(scores, range(len(self.keys)), K)
        by_db = defaultdict(list)
        retrieved = []
        for i in hits:
            db, table = self.keys[i]
            score = float(scores[i])
            by_db[db].append(score)
            retrieved.append((db, table, score))
        ranked = sorted(((db, fmean(s)) for db,s in by_db.items()), key=lambda pair: -pair[1])
        owner = ranked[0][0]
        self.db_usage = dict(elapsed_seconds=perf_counter()-start, total_tokens=0)
        self.trace = dict(retrieved=retrieved, databases=ranked[:5])
        selected = [self.keys[i] for i in hits if self.keys[i][0] == owner]
        result = final((db,t,c) for db,t in selected for c in self.groups[db,t])
        result["tables"] = [dict(db_id=db,table=t) for db,t in selected]
        return dict(database_selection=dict(status="success", selected_db_ids=[owner]),
                    schema_linking=dict(status="success", final=result))
