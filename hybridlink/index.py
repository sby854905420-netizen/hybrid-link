"""Disk-backed HybridLink views from the paper catalogs."""
import hashlib
import json
import os
import tempfile
from types import SimpleNamespace

import numpy as np
from tool.json_utils import atomic_write_json, load_json
from tool.provenance import sha256
from tool.encoder import EMBEDDING, Encoder
from tool.models import embedding, SPECS
from hybridlink.database_selection.catalog import documents

WEIGHTS = SPECS[EMBEDDING[0]][1]


def encoder():
    return Encoder(embedding(EMBEDDING[0]))


def key_for(texts):
    return hashlib.sha256(json.dumps([EMBEDDING, texts],ensure_ascii=False).encode()).hexdigest()


def encode_ordered(enc, texts):
    # Preserve upstream 48-item groups. Bound padding on very long Spider2 tables.
    for start in range(0, len(texts), 48):
        batch = texts[start:start+48]
        k = max(1, min(48, 32768 // max(1, max(len(t.encode()) for t in batch))))
        for i in range(0, len(batch), k):
            yield enc(batch[i:i+k])


def matrices(bundle, output, encode=None):
    root = output / "indexes" / "hybridlink" / bundle.name
    root.mkdir(exist_ok=True,parents=True)
    docs = documents(bundle.databases,bundle.knowledge)
    names = [d["db_id"] for d in bundle.databases]
    index = {name:i for i,name in enumerate(names)}
    meta, views, members = {}, {}, {}
    # Database summaries and the database-wide sparse index are used only for
    # routing. The table selector requires the table, column and rule views.
    for view in ("column","table","rule"):
        if view not in docs:
            continue
        entries = docs[view]
        members[view] = np.array([index[db] for db,_ in entries])
        texts = [s for _,s in entries]
        unique = list(dict.fromkeys(texts))
        key = key_for(unique)
        path = root/f"{view}-{key}.npy"
        manifest = root/f"{view}.json"
        if encode is not None and not manifest.is_file():

            with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
                mat = np.concatenate(list(encode_ordered(encode,unique)))
                if mat.shape != (len(unique),1024) or mat.dtype != np.float32:
                    raise ValueError("Wrong embedding matrix")
                np.save(tmp,mat,allow_pickle=False)
            os.replace(tmp.name,path)
            atomic_write_json(manifest,dict(key=key,sha256=sha256(path),rows=len(texts),
                                            reused=False,weights=WEIGHTS))
            print(bundle.name,view,len(texts),"built",flush=True)
        info = load_json(manifest)
        if info['key']!=key or info['weights']!=WEIGHTS or sha256(path)!=info["sha256"] or info['rows']!=len(texts):
            raise ValueError("Changed HybridLink index")
        mat = np.load(path,mmap_mode="r",allow_pickle=False)
        if mat.shape != (len(unique),1024) or not np.allclose(np.linalg.norm(mat,axis=1),1,atol=1e-5):
            raise ValueError("Invalid HybridLink index")
        if len(unique)!=len(texts):
            positions = {t:i for i,t in enumerate(unique)}
            mat = mat[[positions[t] for t in texts]]
        meta[view] = info
        views[view] = mat
    return SimpleNamespace(docs=docs,index=index,matrices=views,members=members),meta


