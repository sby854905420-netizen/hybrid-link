"""Run the deterministic Q4 SXFMR baseline from the local MPNet snapshot."""
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from tool.experiment import predict
from tool.provenance import sha256, inputs
from baseline import sxfmr
from tool.disk_indexes import publish, folder
from tool.protocol import PROFILE
from tool.json_utils import atomic_write_json, load_json
from tool.q4_catalog import digest
from tool.prediction_store import validate_prediction_file


def run(root, bundle):
    from tool.models import embedding
    model = embedding(sxfmr.MODEL)
    files = ('config.json','model.safetensors','tokenizer.json','tokenizer_config.json',
             'special_tokens_map.json','vocab.txt')
    info = {f:sha256(model/f) for f in files}
    return _predict(root,bundle,sxfmr.Encoder(model,"cuda"),info)


def report(root, name, state, done, total):
    atomic_write_json(root/"telemetry/sxfmr.json",dict(method="sxfmr",dataset=name,state=state,
                      completed=done,total=total,timestamp=time.time()))


def table_index(root, dataset, groups, encode, model_info):
    base = folder(root,dataset,"sxfmr")
    base.mkdir(exist_ok=True,parents=True)
    docs = sxfmr.documents(groups)
    key = digest([sxfmr.SPEC,model_info,list(groups),docs])
    dest = base/f"tables-{key}.npy"
    meta = base/"ready.json"
    if meta.exists() and load_json(meta).get("key")==key:
        item, = load_json(meta)["files"]
        if item["name"] != dest.name or item["sha256"] != sha256(dest):
            raise ValueError("Corrupt SXFMR table cache")
    else:
        report(root,dataset,"building",0,len(docs))
        x = sxfmr.unit(encode(docs))
        if x.shape != (len(docs),768):
            raise ValueError("Invalid MPNet output")
        with tempfile.NamedTemporaryFile(dir=base,delete=False) as tmp:
            np.save(tmp,x,allow_pickle=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name,dest)
        publish(root,dataset,"sxfmr",[dest],key=key,rows=len(docs),spec=sxfmr.SPEC)
    return np.load(dest,allow_pickle=False,mmap_mode="r"),key


def _predict(root, bundle, encoder, model_info):
    name = bundle.name
    groups = sxfmr.catalog(bundle.databases)
    path = root/name/"sxfmr"/"single_run"
    path.mkdir(parents=True,exist_ok=True)
    matrix,key = table_index(root,name,groups,encoder,model_info)
    meta = dict(dataset=name,method="sxfmr",campaign=PROFILE["campaign"],k=sxfmr.K,
                inputs=inputs(bundle),retriever=sxfmr.SPEC,index=key,
                model_info=model_info, code=sha256(Path(sxfmr.__file__)))
    n = len(bundle.questions)
    out,seal = path/"prediction.json",path/"sealed.json"
    if seal.exists():
        if load_json(path/"run.json") != meta or load_json(seal) != dict(count=n,sha256=sha256(out)):
            raise ValueError("Incompatible sealed SXFMR results")
        print(name,"verified",n,flush=True)
        return
    atomic_write_json(path/"run.json",meta)
    agent = sxfmr.SXFMR(groups,encoder,matrix)
    args = SimpleNamespace(method="sxfmr",dataset=name)
    rows = []
    report(root,name,"running",0,n)
    for i,q in enumerate(bundle.questions,1):
        row = predict(agent,args,q)
        if row["status"] != "success":
            raise ValueError(f"SXFMR prediction error at {name} row {i}")
        rows.append(row)
        if i % 100 == 0:
            report(root,name,"running",i,n)
    payload = dict(method="sxfmr", dataset=name, predictions=rows,
                   model_names=dict(database_selection=sxfmr.MODEL,schema_linking=sxfmr.MODEL))
    if len(rows) != n or [r["id"] for r in rows] != [q["id"] for q in bundle.questions]:
        raise ValueError("Unexpected cohort")
    atomic_write_json(out,validate_prediction_file(payload))
    atomic_write_json(seal,dict(count=n,sha256=sha256(out)))
    report(root,name,"done",n,n)
    print(name,"sealed",n,len(groups),"tables",flush=True)
