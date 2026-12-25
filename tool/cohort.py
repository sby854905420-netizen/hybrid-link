"""Paper inputs, using opaque question IDs only. No label access during inference."""
import re
import hashlib
from dataclasses import replace
from config import dataset_root
from tool.protocol import DATASETS as N
from tool.datasets import load_dataset
from tool.q4_catalog import project_bundle
from tool.json_utils import load_json
from tool.knowledge import FIELDS
from tool.provenance import sha256

REQUIRED = dict(model="Qwen/Qwen4-35B-A3B-FP8", revision="96ea0a8503cae69ab63ba4710bce595e50d2998e",
                quantization="fp8", algorithm="HybridLink", labels=list("ABCDE"),
                reasoning_effort="low", runs=1, model_weight=0.5, retrieval_weight=0.5)
DB_FIELDS = ("db_id", "table_names", "column_names", "column_descriptions", "value_descriptions")
FILES = ("questions", "db_info", "knowledge")


def _check_questions(rows, size):
    if len(rows) != size or len({r["id"] for r in rows}) != size:
        raise ValueError("Incomplete cohort or repeated IDs")
    for q in rows:
        if set(q) != {"id", "question", "external_knowledge"} or not re.fullmatch("[0-9a-f]{32}", q["id"]):
            raise ValueError("Expected only opaque ID, question and evidence")


def _files(folder):
    return {name: sha256(folder / f"{name}.json") for name in FILES}


def selection_inputs(source, size):
    """Project only the fields used by HybridLink, preserving catalog and evidence order."""
    questions = [dict(id=q["id"], question=q["question"], external_knowledge=q.get("external_knowledge"))
                 for q in source.questions]
    _check_questions(questions, size)
    dbs = [{k: db[k] for k in DB_FIELDS if k in db} for db in source.databases]
    knowledge = {db: [{k: entry[k] for k in FIELDS if k in entry} for entry in entries]
                 for db, entries in (source.knowledge or {}).items()}
    return dict(questions=questions, db_info=dbs, knowledge=knowledge)



def cohort(name, *, summaries=False, input_dir=None, questions=None, question=None, limit=None):
    """Custom inputs have the same schema as the selected benchmark, with arbitrary IDs."""
    if name not in N:
        raise ValueError(f"Unknown dataset profile {name}")
    base = input_dir or dataset_root(name)
    paper = base / "paper"
    standard = input_dir is None and questions is None and question is None
    if standard:
        rows = load_json(paper/"questions.json")
    else:
        raw = [{"question": question}] if question is not None else load_json(questions or base/"questions.json")
        if not isinstance(raw,list) or not raw:
            raise ValueError("Expected a nonempty JSON question list")
        rows = []
        for i,r in enumerate(raw):
            if (not isinstance(r,dict) or set(r)-{"question","id","external_knowledge"}
                    or not isinstance(r.get("question"),str)
                    or not isinstance(r.get("external_knowledge"),(str,type(None)))):
                raise ValueError(f"Invalid question at position {i}, only id, question and external_knowledge are allowed")
            qid = r.get("id",hashlib.sha256(f"{i}|{r['question']}".encode()).hexdigest()[:32])
            rows.append(dict(id=qid, question=r["question"], external_knowledge=r.get("external_knowledge")))
    bundle = load_dataset(name, root=base, questions=rows, include_summaries=summaries)
    if input_dir is None:
        bundle = project_bundle(bundle)
    if standard:
        if _files(paper) != load_json(paper/"manifest.json")["inputs"]:
            raise ValueError(f"Paper input hash mismatch for {name}")
        if any(load_json(paper/(k+".json")) != v for k,v in selection_inputs(bundle,N[name]).items()):
            raise ValueError("Different selection catalog or evidence")
    return replace(bundle, questions=bundle.questions[:limit])
