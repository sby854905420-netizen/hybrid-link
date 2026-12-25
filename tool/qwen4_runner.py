"""Generation from verified selector artifacts. No local generative model."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from time import perf_counter
from pathlib import Path

from config import PROJECT_ROOT, TEMPLATES_ROOT, BGE_MODEL_NAME
from tool.provenance import sha256, inputs
from tool.qwen4_api import QuestionChat, tokenizer_for, Transport, credentials
from tool.protocol import directory
from tool.json_utils import load_json, atomic_write_json
from tool.prediction_store import build_prediction, validate_prediction_file, normalize_snowflake_table_name


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


GENERATIVE = ("single_prompt", "link", "autolink")


def variants(profile, name):
    return [m for m in GENERATIVE if m not in profile["excluded_methods"].get(name, [])]


def source_hashes():
    paths = [PROJECT_ROOT/"config.py", *TEMPLATES_ROOT.rglob("*.txt")]
    for directory in ("baseline","tool","hybridlink"):
        for base, dirs, names in os.walk(PROJECT_ROOT/directory):
            dirs[:] = [d for d in dirs if d not in ('cache','__pycache__')]
            paths.extend(Path(base)/name for name in names if name.endswith('.py'))
    return {str(p.relative_to(PROJECT_ROOT)):sha256(p) for p in sorted(paths)}


def phase(events,elapsed):
    return dict(elapsed_seconds=elapsed,llm_calls=sum(e["llm_calls"] for e in events),
                total_tokens=sum(e["total_tokens"] for e in events))


def predict(bundle, engine, question, chat, selection):
    NO_VALID_DATABASE = "No Valid Database."

    started = perf_counter()
    if selection is not None:
        result = engine.predict(question,chat,db=selection["predicted_db_id"])
    else:
        result = engine.predict(question,chat)
    total = perf_counter()-started+chat.replayed_seconds
    cut = result["db_call_count"]
    db_events, sl_events = chat.requests[:cut], chat.requests[cut:]
    if selection is not None:
        if cut:
            raise ValueError("HybridLink may not generate a database decision")
        usage = selection["efficiency"]
        db_events = usage["requests"]
        db_usage = phase(db_events,usage["sample_elapsed_seconds"])
        if (db_usage["llm_calls"]!=usage["llm_calls"] or
                db_usage["total_tokens"]!=usage["llm_total_tokens"]):
            raise ValueError("Inconsistent upstream usage")
        sl_usage = phase(sl_events,total)
    else:
        db_seconds = min(total,result.get("db_seconds",sum(e.get("elapsed_seconds",0.) for e in db_events)))
        db_usage,sl_usage = phase(db_events,db_seconds),phase(sl_events,total-db_seconds)
    route,schema = result["database_selection"],result["schema_linking"]
    final = schema.get("final",{})
    if bundle.name=="Spider2" and chat.method in ("link","autolink"):
        for item in final.get("tables",[])+final.get("columns",[]):
            item["table"]=normalize_snowflake_table_name(item["db_id"],item["table"])
    outputs = dict(result.get("stage_outputs",{}),database_selection=db_events,schema_linking=sl_events)
    if selection is not None:
        outputs.update(selection_run=selection["run_sha256"])
    error=None
    db_state=route["status"]
    if db_state=="empty":
        if selection is not None and selection.get("status")=="model_error":
            db_state="failed"
        error=dict(stage="database_selection",message=NO_VALID_DATABASE)
    elif db_state not in ("success","not_supported"):
        error=dict(stage="database_selection",message=route.get("message") or db_state)
        db_state="failed"
    sl_state=schema["status"]
    if sl_state not in ("success","empty","not_run"):
        error=error or dict(stage="schema_linking",message=schema.get("message") or sl_state)
        sl_state="failed"
    return build_prediction(sample_id=question["id"],question=question["question"],dataset_name=bundle.name,
                            external_knowledge=question["external_knowledge"],selected_db_ids=route.get("selected_db_ids",[]),
                            database_selection_status=db_state,schema_linking_status=sl_state,
                            stages=schema.get("stages",[]),final_tables=final.get("tables",[]),final_columns=final.get("columns",[]),
                            database_selection_usage=db_usage,schema_linking_usage=sl_usage,
                            status="failed" if db_state in ("failed","empty") else ("partial" if error or sl_state!="success" else "success"),
                            error=error,stage_outputs=outputs)


def _bounded(items, work, workers):
    source=iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending=set()
        while True:
            while len(pending)<workers:
                item=next(source,None)
                if item is None:
                    break
                pending.add(pool.submit(work,item))
            if not pending:
                return
            done,pending=wait(pending,return_when=FIRST_COMPLETED)
            for task in done:
                task.result()


def run_seed(profile, root, bundle, method, seed, ep, tokenizer, transport, engine, selection,
             *, workers):
    if method not in variants(profile,bundle.name) or seed not in profile["seeds"]:
        raise ValueError("Unplanned experiment")
    cohort=bundle.questions
    if not cohort or workers<1:
        raise ValueError("Invalid cohort or concurrency")
    folder=directory(bundle.name,method,seed,root=root)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=dict(method=method,dataset=bundle.name,campaign=profile["campaign"],seed=seed,
                  generation_request=profile["generation_request"],inputs=inputs(bundle),
                  question_sha256=_digest(cohort),code=source_hashes(),workers=workers,
                  endpoint={k:ep.get(k) for k in ("name","tag","context_length","max_prompt_tokens",
                                                  "max_completion_tokens","quantization","service_tier")})
        run=folder/"run.json"
        if run.exists() and load_json(run)!=spec:
            raise ValueError(f"Changed data, parameters, code or upstream selection: {folder}")
        out,seal=folder/"prediction.json",folder/"sealed.json"
        if seal.exists():
            if not run.exists() or load_json(seal)!=dict(count=len(cohort),sha256=sha256(out)):
                raise ValueError("Unverified run seal")
            return
        if not run.exists() and (folder/"progress").exists():
            raise ValueError("Resume requires run.json")
        atomic_write_json(run,spec)
        atomic_write_json(folder/"endpoint.json",ep)

        def one(i):
            dest=folder/"progress"/str(i)
            path=dest/"result.json"
            if path.exists():
                return
            chat=QuestionChat(profile,ep,method,seed,i,tokenizer,transport,dest)
            answer=predict(bundle,engine,cohort[i],chat,selection[i] if selection is not None else None)
            atomic_write_json(path,answer)

        _bounded(range(len(cohort)),one,workers)
        rows=[load_json(folder/"progress"/str(i)/"result.json") for i in range(len(cohort))]
        if any(any(q[key]!=r[key] for key in ("id","question","external_knowledge"))
               for q,r in zip(cohort,rows,strict=True)):
            raise ValueError("Checkpoint IDs or evidence changed")
        model=profile["generation_request"]["model"]
        db_model = "none" if method=="autolink" else model
        payload=dict(method=method,dataset=bundle.name,
                     model_names=dict(database_selection=db_model,schema_linking=model),predictions=rows)
        atomic_write_json(out,validate_prediction_file(payload))
        atomic_write_json(seal,dict(count=len(rows),sha256=sha256(out)))
        print("Sealed",folder,len(rows),flush=True)


def generate(profile,root,bundle,method,seeds,workers,ep):
    name=bundle.name
    from tool.runtime import Runtime
    if method not in variants(profile,name):
        raise ValueError("Method unavailable for this dataset.")
    selection = None
    tok=tokenizer_for(profile,download=True)
    with ExitStack() as stack:
        api=Transport(credentials())
        stack.callback(api.close)
        runtime=Runtime()
        stack.callback(runtime.close)
        if method in ("link","autolink"):
            from baseline.autolink.q4_agents import build
            from baseline.autolink.database.explore import explorer
            explore=stack.enter_context(explorer(bundle)) if method=="autolink" else None
            def encode(texts):
                return runtime.embedder(BGE_MODEL_NAME).encode(texts,convert_to_list=False)
            engine=build(method,bundle,encode,explorer=explore)
        else:
            from baseline.single_prompt.adapter import build
            engine=build(method,bundle,tokenizer=tok)
        for seed in seeds:
            run_seed(profile,root,bundle,method,seed,ep,tok,api,engine,selection,
                     workers=workers)
