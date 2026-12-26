"""HybridLink with independent Top-5 routing and the Q4 OpenRouter contract."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import gzip
import json
import math
from types import SimpleNamespace

from hybridlink.index import encoder, matrices
from hybridlink.router import SELECTOR_SOURCE, VIEWS
from tool.protocol import PROFILE
from hybridlink.schema import CatalogViews
from hybridlink.table_selection import TableSelector, complete_tables
from hybridlink.table_selection.retrieval import TABLE_LIMIT
from hybridlink.column_selection.selection import (
    K as COLUMN_LIMIT, ColumnIndex, complete, selected_columns, tables_after_completion,
)
from hybridlink.selection_prompt import request_names, InvalidSelection
from hybridlink.knowledge import clean_hint
from tool.protocol import directory
LOW_OUTPUT_CAP = 32768

from tool import qwen4_api as api
from tool.qwen4_runner import predict, _bounded, _digest, source_hashes
from tool.provenance import inputs, sha256
from tool.requests import WindowExceeded
from tool.prediction_store import normalize_snowflake_table_name, validate_prediction_file
from tool.json_utils import atomic_write_json, load_json

METHOD = "hybrid_link"


def spider_sample_catalog(databases):
    """Treat nonfinite Spider2 sample cells like missing values before example selection.

    Keep the original catalog untouched for routing, vector checks and provenance.
    Both the prompt renderer and the column retriever consume these examples.
    """
    def sample(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    return [dict(db, sample_rows={
        table: [{col: sample(value) for col, value in row.items()} for row in rows]
        for table, rows in db.get("sample_rows", {}).items()
    }) for db in databases]


def constrained_profile(names):
    schema = (dict(type="array",items=dict(type="string",enum=list(names))) if names else
              dict(type="array",maxItems=0,items=dict(type="string")))
    fmt = dict(type="json_schema",json_schema=dict(name="selected_names",strict=True,schema=schema))
    return dict(PROFILE, generation_request=dict(PROFILE["generation_request"],
                reasoning=dict(effort="low",exclude=True), response_format=fmt))


class Chat(api.QuestionChat):
    def select(self, stage, messages, names, *, attempt):
        # Reuse the unrestricted-context transport branch. Its body includes
        # the actual vocabulary, paired request seed and HybridLink's own cap.
        self.profile = constrained_profile(names)
        call = self.calls
        start = len(self.requests)
        self.folder.mkdir(exist_ok=True,parents=True)
        prompt = self.folder / f"prompt-{call}.json.gz"
        raw = json.dumps(dict(messages=messages,names=names,stage=stage,attempt=attempt),
                         ensure_ascii=False,allow_nan=False).encode()
        if prompt.exists():
            if gzip.decompress(prompt.read_bytes()) != raw:
                raise ValueError("Changed HybridLink prompt on resume")
        else:
            tmp = prompt.with_suffix(".part")
            tmp.write_bytes(gzip.compress(raw,compresslevel=2,mtime=0))
            tmp.replace(prompt)
        try:
            text = super().__call__(messages,max_tokens=LOW_OUTPUT_CAP)
        finally:
            for event in self.requests[start:]:
                event.update(stage=stage+".prediction",attempt=attempt)
        return text.strip() if self.requests[-1]["finish_reason"]=="stop" else ""


class Engine:
    """Run the upstream selection steps around concurrent API calls.

    SQLite FTS5 connections and all model/cache access stay on their owner
    thread. No model request holds this thread while awaiting a response.
    """
    def __init__(self, bundle, index, encode, owner, tokenizer=None):
        router = SimpleNamespace(index=index,encode=encode)
        self.name, self.owner = bundle.name, owner
        databases = spider_sample_catalog(bundle.databases)
        self.views = CatalogViews(databases, tokenizer)
        self.tables = TableSelector(dict(databases=self.views.search,knowledge=bundle.knowledge),
                                    router,None)
        self.columns = {}

    def close(self):
        for col in self.columns.values():
            col.close()
        self.tables.close()

    def prepare_table(self, db, question, hint):
        index, _ = self.tables.index(db)
        queries = index.queries(question,hint,self.tables.router.encode)
        names, messages = self.views.prepare(db,"table",question,index.candidates(queries),
                                                hint=hint,knowledge=self.tables.knowledge.get(db,()))
        # Use inferred edges for candidate expansion only.
        return queries,names,messages,self.views.layouts[db].edges

    def prepare_column(self, db, tables, queries, hint, *, limit=COLUMN_LIMIT):
        index,schema = self.tables.index(db)
        if db not in self.columns:
            self.columns[db] = ColumnIndex(self.tables.databases[db],schema,index.field_index,{})
        columns = self.columns[db]
        pool = columns.candidates(tables, queries, limit=limit)
        names,messages = self.views.prepare(db,"column",queries[0][0],tables,hint=hint,
                                      knowledge=self.tables.knowledge.get(db,()),columns=pool)
        return pool,names,messages,set() if self.views.inferred else columns.primary

    def predict(self, question, chat, *, db):
        from functools import partial
        trace = {}
        if hasattr(self, "views"):
            trace["relation_source"] = "potential" if self.views.inferred else "declared"
        result = dict(db_call_count=0,stage_outputs=trace,database_selection=dict(
            status="success" if db else "empty",selected_db_ids=[db] if db else []))
        if not db:
            return dict(result,schema_linking=dict(status="not_run"))
        hint = clean_hint(question["external_knowledge"] or "").strip()
        stage = "table"
        try:
            queries,names,msg,edges = self.owner.submit(
                self.prepare_table,db,question["question"],hint).result()
            trace["table_candidates"] = names
            chosen = request_names(partial(chat.select,stage),msg,names)
            tables = complete_tables(names,chosen,edges)
            trace.update(selected_tables=chosen,completed_tables=tables)
            stage = "column"
            pool,names,msg,primary = self.owner.submit(
                self.prepare_column,db,tables,queries,hint).result()
            trace["column_candidates"] = pool
            removed = request_names(partial(chat.select,stage),msg,names)
            kept = set(pool)-selected_columns(pool,removed)
            final = complete(kept, tables, primary, edges)
            remaining = tables_after_completion(tables, final)
            trace.update(removed_names=removed, kept_columns=sorted(kept), retained_tables=remaining)
            def physical(t):
                return normalize_snowflake_table_name(db,t) if self.name=="Spider2" else t
            data = dict(tables=[dict(db_id=db,table=physical(t)) for t in remaining],
                        columns=[dict(db_id=db,table=physical(t),column=c) for t,c in sorted(final)])
            result["schema_linking"] = dict(status="success",final=data)
        except (InvalidSelection,WindowExceeded) as exc:
            trace.update(failed_stage=stage,error=str(exc))
            result["schema_linking"] = dict(status="failed",message=str(exc))
        return result


def run(bundle, seeds, workers, *, output, selection, ep):
    dataset = bundle.name
    if any(s["id"]!=q["id"] or (s["predicted_db_id"] is not None and s["predicted_db_id"] not in bundle.db_by_id)
           for q,s in zip(bundle.questions,selection,strict=True)):
        raise ValueError("Unexpected Top-5 route or question")
    index,meta = matrices(bundle,output)
    if "structured_outputs" not in ep["supported_parameters"]:
        raise ValueError("Endpoint missing structured outputs")
    tokenizer = api.tokenizer_for(PROFILE,download=True)
    with ExitStack() as stack:
        owner = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        engine = Engine(bundle,index,owner.submit(encoder).result(),owner,tokenizer)
        stack.callback(lambda: owner.submit(engine.close).result())
        transport = api.Transport(api.credentials())
        stack.callback(transport.close)
        code = source_hashes()
        base = dict(method=METHOD,dataset=dataset,campaign=PROFILE["campaign"],workers=workers,
                    inputs=inputs(bundle),code=code,index=meta,
                    question_sha256=_digest(bundle.questions),selector_sha256=_digest(selection),
                    selector_source=SELECTOR_SOURCE, retrieval_channels=list(VIEWS),
                    selection_prompt_version="v1",
                    table_top_k_per_channel=TABLE_LIMIT,
                    column_top_k_per_table_per_channel=COLUMN_LIMIT,
                    relation_source="potential" if CatalogViews.needs_inference(bundle.databases) else "declared",
                    sample_token_limit=64,generation_request=PROFILE["generation_request"],
                    output_cap=LOW_OUTPUT_CAP,structured_outputs="selected_names",reasoning_exclude=True,
                    endpoint={k:ep.get(k) for k in ("name","tag","context_length","quantization","service_tier")})
        for seed in seeds:
            folder = directory(dataset,METHOD,seed,root=output)
            folder.mkdir(exist_ok=True,parents=True)
            with (folder/".lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                runfile = folder/"run.json"
                spec = dict(base,seed=seed)
                if (runfile.exists() and load_json(runfile)!=spec) or (not runfile.exists() and (folder/"progress").exists()):
                    raise ValueError("HybridLink run inputs or settings changed")
                out,seal = folder/"prediction.json",folder/"sealed.json"
                if seal.exists():
                    if not runfile.exists() or load_json(seal)!=dict(count=len(selection),sha256=sha256(out)):
                        raise ValueError("Damaged run seal")
                    continue
                atomic_write_json(runfile,spec)
                atomic_write_json(folder/"endpoint.json",ep)
                def one(i):
                    p = folder/"progress"/str(i)
                    if (p/"result.json").is_file():
                        return
                    chat = Chat(PROFILE,ep,METHOD,seed,i,tokenizer,transport,p)
                    row = predict(bundle,engine,bundle.questions[i],chat,selection[i])
                    atomic_write_json(p/"result.json",row)
                _bounded(range(len(selection)),one,workers)
                rows = [load_json(folder/"progress"/str(i)/"result.json") for i in range(len(selection))]
                for q,r,s in zip(bundle.questions,rows,selection,strict=True):
                    if (any(r[k]!=q[k] for k in ("id","question","external_knowledge")) or
                        r["database_selection"]["selected_db_ids"]!=([s["predicted_db_id"]] if s["predicted_db_id"] else [])
                        or r["stage_outputs"]["database_selection"]!=s["efficiency"]["requests"]):
                        raise ValueError("HybridLink resumed against changed question or routing")
                payload = dict(dataset=dataset,method=METHOD,predictions=rows,model_names=dict(
                    database_selection=PROFILE["server_selection"]["model"],
                    schema_linking=PROFILE["generation_request"]["model"]))
                atomic_write_json(out,validate_prediction_file(payload))
                atomic_write_json(seal,dict(count=len(rows),sha256=sha256(out)))
                print("Sealed",dataset,seed,len(rows),flush=True)
