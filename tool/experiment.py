"""Shared prediction formatting and deterministic baseline execution."""
from time import perf_counter
from config import EMBEDDING_MODEL_NAME
from tool.json_utils import atomic_write_json
from tool.prediction_store import build_prediction, normalize_snowflake_table_name
from tool import journal


def adapt(dataset, row, result):
    route = result.get("database_selection", {"status": "not_supported"})
    schema = result["schema_linking"]
    db_state = route["status"]
    if db_state not in ("success", "empty", "not_supported"):
        db_state = "failed"
    ok = schema["status"] == "success"
    final = schema.get("final", {})
    if dataset == "Spider2":
        for item in final.get("tables", []) + final.get("columns", []):
            item["table"] = normalize_snowflake_table_name(item["db_id"], item["table"])
    routed = db_state in ("success", "not_supported")
    error = None
    if not routed:
        error = dict(stage="database_selection", message=route.get("message", route["status"]))
    elif not ok:
        message = schema.get("message", schema["status"])
        if schema.get("rejected"):
            message += f" rejected={schema['rejected']}"
        error = dict(stage="schema_linking", message=message)
    return build_prediction(
        sample_id=row["id"], question=row["question"], dataset_name=dataset,
        external_knowledge=row["external_knowledge"], selected_db_ids=route.get("selected_db_ids", []),
        database_selection_status=db_state, schema_linking_status="success" if ok else "failed",
        stage_outputs=result.get("stage_outputs"),
        stages=[], final_tables=final.get("tables", []), final_columns=final.get("columns", []),
        database_selection_usage=result["db_usage"], schema_linking_usage=result["sl_usage"],
        status="success" if ok else ("partial" if db_state == "success" or schema["status"] == "partial" else "failed"), error=error)


def predict(engine, args, row):
    engine.db_usage = dict(elapsed_seconds=0., total_tokens=0)
    start = perf_counter()
    result = engine.predict(row["question"], row["external_knowledge"] or "")
    db = result["db_usage"] = dict(engine.db_usage, llm_calls=0)
    result["sl_usage"] = dict(elapsed_seconds=max(0, perf_counter()-start-db["elapsed_seconds"]),
                              llm_calls=0,total_tokens=0)
    result["stage_outputs"] = dict(database_selection=[], schema_linking=[], retrieval=engine.trace)
    return adapt(args.dataset, row, result)


def baseline(args, bundle, output, runtime):
    from tool.baseline_runtime import create
    name = {"bm25": "SQLite FTS5", "embedding": EMBEDDING_MODEL_NAME}[args.method]
    payload = dict(dataset=args.dataset, method=args.method,
                   model_names=dict(database_selection=name, schema_linking=name), predictions=[])
    atomic_write_json(output, payload)
    done = journal.start(output, questions=bundle.questions)
    with create(args, bundle, runtime) as engine:
        for row in bundle.questions[done:]:
            journal.append(output, predict(engine, args, row))
    journal.finish(output)
