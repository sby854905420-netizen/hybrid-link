"""AV-SQL adaptation: intermediate view, planning, synthesis, review."""
import hashlib
import json
from time import perf_counter

from tool.json_utils import atomic_write_json, load_json
from tool.prompt_text import verify_messages
from tool.protocol import PROFILE
from tool.qwen4_api import _completion
from tool.recover_generation import completion
from tool.requests import request_body, WindowExceeded

from .guard import Rejected, unpack, validate
from .inputs import count_tokens
from .stages import NO_RESULTS, message, observation, plan_note, rejection


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Chat:
    def __init__(self, endpoint, tokenizer, transport, folder, seed, index, max_tokens):
        self.endpoint, self.tokenizer, self.transport = endpoint, tokenizer, transport
        self.folder, self.seed, self.index = folder, seed, index
        self.max_tokens = max_tokens
        self.events = []

    def __call__(self, stage, text):
        call = len(self.events)
        messages = [{"role": "user", "content": text}]
        verify_messages(messages)
        size = count_tokens(self.tokenizer, text)
        body = request_body(PROFILE, endpoint=self.endpoint, method="sql_generation",
                            messages=messages, root_seed=self.seed, index=self.index, call=call,
                            prompt_tokens=size, max_tokens=self.max_tokens)
        key = digest(body)
        path = self.folder / f"call-{call}.json"
        if path.exists():
            event = load_json(path)
            if event["request_sha256"] != key or event["stage"] != stage:
                raise RuntimeError("Changed request. Use a new tag.")
        else:
            start = perf_counter()
            raw = self.transport(body)
            elapsed = perf_counter() - start
            event = completion(_completion, raw, self.endpoint)
            event.update(stage=stage, request_sha256=key, seed=body["seed"],
                         prompt_tokens_estimate=size, elapsed_seconds=elapsed)
            atomic_write_json(path, event)
        self.events.append(event)
        return event["response"] if event["finish_reason"] == "stop" else ""


def generate(ctx, chat, execute, attempts=2):
    """No label access. Only bounded previews are returned to the model."""
    if ctx is None:
        return dict(status="empty_schema", sql=None, db_id=None, trace=[])
    trace, notes = [], []
    db = None
    database_seconds = 0.0

    def ask(stage, feedback=""):
        text = message(ctx, stage, static=execute is None, db=db, notes=notes, feedback=feedback)
        return chat(stage, text).strip()

    def candidate(stage, response):
        nonlocal db, database_seconds
        entry = {"stage": stage}
        trace.append(entry)
        owner, query = unpack(response, (db,) if db else ctx.allowed)
        tables = ctx.allowed[owner]
        validate(query, tables, ctx.dialect)
        if execute is None:
            preview = NO_RESULTS
        else:
            start = perf_counter()
            try:
                preview = execute(owner, tables, query)
            finally:
                database_seconds += perf_counter() - start
        db = owner
        entry["accepted"] = True
        entry["db_id"] = db
        notes.append(observation(stage, query, preview))
        return query

    def attempt(stage, limit):
        feedback = ""
        for _ in range(limit):
            response = ask(stage, feedback)
            if stage == "review" and response.upper() == "KEEP":
                trace.append(dict(stage=stage, kept=True))
                return None
            try:
                return candidate(stage, response)
            except Rejected as exc:
                trace[-1].update(accepted=False, error=str(exc))
                feedback = rejection(response, exc)
        return None

    sql = None
    try:
        attempt("view", attempts)
        notes.append(plan_note(ask("plan")))
        sql = attempt("generate", attempts)
        if sql:
            sql = attempt("review", 1) or sql
        status = ("success" if execute else "static_only") if sql else "no_valid_sql"
    except WindowExceeded:
        trace.append(dict(stage="review" if sql else "generation", error="over_budget"))
        status = ("success" if execute else "static_only") if sql else "over_budget"
    return dict(status=status, sql=sql, db_id=db, trace=trace, database_seconds=database_seconds)
