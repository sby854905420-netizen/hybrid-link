"""Handling of empty completions and AutoLink SQL turn logs."""
from functools import partial
from contextlib import contextmanager
from contextvars import ContextVar
import json
import re
from tool.json_utils import atomic_write_json

_sql_log = ContextVar("sql_log", default=None)


def completion(original, response, ep):
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        return original(response, ep)
    choice = choices[0]
    message = choice.get("message")
    if (choice.get("finish_reason") != "stop" or not isinstance(message, dict)
            or "content" not in message or message["content"] is not None):
        return original(response, ep)
    if (message.get("role", "assistant") != "assistant"
            or message.get("tool_calls") not in (None, [])
            or any(message.get(k) is not None for k in ("function_call", "audio"))
            or message.get("refusal") not in (None, "")
            or any(obj.get("error") is not None for obj in (response, choice, message))):
        raise RuntimeError("Null response contains an error, refusal or non-text payload")
    # Keep the pinned provider/model, usage and finish-reason checks intact.
    # Never expose reasoning as an answer or store it in the event ledger.
    clean = dict(choice, message=dict(message, content=""))
    event = original(dict(response, choices=[clean]), ep)
    event["response_content_was_null"] = True
    return event


def plain_sql_error(text):
    # sqlglot adds terminal underlining to the offending token in ParseError.
    # Preserve the actual SQL, including quotes and backslashes, verbatim.
    if isinstance(text, str) and text.startswith("SQL error: "):
        return re.sub(r"\x1b\[[0-9;]*m", "", text)
    return text


@contextmanager
def clean_explorer(original, bundle):
    with original(bundle) as execute:
        def observed(sql):
            result = plain_sql_error(execute(sql))
            # SQLite may return a literal replacement character in stored
            # values. Escape that JSON code point without changing any value,
            # query, error, or assistant message.
            escaped = False
            if "\ufffd" in result and result.startswith("{"):
                safe = result.replace("\ufffd", r"\ufffd")
                if json.loads(safe) != json.loads(result):
                    raise ValueError("SQL result changed during serialization")
                result = safe
                escaped = True
            state = _sql_log.get()
            if state is not None:
                chat, history = state
                failed = result.startswith("SQL error:")
                history.append(dict(turn=chat.calls, query=sql, status="failed" if failed else "success",
                                    error=result if failed else None))
                if escaped:
                    history[-1]["escaped_replacement_character"] = True
            return result
        yield observed


def record_sql(original, bundle, engine, question, chat, selection):
    if chat.method != "autolink":
        return original(bundle, engine, question, chat, selection)
    history = []
    token = _sql_log.set((chat, history))
    try:
        return original(bundle, engine, question, chat, selection)
    finally:
        _sql_log.reset(token)
        for event in history:
            event["next_turn_observed"] = any(e["call"] >= event["turn"] and e.get("status") == "success"
                                               for e in chat.requests)
        atomic_write_json(chat.folder / "sql-turns.json",
                          dict(id=question["id"],seed=chat.seed, index=chat.index, calls=history))


@contextmanager
def sql_turns():
    from tool import qwen4_runner
    from baseline.autolink.database import explore
    explorer, predict = explore.explorer, qwen4_runner.predict
    try:
        explore.explorer = partial(clean_explorer, explorer)
        qwen4_runner.predict = partial(record_sql, predict)
        yield
    finally:
        explore.explorer = explorer
        qwen4_runner.predict = predict
