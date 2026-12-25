"""Append a checkpoint per example, validate and publish the complete JSON once."""
import json

from pathlib import Path
from tool.json_utils import load_json, atomic_write_json
from tool.prediction_store import validate_prediction_file


def start(path, *, questions):
    log = Path(path).with_suffix(".jsonl")
    if not log.exists():
        log.touch(exist_ok=False)
        return 0
    with log.open("rb+") as stream:
        count = 0
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.seek(-len(line), 1)
                stream.truncate()
                break
            record = json.loads(line)
            if count >= len(questions) or any(record[key] != questions[count][key] for key in ("id", "question")):
                raise ValueError("Journal does not match question order")
            if "external_knowledge" in record and record["external_knowledge"] != questions[count].get("external_knowledge"):
                raise ValueError("Journal does not match question knowledge")
            count += 1
    return count


def append(path, record):
    with Path(path).with_suffix(".jsonl").open("a", encoding="utf8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def finish(path):
    payload = load_json(path)
    journal = Path(path).with_suffix(".jsonl")
    with journal.open(encoding="utf8") as stream:
        payload["predictions"] = [json.loads(line) for line in stream]
    atomic_write_json(path, validate_prediction_file(payload))
    journal.unlink()
