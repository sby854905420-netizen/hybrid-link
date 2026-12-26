"""Offline scorer. Only this entry point opens gold data. No requests to any LLM."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing, ExitStack
from functools import lru_cache
from math import ceil
from pathlib import Path
import sqlite3
from statistics import mean
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avsql.agent import digest
from avsql.database import database, sqlite_query
from avsql.guard import Rejected
from avsql.inputs import predictions, PAPER_TAGS
from avsql.prompt import Renderer
from config import RESULTS_ROOT
from tool.cohort import cohort
from tool.json_utils import atomic_write_json, load_json
from tool.protocol import METHODS
from live_score import LiveScore, GOLD_NAME
from execution import matches, requires_order


@lru_cache(maxsize=5200)
def reference(path, query, timeout):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("PRAGMA query_only=ON")
        deadline = monotonic() + timeout
        conn.set_progress_handler(lambda: monotonic() > deadline, 10000)
        return list(conn.execute(query))


def evaluate(files, timeout, live=None, *, paper_snapshot=False, linking_tag=None):
    results = [load_json(path) for path in files]
    cfg = results[0]["config"]
    method = next(k for k, v in METHODS.items() if v == cfg["method"])
    bundle = cohort(cfg["dataset"])
    renderer = Renderer(bundle)
    test = {r["config"]["id"]: r for r in results}
    if len(test) != len(results):
        raise ValueError("Repeated question")
    scored = bundle.dialect == "sqlite"
    if scored:
        root = bundle.base
        owners = {t["id"]: t["db_id"] for t in load_json(root / "paper/targets.json")}
        ids = load_json(root / "paper/id_map.json")
        gold = {ids[k]: v for k, v in load_json(root / "gold_sql.json").items()}
    scores, ordered = {}, {}
    for i, row in enumerate(predictions(bundle, method, cfg["seed"], paper_snapshot=paper_snapshot, linking_tag=linking_tag)):
        qid = row["id"]
        if qid not in test:
            continue
        result = test[qid]
        c = result["config"]
        ctx = renderer.render(bundle.questions[i], row)
        if (c["prompt_sha256"] != digest(ctx.text if ctx else None) or c["index"] != i or c["schema_sha256"] != digest(row["schema_linking"]["final"])
                or any(c[k] != cfg[k] for k in ("method", "dataset", "seed", "attempts", "static",
                                                "max_tokens", "generation_request"))):
            raise ValueError("Incompatible inputs or mixed run settings")
        if bundle.name == "LiveSQLBench" and live is not None:
            ctx = renderer.render(bundle.questions[i], row)
            scores[qid], ordered[qid] = live.score(qid, result["sql"], result["db_id"], ctx)
            continue
        if not scored:
            scores[qid] = None
            continue
        ordered[qid] = requires_order(bundle.questions[i]["question"])
        path = root / "databases" / (owners[qid] + ".sqlite")
        try:
            expected = reference(path, gold[qid], timeout)
        except (sqlite3.Error, UnicodeError, OverflowError):
            scores[qid] = None
            continue
        scores[qid] = 0
        if result["db_id"] != owners[qid] or not result["sql"]:
            continue
        ctx = renderer.render(bundle.questions[i], row)
        if not ctx or result["db_id"] not in ctx.allowed:
            continue
        try:
            actual = sqlite_query(path, ctx.allowed[result["db_id"]], result["sql"], collect=True,
                                  timeout=timeout)
            scores[qid] = int(matches(expected, actual, ordered[qid]))
        except Rejected:
            pass
    if scores.keys() != test.keys():
        raise ValueError("Unmatched result IDs")
    valid = [v for v in scores.values() if v is not None]
    usage = [r["usage"] for r in results if r["usage"]["calls"]]
    times = sorted(u["elapsed_seconds"] for u in usage if u["elapsed_seconds"] is not None)
    stats = dict(dataset=bundle.name, method=cfg["method"], seed=cfg["seed"], questions=len(test),
                 statuses=dict(Counter(r["status"] for r in results)), with_requests=len(usage),
                 timed=len(times), scored=len(valid), correct=sum(valid) if valid else None,
                 EX=mean(valid) if valid else None,
                 mean_seconds=mean(times) if times else None,
                 p95_seconds=times[ceil(len(times)*.95)-1] if times else None)
    for field in ("calls", "input_tokens", "output_tokens", "model_seconds"):
        stats["mean_" + field] = mean(u[field] for u in usage) if usage else None
    stats["ordered_questions"] = sum(v and scores[k] is not None for k, v in ordered.items())
    return dict(summary=stats, execution_match=scores, requires_order=ordered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--linking-tag", required=True)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    if not args.tag or not all(c.isalnum() or c in "_-" for c in args.tag):
        parser.error("Invalid tag")
    root = RESULTS_ROOT / "sql_generation" / args.tag
    groups = defaultdict(list)
    for path in sorted(root.glob("*/*/seed_*/*/result.json")):
        groups[path.parent.parent].append(path)
    if not groups:
        parser.error("No generated predictions found")
    with ExitStack() as stack:
        live = None
        for folder, paths in groups.items():
            if folder.parents[1].name == "LiveSQLBench" and live is None:
                bundle = cohort("LiveSQLBench")
                if (bundle.base / "private" / GOLD_NAME).exists():
                    live = LiveScore(stack.enter_context(database(bundle)), args.timeout)
            report = evaluate(paths, args.timeout, live, paper_snapshot=args.tag in PAPER_TAGS, linking_tag=args.linking_tag)
            atomic_write_json(folder / "evaluation.json", report)
            print(report["summary"])


if __name__ == "__main__":
    main()
