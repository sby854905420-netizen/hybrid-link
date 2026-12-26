"""Run with the project's .venv. Default is offline and generates no SQL."""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from itertools import islice
from pathlib import Path
import re
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avsql.agent import Chat, digest, generate
from avsql.database import Postgres, database
from avsql.inputs import predictions, count_tokens, PAPER_TAGS
from avsql.prompt import Renderer
from avsql.stages import message, VERSION
from config import RESULTS_ROOT
from tool.cohort import cohort
from tool.json_utils import atomic_write_json, load_json
from tool.prompt_text import verify_prompt
from tool.protocol import DATASETS, METHODS, PROFILE, SEEDS
from tool.qwen4_api import credentials, endpoint_for, tokenizer_for, Transport


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--method", choices=METHODS.values(), default="hybridlink")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--start", type=int, default=0, help="Zero-based paper position")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--attempts", type=int, default=2, choices=range(1, 5),
                        help="Maximum tries per intermediate view and final SQL")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--static", action="store_true", help="No database feedback")
    parser.add_argument("--generate", action="store_true", help="Send billable OpenRouter requests")
    parser.add_argument("--tag")
    parser.add_argument("--linking-tag", required=True, help="Completed run.sh experiment tag")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--question")
    parser.add_argument("--show-prompt", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.start < DATASETS[args.dataset] or args.limit <= 0:
        parser.error("Invalid question range")
    if args.generate and (not args.tag or not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag)):
        parser.error("--generate requires --tag (letters, digits, underscore or hyphen)")
    if args.generate and args.method == "hybridlink" and args.tag in PAPER_TAGS:
        parser.error("This tag contains historical HybridLink results. Use a fresh --tag.")
    if args.generate and args.dataset == "Spider2" and not args.static:
        parser.error("Spider2 requires --static because no restricted Snowflake backend is configured.")
    if not 1 <= args.max_tokens <= PROFILE["endpoint_limits"]["max_completion_tokens"]:
        parser.error("Invalid completion budget")
    return args


def run_one(args, ctx, row, index, endpoint, tokenizer, transport, execute):
    base = RESULTS_ROOT / "sql_generation" / args.tag / args.dataset / args.method / f"seed_{args.seed}"
    if not row["id"] or row["id"] in (".", "..") or Path(row["id"]).name != row["id"]:
        raise ValueError("Expected a single path component as question ID")
    folder = base / row["id"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "result.json"
    config = dict(dataset=args.dataset, method=args.method, id=row["id"], index=index,
                  seed=args.seed, attempts=args.attempts, static=args.static, max_tokens=args.max_tokens,
                  generation_request=PROFILE["generation_request"],
                  schema_sha256=digest(row["schema_linking"]["final"]),
                  prompt_sha256=digest(ctx.text if ctx else None))
    if ctx is None or not ctx.legacy:
        config["prompt_version"] = VERSION
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            result = load_json(path)
            if result["config"] != config:
                raise RuntimeError("Changed configuration. Use a new tag.")
            return result
        chat = Chat(endpoint, tokenizer, transport, folder, args.seed, index, args.max_tokens)
        if ctx and isinstance(execute, Postgres):
            for owner, tables in ctx.allowed.items():
                execute.prepare(owner, tables)
        resumed = (folder / "call-0.json").exists()
        start = perf_counter()
        outcome = generate(ctx, chat, execute, args.attempts)
        elapsed = perf_counter() - start
        usage = {k: sum(e[k] for e in chat.events) for k in ("input_tokens", "output_tokens")}
        usage.update(calls=len(chat.events), model_seconds=sum(e["elapsed_seconds"] for e in chat.events),
                     elapsed_seconds=None if resumed else elapsed, resumed=resumed)
        result = dict(config=config, usage=usage, **outcome)
        atomic_write_json(path, result)
        return result


def main():
    args = arguments()
    method = next(k for k, v in METHODS.items() if v == args.method)
    bundle = cohort(args.dataset, input_dir=args.input_dir, questions=args.questions, question=args.question)
    renderer = Renderer(bundle)
    tokenizer = tokenizer_for(PROFILE, download=False)
    rows = islice(predictions(bundle, method, args.seed, linking_tag=args.linking_tag), args.start, args.start + args.limit)
    statuses = Counter()
    with ExitStack() as stack:
        if args.generate:
            endpoint = endpoint_for(PROFILE)
            transport = Transport(credentials())
            stack.callback(transport.close)
            execute = stack.enter_context(database(bundle, args.static))
        for index, row in enumerate(rows, start=args.start):
            ctx = renderer.render(bundle.questions[index], row)
            if ctx:
                prompt = message(ctx, "view", static=args.static)
                verify_prompt(prompt)
                if args.show_prompt:
                    print(prompt)
            if args.generate:
                result = run_one(args, ctx, row, index, endpoint, tokenizer, transport, execute)
                statuses[result["status"]] += 1
                print(index, result["status"], result["usage"], flush=True)
            else:
                print(index, "view_input_tokens" if ctx else "empty_schema",
                      count_tokens(tokenizer, prompt) if ctx else 0)
    if args.generate:
        print(dict(statuses), RESULTS_ROOT / "sql_generation" / args.tag)


if __name__ == "__main__":
    main()
