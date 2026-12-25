"""Evaluate a complete prediction file, or rebuild and check the whole paper cohort."""
import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from config import dataset_root
from evaluation.evaluate_metrics import Spider2TableResolver, evaluate_payload, named
from evaluation.linking import physical_catalog
from tool.json_utils import atomic_write_json, load_json
from tool.protocol import DATASETS, METHODS, FIXED, PROFILE, SEEDS, ROOT, directory

EVIDENCE = ROOT / "evidence"
PAPER = EVIDENCE / "paper"
QUALITY = ("LA", "FR-T", "P-T", "tables", "FR-C", "R-C", "P-C", "Avg_Pred_Cols")
EFFICIENCY = ("Avg_LLM_Calls", "Avg_time", "Avg_Input_Tokens", "Avg_Output_Tokens")
ABLATION = ("LA", "FR-T", "P-T", "tables", "FR-C", "R-C", "P-C", "predicted")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write_csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compare(x, y, where):
    if x in (None, "", "—") or y in (None, "", "—"):
        same = x in (None, "", "—") and y in (None, "", "—")
    else:
        same = math.isclose(float(x), float(y), abs_tol=1e-9, rel_tol=1e-12)
    check(same, f"{where}: {x!r} vs {y!r}")


@lru_cache(maxsize=4)
def references(ds):
    base = dataset_root(ds)
    gold = load_json(base / "paper/targets.json")
    questions = load_json(base / "paper/questions.json")
    check(len(gold) == DATASETS[ds] and [(x["id"], x["question"]) for x in gold] ==
          [(x["id"], x["question"]) for x in questions], f"Question mismatch in {ds}")
    dbs = load_json(base / "db_info.json")
    resolver = None
    if ds == "Spider2":
        resolver = Spider2TableResolver({d["db_id"]: d["table_names"] for d in dbs})
    return gold, resolver, physical_catalog(dbs, resolver)


def score(path, expected=None):
    data = load_json(path)
    ds, method = data["dataset"], data["method"]
    check(ds in DATASETS and method in METHODS, "Unknown dataset or method")
    gold, resolver, catalog = references(ds)
    records = data["predictions"]
    if expected:
        check((ds, method, data.get("variant"), data.get("seed")) == expected, f"Run mismatch {path}")
    check(len(records) == len(gold) and all(
        r["id"] == g["id"] and r["question"] == g["question"] for r, g in zip(records, gold)
    ), f"Expected all {ds} opaque IDs and questions in paper order in {path}")
    samples = []
    result = evaluate_payload(data, gold, path, table_resolver=resolver, catalog=catalog, samples=samples)
    check(result["column_samples"] == len(gold), f"Unresolved gold columns in {ds}")
    for r, s in zip(records, samples):
        s["failed"] = r.get("stage_outputs", {}).get("failed_stage", "")
        s["changed"] = int(r.get("linking_source") == "changed_inputs")
    if data.get("variant"):
        result.update(variant=data["variant"], seed=data["seed"])
    return result, samples


def schedule():
    for ds in DATASETS:
        for method in METHODS:
            if method in PROFILE["excluded_methods"].get(ds, []):
                continue
            for seed in ([None] if method in FIXED else SEEDS):
                yield ds, method, seed, None
                if method == "hybrid_link":
                    for variant in PROFILE["variants"]:
                        yield ds, method, seed, variant


def verified_manifest():
    original = list(rows(EVIDENCE / "handoff/manifest.csv"))
    current = list(rows(ROOT / "manifest.csv"))
    planned = set(schedule())
    result = {}
    skipped = []
    for a, b in zip(original, current, strict=True):
        file = b.pop("prediction_file")
        a.pop("prediction_file")
        check(a == b, "Handoff metadata changed")
        ds, k = b["dataset"], b["method_or_variant"]
        if not file:
            skipped.append((ds, k, b["question_count"]))
            continue
        seed = int(b["seed"]) if b["seed"] else None
        method, variant = (k, None) if b["group"] == "01_Main" else ("hybrid_link", k)
        key = (ds, method, seed, variant)
        folder = directory(*key)
        check(key not in result and ROOT / file == folder / "prediction.json" and
              int(b["question_count"]) == DATASETS[ds], f"Wrong manifest entry {key}")
        if variant != "Full":
            check(sha(ROOT / file) == b["sha256"], f"Hash mismatch {file}")
        else:
            check(result[ds, method, seed, None] == b["sha256"], f"Full differs from main {key}")
        if not variant:
            meta, seal = (load_json(folder / f) for f in ("run.json", "sealed.json"))
            check(seal == dict(count=DATASETS[ds], sha256=b["sha256"]) and
                  (meta["dataset"], meta["method"], meta.get("seed"), meta["campaign"]) ==
                  (ds, method, seed, PROFILE["campaign"]), f"Seal mismatch {key}")
        result[key] = b["sha256"]
    check(result.keys() == planned and skipped == [("Spider2", "autolink", "0")], "Missing runs")
    return result


def main_reference():
    records = defaultdict(list)
    for r in rows(PAPER / "samples.csv"):
        records[r["dataset"], r["method"], r["seed"]].append(named(r))
    return records


def paired_reference():
    result = {}
    for r in rows(EVIDENCE / "ablation/samples.csv"):
        r["FR-T"] = r.pop("coverage")
        r["P-T"] = r.pop("table_precision")
        key = r["dataset"], r["variant"], r["seed"], r["id"]
        check(key not in result, f"Duplicate paired result {key}")
        result[key] = named(r)
    return result


def evaluate_all():
    manifest = verified_manifest()
    main = main_reference()
    paired = paired_reference()
    summaries, contrasts = [], []
    n_main = n_paired = 0
    for key in schedule():
        ds, method, seed, variant = key
        if variant == "Full":
            continue  # the matching main run is also checked against Full below
        folder = directory(*key)
        result, samples = score(folder / "prediction.json",
                                (ds, method, variant, seed if variant else None))
        seed_id = str(seed or "")
        if not variant:
            ref = main.pop((ds, method, seed_id))
            for x, y in zip(samples, ref, strict=True):
                check(x["id"] == y["id"] and x["gold_db"] == y["gold_db"], f"Wrong question {key}")
                for k in ("LA", "FR-C", "R-C", "P-C", "predicted", "llm_calls", "elapsed_seconds",
                          "input_tokens", "output_tokens", "table_hit", "table_gold", "recall_hit", "recall_gold"):
                    compare(x[k], y[k], (key, x["id"], k))
            n_main += len(samples)
            summaries.append(dict(dataset=ds, method=method, seed=seed, n=len(samples),
                                  **{k: result[k] for k in QUALITY + EFFICIENCY}, sha256=manifest[key]))
        if method == "hybrid_link":
            code = variant or "Full"
            for x in samples:
                y = paired.pop((ds, code, seed_id, x["id"]))
                check(x["failed"] == y["failed"], f"Wrong failure stage {key}")
                for k in (*ABLATION, "changed"):
                    compare(x[k], y[k], (key, x["id"], k))
            n_paired += len(samples)
            contrasts.append(dict(dataset=ds, variant=code, seed=seed, n=len(samples),
                                  **{k: result[k if k != "predicted" else "Avg_Pred_Cols"] for k in ABLATION}))
        result.update(seed=seed, sha256=manifest[key])
        atomic_write_json(folder / "metrics.json", result)
        write_csv(folder / "samples.csv", samples)
        if variant == "C3":
            print(ds, seed, "main and nine contrasts checked", flush=True)
    check(not main and not paired and (n_main, n_paired) == (76335, 153390), "Sample ledger mismatch")
    write_csv(ROOT / "metrics/runs.csv", summaries)
    write_csv(ROOT / "metrics/ablation-runs.csv", contrasts)
    print(f"Verified {len(summaries)} main runs ({n_main} samples), {len(contrasts)} paired runs ({n_paired} samples).")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", nargs="?", type=Path)
    args = parser.parse_args()
    if args.prediction:
        print(json.dumps(score(args.prediction.resolve())[0], ensure_ascii=False, indent=2))
    else:
        evaluate_all()


if __name__ == "__main__":
    main()
