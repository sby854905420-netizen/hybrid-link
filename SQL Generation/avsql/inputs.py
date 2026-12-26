"""Iterate the frozen, ordered cohort without consulting evaluation labels."""
import re
from tool.provenance import sha256
from tool.json_utils import load_json
from tool.protocol import FIXED, PROFILE, ROOT, directory


# Only historical scoring uses the original four-channel paper predictions.
PAPER_TAGS = frozenset({"avsql_trial", "paired_10619609"})


def predictions(bundle, method, seed, *, paper_snapshot=False, linking_tag=None):
    if method in PROFILE["excluded_methods"].get(bundle.name, []):
        raise ValueError(f"No saved {method} predictions for {bundle.name}")
    base = ROOT
    if linking_tag is not None:
        if paper_snapshot or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", linking_tag):
            raise ValueError("Invalid or mixed linking source")
        base = ROOT / "experiments" / linking_tag
    # Only archive readers without a tag use the frozen historical D1 snapshot.
    variant = "D1" if method == "hybrid_link" and not (linking_tag or paper_snapshot) else None
    path = directory(bundle.name, method, None if method in FIXED else seed, variant, root=base) / "prediction.json"
    if linking_tag and method == "hybrid_link":
        spec = load_json(path.with_name("run.json"))
        expected = dict(selector_source="dense_top5_low", selection_prompt_version="v1",
                        table_top_k_per_channel=9, column_top_k_per_table_per_channel=30, seed=seed)
        if any(spec.get(k) != v for k,v in expected.items()):
            raise ValueError("Linking tag does not match the dense V1 Top-9/30 protocol")
        if load_json(path.with_name("sealed.json")) != dict(count=len(bundle.questions),sha256=sha256(path)):
            raise ValueError("Unsealed or changed HybridLink predictions")
    data = load_json(path)
    if variant and (data.get("variant") != variant or data.get("seed") != seed):
        raise ValueError(f"Unexpected dense routing snapshot in {path}")
    rows = data["predictions"]
    if (data["dataset"] != bundle.name or data["method"] != method
            or [p["id"] for p in rows] != [q["id"] for q in bundle.questions]):
        raise ValueError(f"Unexpected prediction source or question order in {path}")
    for question, row in zip(bundle.questions, rows):
        if any(row[k] != question[k] for k in ("question", "external_knowledge")):
            raise ValueError(f"Question text differs in {path} for {row['id']}")
        yield row


def count_tokens(tokenizer, text):
    return len(tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, return_dict=False,
        add_generation_prompt=True, reasoning_effort="low", preserve_thinking=True,
    ))
