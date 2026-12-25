"""Identify the catalog and questions used by a paper method."""
from hashlib import file_digest
from tool.q4_catalog import digest


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inputs(bundle):
    data = dict(db_info=bundle.databases, questions=bundle.questions)
    if bundle.summaries is not None:
        data["summaries"] = bundle.summaries
    if bundle.knowledge:
        data["knowledge"] = bundle.knowledge
    return {k:digest(v) for k,v in data.items()}
