"""Qwen4 adapters. Immutable indexes are shared, all decisions are per question."""
from copy import copy

import numpy as np

from baseline.autolink.adapter import AUTHOR_TURNS, AutoLink
from tool.baseline_runtime import ContextExceeded
from tool.requests import WindowExceeded


class _GlobalAutoLink(AutoLink):
    """AutoLink 26c7231 with one index and a read-only SQL tool across databases."""

    cap_added_keys = False

    @staticmethod
    def document(c):
        return (f"column name: {c.name}\ncolumn type: {c.dtype}\ntable name: {c.qualified}\n"
                f"description: {c.description}\n")

    def init_index(self, index):
        import faiss

        vectors = self.encode(self.docs)
        self.index = faiss.IndexFlatL2(vectors.shape[1])
        self.index.add(vectors)

    def retrieve(self, text, used, k):
        _, indices = self.index.search(self.encode([text]), self.index.ntotal)
        hits = []
        for i in indices[0].tolist():
            if i >= 0 and i not in used:
                hits.append(i)
                used[i] = None
                if len(hits) == k:
                    break
        return hits


class _AutoRun:
    def __init__(self, bundle, encode, explore):
        if not callable(explore):
            raise ValueError("AutoLink requires a read-only SQL explorer")
        self.agent = _GlobalAutoLink(
            bundle.databases, encode, None, dialect=bundle.dialect, explore=explore,
            top_n=100, knowledge=bundle.knowledge, max_turns=AUTHOR_TURNS,
        )

    def predict(self, question, chat):
        agent = copy(self.agent)

        def send(messages):
            try:
                return chat(messages, max_tokens=None)
            except WindowExceeded as exc:
                raise ContextExceeded(str(exc)) from exc

        agent.chat = send
        result = agent.predict(question["question"], question.get("external_knowledge") or "")
        return dict(**result, db_call_count=0, db_seconds=0.,
                    database_selection=dict(status="not_supported", selected_db_ids=[]),
                    stage_outputs=dict(
                        implementation="autolink-26c7231-cross-db-l2",
                        initial_columns=agent.initial_columns, expanded_columns=agent.expanded_columns,
                        tools=[dict(turn=t["turn"], tool=t["action"]["tool"], added=t["added"])
                               for t in agent.trace]))


def build(method, bundle, encode, explorer=None):
    """Bind one candidate catalog and a BGE encoder, never questions or targets."""
    def vectors(texts):
        matrix = np.ascontiguousarray(encode(texts), dtype=np.float32)
        if (matrix.ndim != 2 or len(matrix) != len(texts) or not matrix.shape[1]
                or not np.isfinite(matrix).all()):
            raise ValueError("Invalid BGE matrix")
        return matrix

    if method == "autolink":
        return _AutoRun(bundle, vectors, explorer)
    if method in ("link", "linkalign"):
        from baseline.linkalign.q4_upstream import LinkRun
        return LinkRun(bundle, vectors)
    raise ValueError(f"Unknown Qwen4 agent baseline: {method!r}")
