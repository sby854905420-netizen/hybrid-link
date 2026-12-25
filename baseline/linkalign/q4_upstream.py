"""Run the pinned LinkAlign algorithms with an in-memory catalog and Qwen4 chat.

The upstream module constructs a DashScope client at import time and uses Windows
file paths. Load only verified algorithm definitions, never its imports or CLI.
"""
from __future__ import annotations

import ast
import asyncio
from collections import defaultdict
from copy import copy
import hashlib
import json
import logging
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import pandas as pd

from tool.columns import columns, final
from tool.knowledge import database_hints, question_hint, with_hint
from baseline.linkalign.adapter import parse_database
from tool.requests import WindowExceeded


REVISION = "c036f38e0930843de9f000bf69b0bf79df79733a"
# SHA256 of normalized (LF, no trailing whitespace) files at the above revision.
_SOURCES = {
    "prompts/AgentPromptStore.py": "b8160aaa3600aa3e3b62259f710f9c136469f177521c8d893ae66fa2c32a1ddd",
    "utils.py": "215cee85de451b351050dbebdb28fa2c015efcc29084d5991e1de9b246320cb5",
    "tools/SchemaLinkingTool.py": "9ea47d7e2b138f58f9c383453e5e59f209ca9d934cbd2b9289d8a7024193c1bd",
    "GenerateSchemas.py": "d600043fdf44c519e82e809a4470c7045309e9079663984dcf33e6e314095f4d",
}
_FUNCTIONS = {
    "parse_schema_from_df", "set_node_turn_n", "get_all_schemas_from_schema_text",
    "get_sub_ids", "get_ids_from_source", "response_filtering", "load_retrieval_top_k",
    "load_retrieval_turn_n", "load_post_retrival_param", "transform_name", "set_retriever",
    "get_schema",
}


class _InvalidFilter(Exception):
    pass


def _filter_text(answer):
    if "[" not in answer or "]" not in answer.split("[", 1)[1]:
        raise _InvalidFilter("Missing removal list in LinkAlign filter")
    return answer.split("[", 1)[1].split("]", 1)[0].strip()


def _drop(data, table, field):
    # Never evaluate model strings as a pandas expression.
    # Upstream keeps the last table component. Restore a Snowflake prefix
    # only when that component identifies one physical table in this chunk.
    names = data["Table Name"].unique()
    if table not in names:
        matches = [name for name in names if name.endswith("." + table)]
        if len(matches) == 1:
            table = matches[0]
    matches = (data["Table Name"] == table) & (data["Field Name"] == field)
    return data.loc[~matches]


def _definitions():
    root = os.environ.get("LINKALIGN_ROOT", Path(__file__).parent / "upstream")
    if not root:
        raise RuntimeError(f"Set LINKALIGN_ROOT to the LinkAlign {REVISION} source directory")
    body = []
    for rel, expected in _SOURCES.items():
        source = (Path(root) / rel).read_text(encoding="utf8").rstrip()
        if hashlib.sha256(source.encode()).hexdigest() != expected:
            raise RuntimeError(f"Wrong LinkAlign revision or modified source: {rel}")
        if rel == "GenerateSchemas.py":
            # Keep the author parameter schedule and control flow. Suppress the
            # Excel cache, and replace unsafe interpolation of untrusted text.
            lines = []
            for line in source.splitlines():
                command = line.lstrip()
                indent = line[:-len(command)] if command else ""
                if command.startswith("if os.path.isfile("):
                    line = indent + "if False:"
                elif command.startswith("df.to_excel("):
                    continue
                elif command.startswith("data = data.query("):
                    line = indent + "data = _drop(data, table, field)"
                elif command.startswith("schema_links = res.split("):
                    line = indent + "schema_links = _filter_text(res)"
                lines.append(line)
            source = "\n".join(lines)
        for node in ast.parse(source, filename=rel).body:
            if ((isinstance(node, ast.FunctionDef) and node.name in _FUNCTIONS)
                    or (isinstance(node, ast.ClassDef) and node.name == "SchemaLinkingTool")
                    or (rel == "prompts/AgentPromptStore.py" and isinstance(node, ast.Assign))):
                body.append(node)
    return compile(ast.Module(body=body, type_ignores=[]), f"LinkAlign@{REVISION}", "exec")


def _document(c):
    return json.dumps(dict(column_name=c.name, column_types=c.dtype,
                           column_descriptions=c.description, sample_rows=c.samples,
                           meta_data=dict(db_id=c.db, table_name=c.table)), ensure_ascii=False)


class _Retriever:
    """Question-local equivalent of the upstream LlamaIndex node-ID patch."""

    def __init__(self, run, group, k, transform):
        self.run = run
        self.similarity_top_k = k
        self.original = self.allowed = group
        self.index = SimpleNamespace(ref_doc_info={
            str(i): SimpleNamespace(node_ids=[i], metadata={"file_name": transform(i)})
            for i in group
        })

    def change_node_ids(self, node_ids):
        available = set(map(int, node_ids))
        self.allowed = [i for i in self.allowed if i in available]

    def back_to_original_ids(self):
        self.allowed = self.original

    async def aretrieve(self, query):
        from llama_index.core.indices.query.embedding_utils import get_top_k_embeddings
        from llama_index.core.schema import TextNode, NodeWithScore

        if not self.allowed:
            return []
        scores, indices = get_top_k_embeddings(
            self.run.encode([query])[0], self.run.vectors[self.allowed],
            similarity_top_k=self.similarity_top_k, embedding_ids=self.allowed)
        return [NodeWithScore(score=float(score), node=TextNode(
            id_=str(i), text=self.run.docs[i],
            metadata=dict(self.index.ref_doc_info[str(i)].metadata, ordinal=i)))
            for score, i in zip(scores, indices)]


class LinkRun:
    def __init__(self, bundle, encode):
        self.program = _definitions()
        # Missing production dependencies must block before the first paid call.
        from llama_index.core import VectorStoreIndex
        from llama_index.core.schema import NodeWithScore
        self.bindings = dict(VectorStoreIndex=VectorStoreIndex, NodeWithScore=NodeWithScore)
        self.encode = encode
        self.hints = database_hints(bundle.knowledge)
        self.cols = list(columns(bundle.databases))
        self.docs = [_document(c) for c in self.cols]
        self.groups = defaultdict(list)
        for i, c in enumerate(self.cols):
            self.groups[c.db].append(i)
        self.vectors = encode(self.docs)
        self.router = _Retriever(self, list(range(len(self.cols))), 20, str)

    def _frame(self, pairs):
        return pd.DataFrame(
            [(self.cols[i].db, self.cols[i].table, self.cols[i].name, self.cols[i].dtype, turn)
             for i, turn in pairs],
            columns=["Database name", "Table Name", "Field Name", "Type", "turn_n"])

    def predict(self, question, chat):
        evidence = question_hint(question.get("external_knowledge"))
        query = question["question"] + ("\n####[External Prior Knowledge]:\n" + evidence if evidence else "")
        count = 0
        requests = getattr(chat, "requests", None)
        offset = len(requests) if requests is not None else 0

        def complete(prompt):
            nonlocal count
            response = chat(prompt, max_tokens=4096)
            count += 1
            return SimpleNamespace(text=response)

        llm = SimpleNamespace(complete=complete)
        scope = dict(self.bindings, pd=pd, asyncio=asyncio, _drop=_drop, _filter_text=_filter_text,
                     llm=llm, filter_llm=llm, schema_path="",
                     load_db_size=lambda db: len(self.groups[db]),
                     parse_schemas_from_file=lambda db: self._frame((i, 0) for i in self.groups[db]),
                     parse_schemas_from_nodes=lambda nodes: self._frame(
                         (n.metadata["ordinal"], n.metadata["turn_n"]) for n in nodes))
        # Only the four pinned files above contribute code. Bind a fresh scope
        # for every question so concurrent requests cannot share chat or filters.
        exec(self.program, scope)
        logger = logging.getLogger("baseline.linkalign.upstream")

        class Tool(scope["SchemaLinkingTool"]):
            @classmethod
            def retrieve_complete_by_multi_agent_debate(cls, **kwargs):
                retriever = kwargs["retriever_lis"][0]
                if not retriever.allowed:
                    return []
                # A post-retrieval pass starts with a restricted pool. Each
                # rewrite must restore that pool, never the full database.
                retriever.original = retriever.allowed
                return super().retrieve_complete_by_multi_agent_debate(logger=logger, **kwargs)

        scope["SchemaLinkingTool"] = Tool
        phase = "database_selection"
        started = perf_counter()
        replayed = getattr(chat, "replayed_seconds", 0.)
        result = dict(database_selection=dict(status="validation_error"),
                      schema_linking=dict(status="cascade_error"),
                      stage_outputs=dict(implementation="linkalign-multidb", revision=REVISION))
        try:
            try:
                # The node catalog is read-only. ID masks are rebound on the
                # question's own retriever, including during parallel requests.
                search = copy(self.router)
                nodes = Tool.retrieve_complete_by_multi_agent_debate(
                    question=query, retriever_lis=[search], llm=llm, output_format="node",
                    retrieve_turn_n=2, open_locate=False)
                candidates = defaultdict(list)
                for node in nodes:
                    i = node.metadata["ordinal"]
                    candidates[self.cols[i].db].append(self.docs[i])
                context = [with_hint("\n".join(docs), self.hints.get(db))
                           for db, docs in candidates.items()]
                answer = Tool.locate_with_multi_agent(query=query, llm=llm, turn_n=2,
                                                       context_lis=context, is_single_mode=False)
                db = parse_database(answer, candidates)
            finally:
                result["db_seconds"] = (perf_counter() - started +
                                        getattr(chat, "replayed_seconds", 0.) - replayed)
                result["db_call_count"] = len(requests) - offset if requests is not None else count
            if db is None:
                return result
            result["database_selection"] = dict(status="success", selected_db_ids=[db])
            phase = "schema_linking"
            transform = scope["transform_name"]
            group = self.groups[db]
            scope["RagPipeLines"] = SimpleNamespace(
                build_index_from_source=lambda **kwargs: _Retriever(
                    self, group, 20, lambda i: transform(self.cols[i].table, self.cols[i].name)),
                get_retriever=lambda index: index)
            df = scope["get_schema"](db_id=db, question=with_hint(query, self.hints.get(db)),
                                     instance_id="blind", open_schema_linking=False)
            keys = ((db, t, c) for t, c in zip(df["Table Name"], df["Field Name"]))
            result[phase] = dict(status="success", final=final(keys))
        except WindowExceeded as exc:
            result[phase] = dict(status="context_exceeded", message=str(exc))
        except _InvalidFilter as exc:
            result[phase] = dict(status="validation_error", message=str(exc))
        return result
