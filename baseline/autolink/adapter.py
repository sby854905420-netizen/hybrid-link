"""Global AutoLink with database-qualified physical columns and fresh per-query state."""
import json
from collections import defaultdict

import numpy as np

from tool.baseline_runtime import ContextExceeded

from tool.knowledge import database_hints, question_hint, with_hint
from tool.columns import columns, final, rank
from tool.indexes import lookup, matrix_for
from .actions import parse_model_output
from .prompts import SCHEMA_LINKING, USER_INPUT, SQLITE, SQLITE_DIALECT_OPTIMIZATION, knowledge_fields


AUTHOR_TURNS = 10


def document(c):
    return (f"column name: {c.name}\ncolumn type: {c.dtype}\ntable name: {c.qualified}\n"
            f"description: {c.description[:2048]}\n")


class AutoLink:
    document = staticmethod(document)
    cap_added_keys = True  # Preserve the historical 14B implementation.

    def __init__(self, databases, encode, chat, *, dialect, explore, top_n=100, index=None, knowledge=None, max_turns=AUTHOR_TURNS):
        self.encode, self.chat, self.explore = encode, chat, explore
        self.top_n = top_n
        self.max_turns = max_turns
        self.hints = database_hints(knowledge)
        self.cols = list(columns(databases))
        self.tables = defaultdict(list)
        for i, c in enumerate(self.cols):
            self.tables[c.qualified].append(i)
        self.docs = [self.document(c) for c in self.cols]
        self.init_index(index)
        self.init_sql(dialect)

    def init_index(self, index):
        def build():
            matrix = self.encode(self.docs)
            return dict(matrix=matrix, norms=(matrix ** 2).sum(axis=1))

        def load(data):
            if data["norms"].shape != (len(self.docs),):
                raise ValueError("Invalid column norms")
            return matrix_for(data, self.docs), data["norms"]

        self.vectors, self.norms = (load(build()) if index is None else
                                    index.resolve("columns", self.docs, build, load=load))

    def init_sql(self, dialect):
        if dialect == "sqlite":
            sql, tips = SQLITE, SQLITE_DIALECT_OPTIMIZATION
        elif dialect == "snowflake":
            sql = "Use Snowflake SQL."
            tips = "Use the fully qualified table names in the supplied schema."
        elif dialect == "postgres":
            sql = "Use PostgreSQL 16 syntax."
            tips = ('Use double-quoted names. To inspect column names, use SELECT * '
                    'FROM "<db_id>"."<TABLE>" LIMIT 0. Use LIMIT 5 to sample rows.')
        else:
            raise ValueError("Unsupported dialect")
        self.sql, self.tips = sql, tips
        self.system_suffix = (
            "\nUse the qualified table names exactly as listed. A SQL tool call must refer "
            "to one database only. Never join databases or assume a target database."
        )

    def retrieve(self, text, used, k):
        q = self.encode([text])[0]
        # Exact squared L2, as in the original flat FAISS index.
        with lookup():
            scores = 2 * (self.vectors @ q) - self.norms - np.dot(q, q)
        available = [i for i in range(len(self.cols)) if i not in used]
        hits = rank(scores, available, k)
        used.update(dict.fromkeys(hits))
        return hits

    def complete_keys(self, initial, used):
        # Upstream's total_available is the entire index, not the initial K.
        remaining = len(initial) if self.cap_added_keys else len(self.cols) - len(used)
        for name in dict.fromkeys(self.cols[i].qualified for i in initial):
            for i in self.tables[name]:
                if not remaining:
                    return
                if i not in used and any(s in self.cols[i].name.lower() for s in ("id", "name", "code")):
                    used[i] = None
                    remaining -= 1

    def predict(self, question, evidence):
        selected = {}
        evidence = question_hint(evidence)
        query = question + ("\nEvidence: " + evidence if evidence else "")
        hits = self.retrieve(query, selected, self.top_n)
        # Freeze the source before key expansion or any tool retrieval. No routing.
        self.initial_top_column = self.cols[hits[0]].key if hits else None
        self.initial_columns = [self.cols[i].key for i in hits]
        self.complete_keys(hits, selected)
        self.expanded_columns = [self.cols[i].key for i in selected]
        schema = "\n".join(self.docs[i] for i in selected)
        candidates = dict.fromkeys(self.cols[i].db for i in selected)
        hint = "\n".join(self.hints[db] for db in candidates if db in self.hints)
        fields = knowledge_fields(with_hint(evidence, hint))
        system = SCHEMA_LINKING.format(SQL_TYPE=self.sql, SQL_OPTIMIZATION=self.tips, **fields)

        user = USER_INPUT.format(MAX_TURNS=self.max_turns, RETRIEVED_SCHEMA=json.dumps(schema, ensure_ascii=False),
                                 USER_QUESTION=question, **fields,
                                 ALL_TABLES=json.dumps(list(self.tables), ensure_ascii=False))
        messages = [dict(role="system", content=system + self.system_suffix), dict(role="user", content=user)]
        self.trace = []

        def finish(reason=None):
            link = dict(status="success", final=final(self.cols[i].key for i in selected))
            if reason:
                link.update(status="partial" if selected else "failed", message=f"{reason} at turn {turn}")
            return dict(schema_linking=link)

        for turn in range(1, self.max_turns + 1):
            try:
                if hasattr(self.chat, "fits") and not self.chat.fits(messages):
                    return finish("context_exceeded")
                answer = self.chat(messages)
            except ContextExceeded:
                return finish("context_exceeded")
            lines, actions = parse_model_output(answer)
            if not actions or len(lines) != len(actions):
                return finish("validation_error")
            feedback = []
            stopped = False
            for line, action in zip(lines, actions):
                tool = action["tool"]
                if tool == "stop":
                    stopped = True
                    break
                if tool == "schema_retrieval":
                    if not any(action[k] for k in ("table", "column", "description")):
                        return finish("validation_error")
                    text = ("column name: {column}\ntable name: {table}\n"
                            "description: {description}").format(**action)
                    added = self.retrieve(text, selected, 3)
                    result = "\n".join(self.docs[i] for i in added) or "No further matches."
                elif tool in {"sql_execution", "sql_draft"}:
                    if not action["query"].strip():
                        continue
                    result = self.explore(action["query"])
                else:
                    return finish("validation_error")
                self.trace.append(dict(turn=turn, action=action, result=result,
                                       added=[self.cols[i].key for i in added] if tool == "schema_retrieval" else []))
                feedback.append(f"Tool: {line}\nThe tool returns the following results:\n{result}")
            if stopped:
                break
            feedback.append(
                    "\nFor `@sql_execution`, if the results return column names or table names including the missing "
                    "tables or columns you think, in this turn, you must use the @schema_retrieval tool to retrieve "
                    "the missing tables or columns.\nBecause we will use initial schema and the results of "
                    "`@schema_retrieval` tool as the final schema. Please do not think that the columns obtained by "
                    "@sql_execution will be recalled. Only the columns obtained by `@schema_retrieval` can be "
                    "considered to be recalled correctly.\nPlease also pay attention to the column name like `*id`, "
                    "`*name`, `*text`, `*code` and so on. These columns are often crucial for final SQL construction, "
                    "especially for joins, filtering, and output.\nYou also need to pay attention that Some important "
                    "columns may exist in more than one table, but the initial schema may include only one instance. "
                    "This can cause critical tables to be omitted if you're not careful. Always check whether a column "
                    "name is shared across tables, and whether the other tables containing it also provide relevant "
                    "context for the question."
                )

            messages.extend([dict(role="assistant", content=answer),
                             dict(role="user", content="\n".join(feedback))])
        return finish()
