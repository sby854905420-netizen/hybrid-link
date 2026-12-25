"""The two retrievers share routing, output, tie-breaking, and phase accounting."""
from time import perf_counter
from tool.columns import final


def fields(db, pos, table, column):
    values = db.get("value_descriptions")
    return column, db["column_descriptions"][pos], values[pos] if values else "", table


class TwoStage:
    def predict(self, question, evidence):
        start = perf_counter()
        query = self.query(question, evidence)
        ranked = sorted(self.databases_for(query), key=lambda pair: (-pair[1], pair[0]))
        self.db_usage = dict(elapsed_seconds=perf_counter() - start, total_tokens=0)
        self.trace = dict(top=ranked)
        if not ranked:
            return dict(database_selection=dict(status="empty", selected_db_ids=[]),
                        schema_linking=dict(status="cascade_error", root_cause_stage="database_selection"))
        db = ranked[0][0]
        hits = self.columns_for(db, query)[:self.k]
        self.trace.update(ties=sum(s == ranked[0][1] for _, s in ranked),
                          column_scores=[s for _, s in hits])
        keys = [(db, *self.columns[db][i]) for i, _ in hits]
        self.trace["ranked_columns"] = keys
        return dict(database_selection=dict(status="success", selected_db_ids=[db]),
                    schema_linking=dict(status="success", final=final(keys)))
