"""Single-stage interventions for the V1 Top-9/30 pipeline."""
from hybridlink.column_selection.selection import complete, tables_after_completion
from hybridlink.table_selection import complete_tables


def no_hop(index, queries, ranked):
    direct = set().union(*(index.seeds(index.channels(*q)) for q in queries))
    return [t for t in ranked if t in direct]


def table_targets(trace, edges):
    pool, chosen = trace['table_candidates'], trace['selected_tables']
    assert trace['completed_tables'] == complete_tables(pool, chosen, edges)
    return {'T2': complete_tables(pool, pool[:len(chosen)], edges), 'T3': chosen}


def column_variants(trace, primary, edges):
    tables = trace['completed_tables']
    candidates = set(map(tuple,trace['column_candidates']))
    kept = set(map(tuple,trace['kept_columns']))
    assert kept <= candidates
    for variant,columns in [('Full',complete(kept,tables,primary,edges)),
                            ('C1',complete(candidates,tables,primary,edges)),
                            ('C2',kept), ('C3',candidates)]:
        yield variant, tables_after_completion(tables,columns), sorted(columns)
