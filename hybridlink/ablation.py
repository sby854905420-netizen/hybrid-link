"""Reconstruct the nine paired interventions offline from recorded requests, without labels."""
import json
from collections import Counter

import numpy as np

from config import dataset_root
from hybridlink import low, router
from evaluation import archive
from hybridlink.column_selection import complete
from hybridlink.table_selection import complete_tables
from tool.json_utils import load_json
from tool.prediction_store import normalize_snowflake_table_name
from tool.protocol import DATASETS, PROFILE, ROOT, SEEDS, directory

EVIDENCE = ROOT / 'evidence'
ABL = EVIDENCE / 'ablation'


def require(condition, where):
    if not condition:
        raise ValueError(f'Ablation replay mismatch at {where}')


def receipts(folder, count):
    job = load_json(folder/'job.json')
    results = load_json(folder/'answers.json')
    require(len(job['rows']) == count and results['job'] == low.digest(job), folder.name)
    archive.validate_receipts(job, results['answers'])
    return results['answers']


def keys(db):
    cols = {i:(db['table_names'][j], c) for i,(j,c) in enumerate(db['column_names'])
            if j >= 0 and c != '*'}
    primary = {cols[i] for g in db.get('primary_keys', []) for i in (g if isinstance(g,list) else [g])}
    return primary, [(cols[i], cols[j]) for i,j in db.get('foreign_keys', [])]


def selections(ds, refs, answers, used):
    """Rerank D1/D2 after changing recall only. D3 bypasses reranking."""
    _, original = archive.candidates(ds)
    pools = load_json(ABL / f'{ds}.json')
    selected = archive.decisions(ds)
    routes = load_json(ABL / f'{ds}-routes.json')
    with np.load(EVIDENCE/'channels'/f'{ds}-channels.npz', allow_pickle=False) as cache:
        names, ids, scores = cache['names'], cache['ids'], cache['channels']
    mapping = {}
    for k in ('Full','D1','D2','D3'):
        rows = []
        for r, v, c, sel, q, s in zip(routes,pools,original,selected,ids,scores,strict=True):
            require(q == r['id'] == v['id'] == c['id'] == sel['id'], ds)
            src = v[k] if k in ('D1','D2') else c
            if k in ('D1','D2'):
                channels = [1,2,3] if k == 'D1' else [0]
                top = np.argsort(-s[channels].mean(axis=0), kind='stable')[:5]
                require([e['db'] for e in src['candidates']] == names[top].tolist(), (ds,k,q))
                require(np.array_equal([e['channels'] for e in src['candidates']], s[:,top].T), (ds,k,q))
            index = refs[ds,q].get(k)
            if k == 'D3':
                events, source = [], 'retrieval_top1'
                db = c['candidates'][0]['db']
            else:
                if index is None:
                    events, source = sel['efficiency']['requests'], 'full'
                    require(src['options'] == c['options'], (ds,k,q))
                else:
                    answer = answers[index]
                    used.add(index)
                    fields = ('status','logits','thinking_tokens','output_tokens','finish','elapsed_seconds',
                              'llm_calls','input_tokens','total_tokens','cached_tokens')
                    events, source = [{f:answer[f] for f in fields}], 'reranked'
                db = router.fuse(src, events[0]['logits'])
            require(db == r[k if k != 'Full' else 'full'], (ds,k,q))
            rows.append(dict(id=str(q), selected_db_ids=[db], candidates=src['candidates'],
                             options=src['options'] if events else [], source=source, requests=events))
        folder = ROOT/ds/'hybridlink'
        if k != 'Full':
            folder = folder/'ablation'/k
        require(rows == load_json(folder/'database_selection.json')['predictions'], (ds,k))
        mapping[k] = rows
    return mapping


def reconstruct(ds, seed, i, k, row, slot, pools, graph, used):
    """Reuse unchanged stages. Rebuild changed stages from their sealed responses."""
    db, = slot['selected_db_ids']
    trace = row['stage_outputs']
    pool = pools[db]['T1' if k=='T1' else 'pool']
    tables = trace.get('completed_tables', [])
    chosen = trace.get('selected_tables', [])
    events = trace['schema_linking']
    fail = trace.get('failed_stage', '')
    reason = trace.get('error')
    source = 'full_reuse'
    if k == 'T2':
        chosen = pool[:len(chosen)]
    target = chosen if k == 'T3' else complete_tables(pool,chosen,graph[db][1]) if k == 'T2' else tables
    changed = (row['database_selection']['selected_db_ids'] != [db] or
               (k == 'T1' and pool != trace['table_candidates']) or target != tables)
    path = ABL/'results'/ds/f'{k}-{seed}-{i}.json'
    require(changed == path.is_file(), path)
    if changed:
        result = load_json(path)
        require((row['id'],k,db,seed,i,ds) == tuple(result[f] for f in
                ('id','variant','db','seed','index','dataset')), path)
        tables = result['tables']
        chosen = result.get('selected', chosen if k in ('T2','T3') else [])
        fail, reason = result.get('failed',''), result.get('reason')
        columns, source = result['columns'], 'changed_inputs'
        if k in ('T2','T3'):
            require(tables == target, path)
        elif fail != 'table':
            require(tables == complete_tables(pool, chosen, graph[db][1]), path)
        require(set(tables) <= set(pool) and all(t in tables for t,_ in columns), path)
        prior = {a.get('request_sha256'):a for a in events}
        events = [a for a in events if a['stage']=='table.prediction'] if k=='T3' else []
        for event in result['events']:
            key = event['key']
            if event['reused_original']:
                entry = prior[key]
            else:
                used.add(key)
                entry = load_json(ABL/'ledger'/(key+'.json'))
                require(entry['stage'] == event['stage'] and entry['status'] == 'success', path)
            require(entry['request_sha256'] == key, path)
            events.append(dict(entry, stage=event['stage']+'.prediction', attempt=event['attempt'],
                               reused_original=event['reused_original']))
    elif k.startswith('C'):
        source = 'deterministic_replay'
        if k in ('C1','C3'):
            if fail == 'column':
                fail = ''
            events = [a for a in events if a['stage']=='table.prediction']
        columns = set(map(tuple, trace.get('kept_columns' if k=='C2' else 'column_candidates',[])))
        columns = sorted(complete(columns,tables,*graph[db]) if k == 'C1' else columns)
    else:
        if k == 'T2':
            events = [a for a in events if a['stage']!='table.prediction']
        final = row['schema_linking']['final']
    if source != 'full_reuse':
        def norm(table):
            return normalize_snowflake_table_name(db,table) if ds=='Spider2' else table
        final = dict(tables=[dict(db_id=db,table=norm(t)) for t in tables] if not fail else [],
                     columns=[dict(db_id=db,table=norm(t),column=c) for t,c in columns] if not fail else [])
    stages = dict(relation_source=trace.get('relation_source'), table_candidates=pool, selected_tables=chosen,
                  completed_tables=tables, database_selection=slot['requests'], schema_linking=events)
    if not changed:
        for field in ('column_candidates','kept_columns','removed_names'):
            if field in trace and (field=='column_candidates' or k not in ('C1','C3')):
                stages[field] = trace[field]
    if fail:
        stages['failed_stage'] = fail
    record = {f:row[f] for f in ('id','question','sql_dialect','external_knowledge')}
    return dict(record, database_selection=dict(status='success',selected_db_ids=[db]),
                schema_linking=dict(status='failed' if fail else 'success',stages=[],final=final),
                usage=None, status='partial' if fail else 'success',
                error=dict(stage=fail,message=reason) if fail else None,
                stage_outputs=stages, linking_source=source)


def verify():
    receipts(EVIDENCE/'timed', sum(DATASETS.values()))
    answers = receipts(ABL, 7779)
    refs = {(x['dataset'],x['id']):x for x in load_json(ABL/'requests.json')}
    reranked, used, counts = set(), set(), Counter()
    for ds in DATASETS:
        routes = selections(ds, refs, answers, reranked)
        graph = {db['db_id']:keys(db) for db in load_json(dataset_root(ds)/'db_info.json')}
        pools = load_json(ABL/f'{ds}-queries-a.json')
        for a,b in zip(pools, load_json(ABL/f'{ds}-queries-b.json'), strict=True):
            require(not a.keys() & b.keys(), ds)
            a.update(b)
        for seed in SEEDS:
            base = directory(ds,'hybrid_link',seed)
            full = load_json(base/'prediction.json')['predictions']
            counts['Full'] += len(full)
            for k in PROFILE['variants'][1:]:
                slots = routes[k if k.startswith('D') else 'Full']
                exported = load_json(base/'ablation'/k/'prediction.json')['predictions']
                for i, (x, slot, pool, y) in enumerate(zip(full,slots,pools,exported,strict=True)):
                    require(x['id']==slot['id'], (ds,k,seed,i))
                    replay = reconstruct(ds, seed, i, k, x, slot, pool, graph, used)
                    require(replay == y, (ds,k,seed,i,[f for f in replay if replay[f]!=y.get(f)]))
                    counts[replay['linking_source']] += 1
    require((sum(counts.values()), counts['changed_inputs'], len(reranked), len(used)) ==
            (153390,17189,7779,20886), counts)
    return dict(rows=sum(counts.values()), sources=counts, reranked=len(reranked), requests=len(used))


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
