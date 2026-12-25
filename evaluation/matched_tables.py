"""Offline design check for the cardinality-matched table selector. No inference."""
import csv
from statistics import fmean

from config import dataset_root
from evaluation.evaluate_metrics import column_metrics, Spider2TableResolver
from evaluation.linking import physical_catalog
from hybridlink.ablation import keys
from hybridlink.table_selection import complete_tables
from tool.json_utils import load_json as load
from tool.prediction_store import normalize_snowflake_table_name
from tool.protocol import ROOT, PROFILE, directory
from tool.provenance import sha256 as digest

OUT = ROOT/'paper/compact'


def main():
    with (ROOT/'evidence/paper/schema-replay.csv').open(encoding='utf-8-sig') as f:
        ref={(r['dataset'],int(r['seed']),r['id']):r for r in csv.DictReader(f)}
    assert len(ref)==15339
    runs=[]
    for ds,n in PROFILE['datasets'].items():
        data=load(dataset_root(ds)/'db_info.json')
        graph={db['db_id']:keys(db)[1] for db in data}
        resolver=Spider2TableResolver({db['db_id']:db['table_names'] for db in data}) if ds=='Spider2' else None
        catalog=physical_catalog(data,resolver)
        gold=load(dataset_root(ds)/'paper/targets.json')
        del data
        for seed in PROFILE['seeds']:
            folder=directory(ds,'hybrid_link',seed)
            path=folder/'prediction.json'
            assert digest(path)==load(folder/'sealed.json')['sha256']
            rows=load(path)['predictions']
            assert len(rows)==n
            for row,g in zip(rows,gold,strict=True):
                assert row['id']==g['id']
                db,=row['database_selection']['selected_db_ids']
                trace=row['stage_outputs']
                pool=trace['table_candidates']
                chosen=trace.get('selected_tables',[])
                full=trace.get('completed_tables',[])
                assert len(set(pool))==len(pool) and len(set(chosen))==len(chosen)
                ranked=pool[:len(chosen)]
                assert complete_tables(pool,chosen,graph[db])==full
                rank_bridge=complete_tables(pool,ranked,graph[db])
                no_bridge=complete_tables(pool,chosen,[])
                assert set(no_bridge)==set(chosen)
                r=ref.pop((ds,seed,g['id']))
                rec=dict(dataset=ds,changed_matched=int(rank_bridge!=full),changed_bridge=int(no_bridge!=full),
                         failed_table=int(trace.get('failed_stage')=='table'))
                for label,ts in [('chosen',chosen),('rank',ranked),('bridge',full),('rank_bridge',rank_bridge)]:
                    pred=[dict(db_id=db,table=normalize_snowflake_table_name(db,t) if resolver else t) for t in ts]
                    m=column_metrics(g,{'schema_linking':{'final':{'tables':pred,'columns':[]}}},resolver,catalog=catalog)
                    for k,x in [('coverage',int(m['table_hit']==m['table_gold'])),('size',len(ts)),
                                ('precision',m['table_hit']/len(ts) if ts else 0)]:
                        rec[label+'_'+k]=x
                        if label in ('chosen','bridge'):assert float(r[label+'_'+k])==x
                runs.append(rec)
        print(ds,'checked',flush=True)
    assert not ref
    summaries=[]
    for ds in ['All',*PROFILE['datasets']]:
        rows=[r for r in runs if ds=='All' or r['dataset']==ds]
        for variant in ['bridge','rank_bridge','chosen','rank']:
            base='chosen' if variant=='rank' else 'bridge'
            out=dict(dataset=ds,variant=variant,reference=base,runs=len(rows),
                     changed_matched=sum(r['changed_matched'] for r in rows),
                     changed_bridge=sum(r['changed_bridge'] for r in rows),
                     table_failures=sum(r['failed_table'] for r in rows))
            for k in ['coverage','precision','size']:
                scale=1 if k=='size' else 100
                metric = {'coverage':'FR-T', 'precision':'P-T'}.get(k, k)
                out[metric]=scale*fmean(r[variant+'_'+k] for r in rows)
                out['delta_'+metric]=scale*fmean(r[variant+'_'+k]-r[base+'_'+k] for r in rows)
            summaries.append(out)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'matched-tables.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]))
        w.writeheader()
        w.writerows(summaries)
if __name__=='__main__':
    main()
