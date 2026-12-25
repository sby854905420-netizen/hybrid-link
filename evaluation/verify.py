"""Verify paper exports against the sealed sample ledger. Offline, no model calls."""
import csv, hashlib, json, math, statistics, subprocess, sys
from collections import defaultdict
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP

from config import dataset_root
from tool.protocol import ROOT as R, PROFILE as profile, directory
from evaluation.__main__ import verified_manifest

if not __debug__:
    raise RuntimeError("Verification requires Python assertions. Run without -O.")
verified_manifest()
D = R/"paper"
raw = R/"evidence/paper"
from openpyxl import load_workbook

def tab(name):
    if isinstance(name, str) and name in {"samples.csv", "live-evaluation-ids.csv", "schema-replay.csv",
                                           "routing-replay.csv", "ablation.csv", "ablation-intervals.csv"}:
        name = raw / name
    with (D/name).open(encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
        # Original diagnostics are kept byte-identical. Translate public names for comparison only.
        reverse = {"FR-C":"FR", "R-C":"Macro_Recall", "P-C":"Macro_Precision",
                   "FR-T":"coverage", "P-T":"precision" if name=="compact/matched-tables.csv" else "table_precision"}
        def key(k):
            return "delta_"+reverse.get(k[6:],k[6:]) if k.startswith("delta_") else reverse.get(k,k)
        return [{key(k):reverse.get(v,v) if k=="metric" else v for k,v in row.items()} for row in records]

def key(r):
    return r['method'], r['dataset'], r['seed']

def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-14), (a,b)

def compact(s):
    return ''.join(s.split())

def digest(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


seeds = list(map(str,profile['seeds']))
assert len(set(seeds)) == len(seeds) == 3
datasets = {'Spider2':('Spider2-Snow',120,1109),'MMQA':('MMQA',3128,16504),
            'BIRD':('BIRD-dev',1534,6817),'LiveSQLBench':('LiveSQLBench Large',331,2166)}
cols = dict(LA='LA', FR='FR', Macro_Recall='Macro_Recall', Macro_Precision='Macro_Precision', Avg_Pred_Cols='predicted',
            Avg_LLM_Calls='llm_calls',Avg_time='elapsed_seconds',
            Avg_Input_Tokens='input_tokens', Avg_Output_Tokens='output_tokens')
labels = [r['id'] for r in tab('live-evaluation-ids.csv')]
assert len(labels)==len(set(labels))==331 and 'cross_border_19' not in labels
ids = {}
for name,(_,n,_) in datasets.items():
    data=json.loads((dataset_root(name)/'paper/targets.json').read_bytes())
    ids[name]=[r['id'] for r in data]
    assert len(ids[name])==len(set(ids[name]))==n
    assert sum(sum(len(set(cs)) for cs in row['columns_by_table'].values()) for row in data)==datasets[name][2]
    assert all(any(row['columns_by_table'].values()) for row in data)
    if name=='LiveSQLBench':
        mapping=json.loads((dataset_root('LiveSQLBench')/'paper/id_map.json').read_bytes())
        assert [mapping[i] for i in labels]==ids[name]

def verify_usage(path, method, name, group, low_routes=None):
    data=json.loads(path.read_bytes())
    assert data['method']==method and data['dataset']==name
    predictions=data['predictions']
    for prediction, row in zip(predictions,group,strict=True):
        assert prediction['id']==row['id']
        usage=prediction['usage']
        total=usage['linking_total']
        if low_routes is None:
            close(total['elapsed_seconds'],row['elapsed_seconds'])
            assert float(row['elapsed_seconds'])>0
        else:
            close(total['elapsed_seconds'],row['elapsed_seconds'])
            close(total['elapsed_seconds'],round(usage['database_selection']['elapsed_seconds']+usage['schema_linking']['elapsed_seconds'],6))
            assert total['elapsed_seconds']>0
            for field in ('llm_calls','total_tokens'):
                assert total[field]==usage['database_selection'][field]+usage['schema_linking'][field]
            source=low_routes[row['id']]
            close(usage['database_selection']['elapsed_seconds'],round(source['efficiency']['sample_elapsed_seconds'],6))
            assert prediction['database_selection']['selected_db_ids']==[source['predicted_db_id']]
            assert prediction['stage_outputs']['selection_run']==source['run_sha256']
            assert prediction['stage_outputs']['database_selection']==source['efficiency']['requests']
        assert total['llm_calls']==int(row['llm_calls'])
        assert total['total_tokens']==int(row['input_tokens'])+int(row['output_tokens'])
        stages=prediction['stage_outputs']
        events=[e for phase in ('database_selection','schema_linking')
                for e in stages.get(phase,[]) if e.get('llm_calls',1)]
        assert len(events)==total['llm_calls']
        for field in ('input_tokens','output_tokens'):
            assert sum(e[field] for e in events)==int(row[field])

import xml.etree.ElementTree as ET
names=dict(bm25='BM25 · Top 20',embedding='Embedding · Top 20',sxfmr='SXFMR · 20 tables',
           single_prompt='Single-Prompt',link='LinkAlign',autolink='AutoLink · Cross-DB',hybrid_link='HybridLink')
low=R/'evidence/timed'
seal=json.loads((low/'selection/sealed.json').read_bytes())
assert seal['source']=='hybrid_top5_low_timed' and seal['effort']=='low' and seal['answers']==digest(low/'answers.json')
audit=json.loads((low/'audit.json').read_bytes())
assert audit['changed']==159 and audit['reused']==15180 and audit['samples']==15339
for auxiliary in ('hybrid-timing.csv', 'retrieval-ablation.csv'):
    assert digest(D/auxiliary) == digest(raw/auxiliary), auxiliary
timings={r['dataset']:r for r in tab('hybrid-timing.csv')}
timed_summary={r['dataset']:r for r in tab(low/'summary.csv')}
reruns={(r['dataset'],r['id'],r['seed']) for r in tab(low/'rerun.csv')}
assert len(reruns)==159 and reruns=={(r['dataset'],r['id'],r['seed']) for r in tab(low/'changed-seeds.csv')}
assert all(r['status']=='success' for r in tab(low/'rerun.csv'))
plan=tab('run-plan.csv')
runs=tab('runs.csv')
samples=defaultdict(list)
for row in tab('samples.csv'):
    samples[key(row)].append(row)
expected={(m,d,s) for m in names for d in datasets if not (m=='autolink' and d=='Spider2')
          for s in ([''] if m in ('bm25','embedding','sxfmr') else seeds)}
assert len(runs)==len(plan)==len(expected)==57
assert {key(r) for r in plan}=={key(r) for r in runs}==set(samples)==expected
assert sum(map(len,samples.values()))==76335
baseline = {key(r):r for r in tab(raw/'runs.csv')}
for item in runs:
    orig = baseline[key(item)]
    for col in cols:
        if orig[col]:close(orig[col],item[col])
        else:assert not item[col]
    assert orig['sha256']==item['sha256']
jobs={key(r):r for r in plan}
matrix=tab('matrix.csv')
tasks=tab('experiments.csv')
assert len(tasks)==len(matrix)==28
by_name={(r['method'],r['dataset']):r for r in matrix}
assert len(by_name)==28
source={}
for d,(label,n,total) in datasets.items():
    assert [r['method'] for r in matrix if r['dataset']==label]==list(names.values())
    gold={r['id']:r['db_id'] for r in json.loads((dataset_root(d)/'paper/targets.json').read_bytes())}
    path=low/'selection'/f'{d}.json'
    assert digest(path)==seal['files'][d]
    routes=json.loads(path.read_bytes())
    assert [r['id'] for r in routes]==ids[d]
    source[d]={r['id']:r for r in routes}
    close(timings[d]['selection_seconds'],timed_summary[d]['mean_selection_seconds'])
    close(timings[d]['selection_input_tokens'],timed_summary[d]['mean_input_tokens'])
    close(timings[d]['selection_output_tokens'],timed_summary[d]['mean_output_tokens'])
    close(by_name['HybridLink',label]['LA'],100*int(timed_summary[d]['hits'])/n)
    assert abs(float(timings[d]['total_seconds'])-float(by_name['HybridLink',label]['Avg_time']))<1e-6
    assert all(r['selector_source']=='hybrid_top5_low' and r['status']=='success' for r in routes)
    for m,name in names.items():
        entry=by_name[name,label]
        assert int(entry['n'])==n
        subset=[r for r in runs if r['method']==m and r['dataset']==d]
        task,=[t for t in tasks if t['method']==name and t['dataset']==label]
        assert len(subset)==int(task['runs']) and task['status']==('Complete' if subset else 'Cancelled')
        for run in subset:
            idx=key(run)
            rows=samples[idx]
            assert int(run['n'])==n and [r['id'] for r in rows]==ids[d]
            assert sum(int(r['recall_gold']) for r in rows)==total
            folder=R/jobs[idx]['folder']
            path=folder/'prediction.json'
            assert digest(path)==run['sha256']
            if m=='hybrid_link':
                assert folder==directory(d,m,int(run['seed']))
                sealed=json.loads((folder/'sealed.json').read_bytes())
                assert sealed['count']==n and sealed['sha256']==run['sha256']
                verify_usage(path,m,d,rows,source[d])
            for r in rows:
                assert r['gold_db']==gold[r['id']]
                if m=='hybrid_link':
                    assert int(r['LA'])==(gold[r['id']]==source[d][r['id']]['predicted_db_id'])
                h,g,k=map(int,(r['recall_hit'],r['recall_gold'],r['predicted']))
                assert 0<=h<=min(k,g) and g>0
                close(h/g,r['Macro_Recall'])
                close(h/k if k else 0,r['Macro_Precision'])
                assert int(r['FR'])==(h==g and r['table_hit']==r['table_gold'])
            for f,x in cols.items():
                if m=='autolink' and f=='LA':
                    assert run[f]=='' and all(r[x]=='' for r in rows)
                else:
                    close(math.fsum(float(r[x]) for r in rows)/n,run[f])
        for i,f in enumerate(cols):
            if not subset or (m=='autolink' and f=='LA'):
                assert entry[f]=='—'
            else:
                close(entry[f],statistics.fmean(float(run[f]) for run in subset)*(100 if i<4 else 1))
assert sum(int(r['sl_overflow']) for r in baseline.values() if r['method']=='single_prompt' and r['dataset']=='Spider2')==5
print('Verified 57 sealed runs and 76,335 samples.')

routing=defaultdict(list)
schema=defaultdict(list)
for r in tab('routing-replay.csv'):routing[r['dataset']].append(r)
for r in tab('schema-replay.csv'):schema[r['dataset']].append(r)
for d in datasets:
    assert [r['id'] for r in routing[d]]==ids[d]
    assert [(r['id'],r['seed']) for r in schema[d]]==[(i,s) for s in seeds for i in ids[d]]
    for s in seeds:
        for r,rec,z in zip(samples['hybrid_link',d,s],routing[d],[x for x in schema[d] if x['seed']==s],strict=True):
            assert r['LA']==rec['full']

            for f in ('FR','Macro_Recall','Macro_Precision','predicted'):
                close(z['full_'+f],r[f])
# Recompute every variant from raw scores without assuming unchanged winners.
fixed_dir=R/'evidence/channels'
fixed=tab(fixed_dir/'fixed-rows.csv')
raw_checks={(r['dataset'],r['id'],r['variant']):int(r['hit']) for r in fixed}
assert len(raw_checks)==len(fixed)==5113*9
for d,rows in routing.items():
    for r in rows:
        for k in ('full','judge','retrieval','weight25','weight75','no_col','no_bm25','no_table','no_db'):
            assert int(r[k])==raw_checks[d,r['id'],k]
ab={}
intervals={(r['dataset'],r['metric']):r for r in tab('ablation-intervals.csv')}
for row in tab('ablation.csv'):
    d,stage,v,f=(row[k] for k in ('dataset','stage','variant','metric'))
    base='bridge' if stage=='tables' else 'full'
    def field(x):
        return x if stage=='route' else ('no_keys' if x=='nokeys' else x)+'_'+f
    rows=routing[d] if stage=='route' else schema[d]
    scale=1 if f in ('size','predicted') else 100
    avg=lambda x:statistics.fmean(float(r[field(x)]) for r in rows)*scale
    close(avg(v),row['value'])
    assert abs(avg(v)-avg(base)-float(row['delta']))<1e-10
    assert sum(int(row[k]) for k in ('higher','lower','equal'))==datasets[d][1]
    if v!=base:
        interval=intervals[d,field(v)]
        close(interval['delta'],row['delta'])
        assert float(interval['lower95'])<=float(interval['upper95'])
    ab[d,stage,v,f]=float(row['value'])
assert len(ab)==136 and len(intervals)==104
assert tab('retrieval-ablation.csv')==tab(fixed_dir/'recall.csv')
pools=defaultdict(list)
for row in tab(fixed_dir/'pools.csv'):
    pools[row['dataset'],row['omitted']].append(row)
assert len(pools)==16
for (d,variant),rows in pools.items():
    assert [r['id'] for r in rows]==ids[d]
    n=len(rows)
    gold={r['id']:r['db_id'] for r in json.loads((dataset_root(d)/'paper/targets.json').read_bytes())}
    for r in rows:
        for k in ('original','variant'):
            pool=json.loads(r[k])
            assert len(set(pool))==len(pool)==5
            prefix='full' if k=='original' else 'variant'
            assert int(r[prefix+'_hit'])==(gold[r['id']] in pool)
            assert int(r[prefix+'_top1_hit'])==(gold[r['id']]==pool[0])
    for f,k in [('coverage','hit'),('first','top1_hit')]:
        ab[d,'recall','full',f]=100*sum(int(r['full_'+k]) for r in rows)/n
        ab[d,'recall',variant,f]=100*sum(int(r['variant_'+k]) for r in rows)/n
print('Verified fixed-pool routing, table stages and 2 x 2 column ablations.')

wb=load_workbook(D/'HybridLink.xlsx',data_only=True)
pdf=Path(sys.argv[1]) if len(sys.argv)>1 else D/'HybridLink.pdf'
pages=subprocess.check_output(['pdftotext','-layout',str(pdf),'-']).decode().split('\f')
doc=ET.fromstring(subprocess.check_output(['pdftohtml','-xml','-hidden','-stdout',str(pdf)]))
red={x.attrib['id'] for x in doc.iter('fontspec') if x.attrib['color'].lower().startswith('#b3163')}
md=(D/'HybridLink.md').read_text().split('## ')[1:]
html=(D/'HybridLink.html').read_text()
assert len(pages)==3 and not pages[-1].strip() and len(md)==4 and len(wb.worksheets)==8
for text in [*pages,*md,html,(D/'experiments.md').read_text(),(D/'snapshot.txt').read_text(),
             *(str(c.value) for ws in wb for row in ws for c in row)]:
    assert not any(x in compact(text.replace('(HybridLink.md)','')).lower() for x in ('mdb-link','hybridlink·top3','dbcopilot','等待','99,618','93项评估'))
# Verify against individual gold ranks, independently of the renderer.
import itertools
combos=[''.join(c) for length in range(1,5) for c in itertools.combinations('BCTD',length)]
per_question=tab(fixed_dir/'per-question-ranks.csv')
rank_metrics=('top1','recall5','mrr100','mean_rank')
assert len(per_question)==5113
ranking={}
for row in tab(fixed_dir/'rankings.csv'):
    d,v=row['dataset'],row['combination']
    rows=[r for r in per_question if r['dataset']==d]
    assert [r['id'] for r in rows]==ids[d]
    rr=[int(r[v]) for r in rows]
    assert len(rr)==int(row['n']) and min(rr)>=1 and max(rr)<=int(row['db_count'])
    assert rr.count(1)==int(row['hits1']) and sum(x<=5 for x in rr)==int(row['hits5'])
    values=[100*rr.count(1)/len(rr),100*sum(x<=5 for x in rr)/len(rr),statistics.fmean(100/x for x in rr),statistics.fmean(rr)]
    for k,x in zip(rank_metrics,values):
        close(row[k],x)
    if len(v)>=3:
        removed={'BCTD':'full','CTD':'bm25','BTD':'column','BCD':'table','BCT':'database'}[v]
        close(values[0],ab[d,'recall',removed,'first'])
        close(values[1],ab[d,'recall',removed,'coverage'])
    ranking[d,v]=values
assert set(ranking)==set(itertools.product(datasets,combos))
diffs=defaultdict(list)
orders=tab(fixed_dir/'orders.csv')
assert len(orders)==len({(r['dataset'],r['order'],r['step']) for r in orders})==288
for row in orders:
    d,v,k,pos=row['dataset'],row['order'],row['add'],int(row['step'])
    assert sorted(v)==sorted('BCTD') and pos in (2,3,4) and v[pos-1]==k
    def prefix(n):
        return ranking[d,''.join(c for c in 'BCTD' if c in v[:n])]
    changes=[a-b for a,b in zip(prefix(pos),prefix(pos-1))]
    for field,x in zip(rank_metrics,changes):
        assert abs(float(row[field])-x)<1e-10
    diffs[d,k].append(changes)

# Verify every displayed new value from the paired ledger, including unchanged questions.
trial=R/'evidence/ablation'
audit=json.loads((trial/'audit.json').read_bytes())
for name,expected in audit['hashes'].items():assert digest(trial/'source'/(name+'.txt') if name.endswith('.py') else trial/name)==expected,name
for new,old in zip(tab("ablation-results.csv"), tab(trial/"summary.csv"), strict=True):
    for k,v in old.items():
        if k == "setting":
            from evaluation.paper_sections import settings
            assert new[k]==settings[new['variant']]
        elif k in ("dataset", "variant"):assert new[k]==v
        else:assert abs(float(new[k])-float(v))<1e-9
for new,old in zip(tab("ablation-paired-intervals.csv"), tab(trial/"intervals.csv"), strict=True):
    for k,v in old.items():
        if k in ("dataset", "metric", "variant"):assert new[k]==v
        else:assert abs(float(new[k])-float(v))<1e-9
assert len(tab('ablation-paired-intervals.csv'))==360
assert tab('ablation-routing.csv')==tab(trial/'transitions.csv')
summary={(r['dataset'],r['variant']):r for r in tab('ablation-results.csv')}
assert len(summary)==50
all_fields='LA coverage table_precision tables FR Macro_Recall Macro_Precision predicted'.split()
codes='Full D1 D2 D3 T1 T2 T3 C1 C2 C3'.split()
from collections import Counter
intervals=tab('ablation-paired-intervals.csv')
assert {(r['dataset'],r['variant'],r['metric']) for r in intervals}==set(itertools.product([*datasets,'All'],codes[1:],all_fields))
for r in intervals:
    close(r['delta'],summary[r['dataset'],r['variant']]['delta_'+r['metric']])
    assert float(r['lower95'])<=float(r['upper95'])
totals=defaultdict(Counter)
denoms=Counter()
failed=Counter()
changes=Counter()
indices={d:{identifier:i for i,identifier in enumerate(ids[d])} for d in datasets}
trial_routes={d:json.loads((trial/(d+'-routes.json')).read_bytes()) for d in datasets}
seen=set()
with (trial/'samples.csv').open(encoding='utf-8-sig') as fp:
    for r in csv.DictReader(fp):
        d,v,identifier,seed=(r[k] for k in ('dataset','variant','id','seed'))
        i=indices[d][identifier]
        key=(d,v,identifier,seed)
        assert v in codes and seed in seeds and key not in seen
        seen.add(key)
        decision=trial_routes[d][i]
        assert decision['id']==identifier
        db=decision[v if v.startswith('D') else 'full']
        assert int(r['LA'])==int(db==samples['hybrid_link',d,seed][i]['gold_db'])
        if r['failed']:assert all(float(r[x])==0 for x in all_fields[4:])
        for group in (d,'All'):
            denoms[group,v]+=1
            failed[group,v]+=int(bool(r['failed']))
            changes[group,v]+=int(r['changed'])
            for k in all_fields:totals[group,v][k]+=float(r[k])
assert len(seen)==153390
for (d,v),r in summary.items():
    n=denoms[d,v]
    assert n==int(r['seed_runs'])==3*int(r['n'])
    assert failed[d,v]==int(r['failed']) and changes[d,v]==int(r['rerouted_or_relinked'])
    for k in all_fields:
        factor=1 if k in ('tables','predicted') else 100
        value=totals[d,v][k]*factor/n
        assert abs(value-float(r[k]))<1e-9,(d,v,k,value,r[k])
        assert abs(value-float(summary[d,'Full'][k])-float(r['delta_'+k]))<1e-9
    if d=='All':continue
    if v=='Full':
        for k in ('LA','FR','Macro_Recall','Macro_Precision'):
            close(r[k],by_name['HybridLink',datasets[d][0]][k])
    if v in ('T3','Full'):
        for k,metric in [('tables','size'),('table_precision','precision'),('coverage','coverage')]:
            close(r[k],ab[d,'tables','chosen' if v=='T3' else 'bridge',metric])
    if v=='D3':close(r['LA'],ab[d,'route','retrieval','LA'])
    if v=='T2':
        prev,=[x for x in tab('compact/matched-tables.csv') if x['dataset']==d and x['variant']=='rank_bridge']
        for a,b in [('coverage','coverage'),('table_precision','precision'),('tables','size')]:close(r[a],prev[b])
    if v in ('C1','C2','C3'):
        for k in all_fields[4:]:close(r[k],ab[d,'columns',{'C1':'unpruned','C2':'nokeys','C3':'raw'}[v],k])
for sheet,groups in [(2,['All']),(3,list(datasets))]:
    ws=wb.worksheets[sheet]
    assert compact(ws.title) in compact(pages[sheet//3])
    for idx,(d,v) in enumerate(itertools.product(groups,codes),6):
        r=summary[d,v]
        label=ws.cell(idx,1).value
        if v!='Full':assert label.startswith(v)
        elif d!='All':assert datasets[d][0] in label
        line=[label]
        for j,k in enumerate(all_fields,2):
            cell=ws.cell(idx,j)
            assert not cell.font.bold and not cell.font.color.rgb.endswith('B31635')
            val=float(r[k if v=='Full' else 'delta_'+k])
            if (v.startswith('T') and k=='LA') or (v.startswith('C') and j<6):
                assert cell.value=='·' and abs(val)<1e-9
                line.append('·')
            else:
                close(cell.value,val)
                text='0.00' if abs(val)<.005 else format(val,'.2f' if v=='Full' else '+.2f')
                line.append(text)
        assert compact(''.join(line)) in compact(pages[sheet//3]),line
        assert '| '+' | '.join(line)+' |' in md[sheet],line
print('Verified 153,390 paired rows, 360 intervals, 10 body rows and 40 appendix rows.')

variants=list(names.values())
count=0
highlighted=[]
for i,fields in enumerate((list(cols)[:4],list(cols)[4:])):
    ws=wb.worksheets[i]
    assert compact(ws.title) in compact(pages[0])
    wanted=[]
    for index,v in enumerate(variants,6):
        name=ws.cell(index,1).value
        assert name==v
        line=[name]; marked=[name]
        for j,(d,f) in enumerate(((d,f) for d in datasets for f in fields),2):
            cell=ws.cell(index,j)
            expected=by_name[v,datasets[d][0]][f]
            def fmt(x):
                return x if isinstance(x,str) else '0' if not x else f'{x:.6f}' if f=='Avg_time' else str(Decimal(format(x,'.15g')).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))
            val=fmt(cell.value)
            if isinstance(cell.value,str):
                assert val==expected
                win=False
            else:
                close(cell.value,expected)
                numeric=[float(fmt(ws.cell(a,j).value)) for a in range(6,6+len(variants)) if not isinstance(ws.cell(a,j).value,str)]
                win=float(val)==(min if i==1 else max)(numeric)
            assert cell.font.bold==win and cell.font.color.rgb.endswith('B31635')==win
            if win:wanted.append(val)
            line.append(val);marked.append('**'+val+'**' if win else val)
        assert compact(''.join(line)) in compact(pages[0]),line
        assert '| '+' | '.join(marked)+' |' in md[i]
    assert ws.cell(6+len(variants),1).value is None
    assert md[i].count('| HybridLink |')==1
    highlighted.extend(wanted)
    count+=len(wanted)
    print(ws.title, len(wanted), 'best cells verified')
actual=[x for x in doc.iter('text') if x.attrib['font'] in red]
assert all(x.find('b') is not None for x in actual)
assert [''.join(x.itertext()).strip() for x in actual]==highlighted
assert html.count('class="best"')==count
assert [r['id'] for r in tab('ablation-plan.csv')]==codes
print('2 pages, 4 tables,',count,'main table highlights, 9 paired contrasts, all questions retained.')

for i in (0,2,3):
    labels = ["FR-C","R-C","P-C"] + (["FR-T","P-T"] if i else [])
    headers = [c.value for c in wb.worksheets[i][5] if c.value]
    for field in labels:
        assert field+' ↑' in headers and field in md[i] and field in pages[i//3]
for filename,indices in [('main.pdf',[0]),('appendix.pdf',[1]),('compact/HybridLink-Table3.pdf',[0]),
                         ('compact/HybridLink-ablation.pdf',[0,1])]:
    parts=subprocess.check_output(['pdftotext','-layout',str(D/filename),'-']).decode().split('\f')[:-1]
    assert len(parts)==len(indices)
    for j,page in zip(indices,parts):
        expected=compact(pages[j])
        if j==0 and filename.startswith('compact/'):
            expected=expected[expected.index('Table3'):]
        assert compact(page)==expected, filename
print("Verified headers, main and appendix exports, and both standalone ablation PDFs.")

import re
assert not re.search(r"[\u3400-\u9fff]", "".join(pages)+html+"".join(md))
print("English tables confirmed.")
