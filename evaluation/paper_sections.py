"""Table 3 and a single dataset-stratified appendix table."""
from pathlib import Path
import csv,json,hashlib

fields=['LA','FR-T','P-T','tables','FR-C','R-C','P-C','predicted']
headers=['LA ↑','FR-T ↑','P-T ↑','#Tables','FR-C ↑','R-C ↑','P-C ↑','#Cols']
order='Full D1 D2 D3 T1 T2 T3 C1 C2 C3'.split()
groups=[('Database',headers[:1]),('Table selection',headers[1:4]),('Final schema linking',headers[4:])]
settings = {
    'Full': 'HybridLink (full model)',
    'D1': 'Remove BM25 from candidate retrieval',
    'D2': 'Remove dense retrieval',
    'D3': 'Skip database reranking',
    'T1': 'Disable one-hop table expansion',
    'T2': 'Match table count using retrieval rank',
    'T3': 'Disable bridge table completion',
    'C1': 'Disable column pruning',
    'C2': 'Disable final key completion',
    'C3': 'Disable pruning and final key completion',
}


def sections(read,D,sizes,ds,save):
    campaign=D.parent/'evidence/ablation'
    audit=json.loads((campaign/'audit.json').read_bytes())
    for name in ('summary.csv','intervals.csv','samples.csv'):
        assert hashlib.sha256((campaign/name).read_bytes()).hexdigest()==audit['hashes'][name]
    results=read(D.parent/'metrics/summary.csv')
    assert len(results)==50
    for row in results:
        row['setting'] = settings[row['variant']]
    values={(r['dataset'],r['variant']):r for r in results}
    switches=read(campaign/'transitions.csv')
    assert len(switches)==15
    for r in switches:
        d,k=r['dataset'],r['variant']
        assert int(r['changed'])*3==int(values[d,k]['rerouted_or_relinked'])
        assert abs(float(values[d,k]['delta_LA'])-100*(int(r['gained'])-int(r['lost']))/int(r['n']))<1e-9
    save('ablation-routing.csv',switches)
    save('ablation-results.csv',results)
    save('ablation-paired-intervals.csv',read(D.parent/'metrics/intervals.csv'))
    save('ablation-plan.csv',[dict(id=k,setting=values['All',k]['setting'],datasets=4,n=5113,paired_seed_runs=15339,
                 changed_runs=values['All',k]['rerouted_or_relinked'],failed=values['All',k]['failed'],status='Complete') for k in order])
    for d in [*ds,'All']:
        for k in order:
            r=values[d,k]
            assert int(r['n'])==sizes.get(d,5113)
            for f in fields:
                assert abs(float(r[f])-float(values[d,'Full'][f])-float(r['delta_'+f]))<1e-9
    def rows(d):
        for k in order:
            r=values[d,k]
            label=('' if k=='Full' else k+'  ')+r['setting']
            cells=[]
            for f in fields:
                x=float(r[('' if k=='Full' else 'delta_')+f])
                if (k.startswith('T') and f=='LA') or (k.startswith('C') and f in fields[:4]):
                    assert abs(x)<1e-11
                    x='·'
                cells.append(x)
            yield label,cells,k!='Full'
    legend = 'The first row gives absolute scores. Other rows show changes from the full model in percentage points or counts per question. A dot (·) marks a fixed stage. Values round to two decimals.'
    notes = [
        'We average three paired seeds within each question, then weight all 5,113 questions equally. Each question has one database decision. Failed stages score zero.',
        'FR-T measures how often the selected tables cover every required table. P-T is mean per-question table precision. We score tables after bridging and before column selection.',
        'D1 and D2 change the five candidates and retain the same fusion rule. D3 selects the top retrieval result. T2 matches the number of tables before bridging.',
        'All table variants continue through column selection. C1 retains key completion, C2 retains pruning, and C3 removes both. Appendix A1 reports results by dataset.']
    yield 10, 'Ablation Study', groups, list(rows('All')), legend, notes
    app=[]
    for d in ds:
        for label,cells,delta in rows(d):
            if not delta:label=f'{ds[d]} · {sizes[d]:,} questions  /  Full model'
            app.append((label,cells,delta))
    yield 11, 'Ablations by Dataset', groups, app, legend, [
        'Each block uses the full HybridLink model on that dataset as its reference. We compute all differences before rounding.',
        'D1 retains column, table and database vectors, including database rules. D2 uses only BM25 for candidate retrieval. LA scores the final database choice.',
        'T1 removes one-hop expansion over inferred relationships on Spider2-Snow and declared foreign keys elsewhere. T2 may change the table count after bridging.',
        'T3 affects only declared foreign keys, so it has no effect on Spider2-Snow. Column failures preserve the scores of earlier stages.',
        'C1–C3 use the same candidate columns. Key protection during retrieval remains active. #Tables and #Cols count the selected tables and distinct physical columns.']
