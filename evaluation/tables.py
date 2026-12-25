"""Render the current HybridLink paper. Raw historical campaigns stay separate."""
import csv, json, sys, statistics as st
from collections import defaultdict
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from datetime import datetime, timezone
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.page import PageMargins

from tool.protocol import ROOT, PROFILE as profile, directory
from evaluation.__main__ import compare, check
D = ROOT / "paper"
D.mkdir(parents=True, exist_ok=True)
source = ROOT / "evidence/paper"
low = ROOT / "evidence/timed"
ds={'Spider2':'Spider2-Snow','MMQA':'MMQA','BIRD':'BIRD-dev','LiveSQLBench':'LiveSQLBench Large'}
sizes=profile['datasets']
seeds=list(map(str,profile['seeds']))
assert sizes==dict(Spider2=120,MMQA=3128,BIRD=1534,LiveSQLBench=331)
methods=dict(bm25='BM25 · Top 20',embedding='Embedding · Top 20',sxfmr='SXFMR · 20 tables',
             single_prompt='Single-Prompt',link='LinkAlign',autolink='AutoLink · Cross-DB',hybrid_link='HybridLink')
fixed={'bm25','embedding','sxfmr'}
quality={k:k for k in ('LA','FR-C','R-C','P-C')}
eff=dict(Avg_Pred_Cols='#Cols',Avg_LLM_Calls='Calls',Avg_time='Time (s)',Avg_Input_Tokens='In tok',Avg_Output_Tokens='Out tok')
def read(p):
    with p.open(encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))
def save(name,rows):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
runs=read(ROOT/"metrics/runs.csv")
partial_count=len(json.loads((low/'audit.json').read_bytes())['partial'])
assert len(runs)==57
by=defaultdict(list)
for r in runs:
    by[r['method'],r['dataset']].append(r)
plan=[]; matrix=[]; tasks=[]; main={}
for d,label in ds.items():
    for m,name in methods.items():
        rows=by[m,d]
        cancelled=m in profile['excluded_methods'].get(d,[])
        expected=[] if cancelled else [''] if m in fixed else seeds
        assert sorted(r['seed'] for r in rows)==sorted(expected)
        vals={}
        for f in {**quality,**eff}:
            if cancelled or (m=='autolink' and f=='LA'):
                val='—'
            else:
                values=[float(r[f])*(100 if f in quality else 1) for r in rows]
                if f=='LA' and m=='hybrid_link':
                    assert len(set(values))==1
                val=values[0] if f=="LA" and m=="hybrid_link" else st.fmean(values)
            vals[f]=val
        main[d,m]=vals
        matrix.append(dict(group='Main',method=name,dataset=label,n=sizes[d],**vals,time_basis='unavailable' if cancelled else 'measured'))
        tasks.append(dict(method=name,dataset=label,n=sizes[d],runs=len(rows),status='Cancelled' if cancelled else 'Complete'))
        for r in rows:
            seed=r['seed']
            folder=directory(d,m,int(seed) if seed else None).relative_to(ROOT).as_posix()
            plan.append(dict(method=m,dataset=d,seed=seed,n=sizes[d],folder=folder,status='Complete'))
assert sum(r['n'] for r in plan)==76335
save('runs.csv',runs)
save('run-plan.csv',plan)
save('matrix.csv',matrix)
save('experiments.csv',tasks)
for old, new in zip(read(source/'matrix.csv'),matrix,strict=True):
    for k, v in old.items():
        key = {'FR':'FR-C','Macro_Recall':'R-C','Macro_Precision':'P-C'}.get(k,k)
        if k in ('group','method','dataset','time_basis'):
            check(v.replace("主实验","Main").replace("20 表","20 tables").replace("跨库适配","Cross-DB")==new[key], k)
        else:
            compare(v,new[key],(k,new['dataset'],new['method']))
common = 'The four datasets contain 5,113 questions. Retrieval methods run once. Generative methods use the mean of three paired seeds. Failures remain in the denominator.'
notes=[
    ['LA is database selection accuracy. FR-C is the percentage of questions for which the prediction contains every required table and column. Extra predictions are allowed.',
     'R-C and P-C are macro-averaged column recall and precision. Empty predictions score zero. All four metrics are percentages.', common,
     f'HybridLink selects one of five databases per question and shares the choice across seeds. We score the {partial_count} failed schema predictions as empty and evaluate LA independently.',
     'AutoLink searches across databases, so LA is undefined. We omitted Spider2-Snow for AutoLink because read-only Snowflake access was unavailable.',
     'Five Single-Prompt column requests exceeded the Spider2-Snow context window and scored zero. LiveSQLBench Large excludes cross_border_19 for all methods.'],
    ['All values are per-question means. #Cols counts distinct predicted physical columns. Calls includes retries. Input and output token counts cover all generation calls, including reasoning tokens.',
     'Time is measured in seconds per question. Retrieval-only methods make no generation calls. SXFMR expands all columns of the retrieved tables in the selected database.',
     'HybridLink includes retrieval and one database decision per question. Table and column costs are averaged across three seeds.',
     'For the five Single-Prompt context overflows, we count zero predicted columns and retain the actual calls, elapsed time and token usage.'],
]
spec=[
 ('Schema Linking Quality','main',methods,quality,'hybrid_link'),
 ('Efficiency per Question','main',methods,eff,'hybrid_link'),
]
small={*eff,'size','predicted'}
def display(x,k):
    if isinstance(x,str):return x
    return '0' if x==0 else f'{x:.6f}' if k=='Avg_time' else str(Decimal(format(x,'.15g')).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))

book=Workbook();book.remove(book.active)
md=['# HybridLink · Qwen4-35B-A3B','','[Experiments](experiments.md) · [Ablations](ablation-plan.md) · [Scores and changes](ablation-results.csv) · [Paired intervals](ablation-paired-intervals.csv)','']
html=['''<!doctype html><html lang="en"><meta charset="UTF-8"><title>HybridLink · Qwen4-35B-A3B</title><style>
@page{size:1580px 1920px;margin:37px}*{box-sizing:border-box}body{font-family:Arial,sans-serif;margin:0;color:#17304b;background:#edf2f6;-webkit-print-color-adjust:exact;print-color-adjust:exact}
section{background:white;padding:20px 24px;margin:auto;max-width:1550px;break-inside:avoid}
section:nth-child(4){break-before:page}
header{white-space:pre-wrap;font-size:15px;color:#097973;font-weight:bold;letter-spacing:1px}h1{margin:5px 0 10px;font-size:26px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;text-align:center;font-size:16px}
th{background:#173654;color:white;height:33px}tr:nth-child(2) th{background:#275577;font-size:14px}
td{height:35px;border-bottom:1px solid #dfebf1;padding:5px}th,td{border-right:1px solid #dfebf1}
td:first-child{text-align:left;padding-left:12px;font-weight:bold}tr:nth-child(2n) td{background:#f5f8fb}
.full td{background:#d5f3ef!important}.full td:first-child{color:#00605d}.best{color:#b31635;font-weight:700}
p{font-size:15px;line-height:1.32;margin:3px 0}aside{margin-top:10px;border-left:4px solid #00988f;padding:5px 18px;background:#f3f8fa}
section:nth-child(2) td{font-size:13px;white-space:nowrap;padding:4px}section:nth-child(2) th{font-size:13px}
section:nth-child(2) td:first-child{font-size:14px;padding-left:10px}
section:nth-child(3) td{height:35px;padding:3px 10px}
section:nth-child(4) td{height:33px;font-size:16px;padding:3px 10px}
section:nth-child(n+3) td:first-child{font-weight:400}
section:nth-child(n+3) td:nth-child(3),section:nth-child(n+3) td:nth-child(6){border-left:2px solid #d5e3eb}
section:nth-child(4) .full td{border-top:2px solid #5da29e}
section:nth-child(3) tr:nth-child(7) td,section:nth-child(3) tr:nth-child(10) td{border-top:2px solid #bdd1df}
@media print{body{background:white}section{padding:10px 15px 18px}}</style>''']
def put(r,c,x,bg='FFFFFF',fg='17304B',bold=False,sz=11,end=None,left=False):
    if end and end>c:ws.merge_cells(start_row=r,start_column=c,end_row=r,end_column=end)
    cell=ws.cell(r,c,x)
    cell.font=Font(name='Arial',size=sz,bold=bold,color=fg)
    cell.fill=PatternFill('solid',fgColor=bg)
    cell.alignment=Alignment(horizontal='left' if left else 'center',vertical='center',wrap_text=True)
    return cell

def begin(title,i,widths):
    global ws,last
    ws=book.create_sheet(title)
    last=len(widths)
    ws.freeze_panes='B5' if i==7 else 'B6'
    ws.sheet_view.showGridLines=False
    ws.sheet_view.zoomScale=80
    ws.sheet_properties.pageSetUpPr.fitToPage=True
    ws.sheet_properties.tabColor='118781' if i in (1,2,10) else '435C91'
    ws.page_setup.orientation='landscape';ws.page_setup.paperSize=ws.PAPERSIZE_A3
    ws.page_setup.fitToWidth=1;ws.page_setup.fitToHeight=1
    ws.page_margins=PageMargins(left=.25,right=.25,top=.45,bottom=.35,header=.1,footer=.1)
    for j,w in enumerate(widths,1):ws.column_dimensions[get_column_letter(j)].width=w
    tag={1:'Table 1',2:'Table 2',10:'Table 3',11:'Appendix A1'}[i]
    banner=f'{tag}    /    HybridLink · Top 5    /    Qwen4-35B-A3B · FP8    /    Low reasoning effort for routing and generation'
    ws.row_dimensions[1].height=38
    put(1,1,'  '+title+'       |       '+banner,'143451','FFFFFF',True,14,last,True)
    html.append(f'<section><header>{banner}</header><h1>{title}</h1><table>')
    md.extend(['## '+tag+' · '+title,''])

def finish(start,legend,lines):
    ws.row_dimensions[2].height=28
    put(2,1,'  '+legend,'DEF3F2','095F60',True,11,last,True)
    for j,line in enumerate(lines,start):
        put(j,1,'  '+line,'F0F6F8','264660',False,10,last,True)
        ws.row_dimensions[j].height=30
    html.append('</table><aside><p>'+legend+'</p>'+''.join('<p>'+escape(x)+'</p>' for x in lines)+'</aside></section>')
    md.extend(['',legend,'',*lines,''])

def extra(i,title,groups,rows,legend,lines):
    begin(title,i,[52,14,15,15,14,14,15,15,14])
    put(4,1,'Setting','173654','FFFFFF',True)
    put(5,1,'Full model and variants' if i==10 else 'First row in each block is the reference','275577','FFFFFF',True,10)
    html.append('<tr><th rowspan="2">Setting</th>')
    headers=[]
    for group,fields in groups:
        start=2+len(headers)
        put(4,start,group,'173654','FFFFFF',True,11,start+len(fields)-1)
        html.append(f'<th colspan="{len(fields)}">{group}</th>')
        headers.extend((group,f) for f in fields)
    html.append('</tr><tr>')
    for j,(_,f) in enumerate(headers,2):
        put(5,j,f,'275577','FFFFFF',True,10)
        html.append('<th>'+f+'</th>')
    html.append('</tr>')
    ws.row_dimensions[4].height=28
    ws.row_dimensions[5].height=28
    md.extend(['| Setting | '+' | '.join(g+' · '+f for g,f in headers)+' |','|'+'---|'*last])
    for r,(label,values,delta) in enumerate(rows,6):
        assert len(values)==len(headers)
        reference=not delta
        bg='D5F3EF' if reference else 'F1F6F9' if r%2==0 else 'FFFFFF'
        put(r,1,label,bg,left=True)
        ws.row_dimensions[r].height=29
        line=[label]
        html.append('<tr class="'+('full' if reference else '')+'"><td>'+label+'</td>')
        for j,x in enumerate(values,2):
            cell=put(r,j,x,bg,sz=10)
            places=2
            fmt='0.'+'0'*places
            cell.number_format='0.00;0.00;0.00' if delta and isinstance(x,float) and abs(x)<.005 else ('+' if delta else '')+fmt+';-'+fmt+';'+fmt
            text=x if isinstance(x,str) else '0.00' if abs(x)<0.005 else format(x,('+' if delta else '')+f'.{places}f')
            line.append(text)
            html.append('<td>'+text+'</td>')
        html.append('</tr>')
        md.append('| '+' | '.join(line)+' |')
    finish(7+len(rows),legend,lines)
    if i==10:
        save('ablation-summary.csv',[dict(variant=label,comparison='delta' if delta else 'original',
              **{f:x for (_,f),x in zip(headers,values)}) for label,values,delta in rows])

from evaluation.paper_sections import sections
for i in (1,2):
    title,stage,labels,fields,full=spec[i-1]
    keys=[(d,k) for d in ds for k in fields]
    begin(title,i,[32]+[{1:40,2:21,3:15,4:13,5:12}[len(fields)]]*len(keys))
    header='Method'
    html.append('<tr><th rowspan="2">'+header+'</th>')
    put(4,1,header,'173654','FFFFFF',True)
    put(5,1,'Full model shaded in teal','275577','FFFFFF',True,10)
    for j,d in enumerate(ds):
        t=f'{ds[d]} · {sizes[d]:,}'
        c=2+j*len(fields)
        put(4,c,t,'173654','FFFFFF',True,11,c+len(fields)-1)
        html.append(f'<th colspan="{len(fields)}">{t}</th>')
    html.append('</tr><tr>')
    for j,(d,k) in enumerate(keys,2):
        caption=fields[k]+(' ↓' if k in small else ' ↑')
        put(5,j,caption,'275577','FFFFFF',True,10)
        html.append('<th>'+caption+'</th>')
    html.append('</tr>')
    ws.row_dimensions[4].height=28;ws.row_dimensions[5].height=28
    md.extend(['| '+header+' | '+' | '.join(ds[d]+' · '+fields[k] for d,k in keys)+' |','|'+'---|'*last])
    best={}
    for d,k in keys:
        vals=[main[d,m][k] for m in labels]
        nums=[float(display(x,k)) for x in vals if not isinstance(x,str)]
        best[d,k]=(min if k in small else max)(nums) if nums else None
    for r,(m,name) in enumerate(labels.items(),6):
        bg='D5F3EF' if m==full else 'F1F6F9' if r%2==0 else 'FFFFFF'
        put(r,1,name,bg,bold=True,left=True)
        ws.row_dimensions[r].height=35
        line=[name]
        html.append('<tr class="'+('full' if m==full else '')+'"><td>'+name+'</td>')
        for j,(d,k) in enumerate(keys,2):
            x=main[d,m][k]
            text=display(x,k)
            win=isinstance(x,(float,int)) and float(text)==best[d,k]
            cell=put(r,j,x,bg,'B31635' if win else '17304B',win,10)
            cell.number_format='0.000000;-0.000000;0' if k=='Avg_time' else '0.00;-0.00;0'
            line.append('**'+text+'**' if win else text)
            html.append(('<td class="best">' if win else '<td>')+text+'</td>')
        html.append('</tr>')
        md.append('| '+' | '.join(line)+' |')
    legend = 'Bold values mark the best displayed result for each dataset and metric, including ties. Higher is better for ↑ and lower for ↓. A dash (—) marks an unavailable or inapplicable result.'
    finish(7+len(labels),legend,notes[i-1])

for section in sections(read,D,sizes,ds,save):
    extra(*section)
for title,filename in [('Ablation results','ablation-results.csv'),('Paired intervals','ablation-paired-intervals.csv'),('Ablation plan','ablation-plan.csv'),('Routing changes','ablation-routing.csv')]:
    rows=read(D/filename)
    ws=book.create_sheet(title)
    ws.freeze_panes='C2'
    for j,k in enumerate(rows[0],1):
        ws.column_dimensions[get_column_letter(j)].width=max(18,len(k)+3,38 if k=='setting' else 0)
        put(1,j,k,'173654','FFFFFF',True)
    for r,row in enumerate(rows,2):
        for j,v in enumerate(row.values(),1):
            try:x=float(v)
            except ValueError:x=v
            cell=put(r,j,x,'F1F6F9' if r%2==0 else 'FFFFFF')
            if isinstance(x,float) and x!=int(x):cell.number_format='0.0000'
    ws.auto_filter.ref=ws.dimensions
    ws.sheet_view.zoomScale=80
book.save(D/'HybridLink.xlsx')
(D/'HybridLink.md').write_text('\n'.join(md))
(D/'HybridLink.html').write_text(''.join(html)+'</html>')
overview=f'{len(methods)} methods, {sum(x["runs"]>0 for x in tasks)} completed method–dataset pairs, {len(runs)} main runs and 76,335 predictions.'
todo=['# HybridLink experiments','',overview,common,'','[Main tables](HybridLink.md) · [Runs](run-plan.csv) · [Ablations](ablation-plan.md) · [Timing](hybrid-timing.csv)','',
      '|Method|Dataset|Questions|Runs|Status|','|---|---|---:|---:|---|']
todo+=['| '+' | '.join(map(str,r.values()))+' |' for r in tasks]
(D/'experiments.md').write_text('\n'.join(todo)+'\n')
(D/'snapshot.txt').write_text((source/'snapshot.txt').read_text().splitlines()[0]+'\n'+overview+'\n')
plan=read(D/'ablation-plan.csv')
lines=['# HybridLink ablation runs','',
       '[Main text](main.pdf) · [Appendix](appendix.pdf) · [Audit](../evidence/ablation/audit.json)','',
       'Each setting covers 5,113 questions and 15,339 paired observations. Seeds are '+ ', '.join(seeds)+'.','',
       '|ID|Setting|Recomputed observations|Failures|Status|','|---|---|---:|---:|---|']
for r in plan:
    n=int(r['changed_runs'])
    affected='Reference' if r['id']=='Full' else 'Deterministic replay' if r['id'].startswith('C') else f'{n:,}'
    lines.append(f"| {r['id']} | {r['setting']} | {affected} | {r['failed']} | {r['status']} |")
lines+=['','D1–D3 rerun schema linking when the database changes. T1 reruns on a changed candidate pool or order. T2 and T3 rerun when the final table list or order changes.',
        'C1–C3 reuse the original candidate columns. Changes can overlap across variants. We exclude ablation costs from Table 2.','',
        '[Results](ablation-results.csv) · [Paired intervals](ablation-paired-intervals.csv) · [Database transitions](ablation-routing.csv)','']
(D/'ablation-plan.md').write_text('\n'.join(lines))
# Preserve measured timing and channel diagnostics exactly as recorded.
for auxiliary in ('hybrid-timing.csv', 'retrieval-ablation.csv'):
    (D/auxiliary).write_bytes((source/auxiliary).read_bytes())

from evaluation.pdf import export
export(D)
