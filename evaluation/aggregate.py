"""Question-weighted paired ablations with per-dataset database-cluster bootstrap."""
import numpy as np
from tool.protocol import ROOT, PROFILE, directory, SEEDS
from tool.json_utils import load_json as read
from config import dataset_root
from evaluation.__main__ import rows as readtab, write_csv as output, compare, check

OUT = ROOT / "metrics"
names={'Full':'HybridLink（完整方法）','D1':'选库召回去掉 BM25','D2':'选库召回去掉向量分支','D3':'去掉选库模型重排',
       'T1':'去掉表候选一跳扩展','T2':'按检索排名选取等量表','T3':'去掉桥接表补全',
       'C1':'去掉列剪枝','C2':'去掉末端键补全','C3':'同时去掉剪枝与末端补键'}
fields=['LA','FR-T','P-T','tables','FR-C','R-C','P-C','predicted']
scale=np.array([100,100,100,1,100,100,100,1])
def aggregate(records):
    rng=np.random.default_rng(10619609)
    intervals=[];stats=[];means=[];boots=[];counts=[];failure=[];changed=[]
    groups=list(PROFILE['datasets'])
    for d in groups:
        gold=read(dataset_root(d)/"paper/targets.json");n=len(gold)
        rows=[r for r in records if r['dataset']==d]
        assert len(rows)==n*3*len(names)
        a=np.array([[r[k] for k in fields] for r in rows]).reshape(n,3,len(names),len(fields))
        # Average the three seeds within questions, then weight every question equally.
        assert np.all(a[:,:,:,0]==a[:,0:1,:,0])
        assert np.all(a[:,:,4:,0]==a[:,:,0:1,0]) and np.all(a[:,:,7:,:4]==a[:,:,0:1,:4])
        q=a.mean(axis=1)*scale
        means.append(q.mean(axis=0));counts.append(n)
        failure.append(np.array([bool(r['failed']) for r in rows]).reshape(n,3,-1).sum(axis=(0,1)))
        changed.append(np.array([r['changed'] for r in rows]).reshape(n,3,-1).sum(axis=(0,1)))
        diffs=(q-q[:,0:1,:]).reshape(n,-1)
        _,code=np.unique([r['db_id'] for r in gold],return_inverse=True)
        sizes=np.bincount(code)
        sums=np.zeros((len(sizes),diffs.shape[1]));np.add.at(sums,code,diffs)
        weights=rng.multinomial(len(sizes),np.full(len(sizes),1/len(sizes)),size=10000)
        boots.append(((weights@sums)/(weights@sizes)[:,None]).reshape(10000,len(names),len(fields)))
    means.append(np.average(means,axis=0,weights=counts))
    boots.append(np.average(boots,axis=0,weights=counts))
    changed.append(np.sum(changed,axis=0));failure.append(np.sum(failure,axis=0));counts.append(sum(counts))
    for d,n,m,b,f,ch in zip(groups+['All'],counts,means,boots,failure,changed):
        lo,hi=np.quantile(b,[.025,.975],axis=0)
        for j,(k,name) in enumerate(names.items()):
            row=dict(dataset=d,variant=k,setting=name,n=n,seed_runs=n*3,rerouted_or_relinked=int(ch[j]),failed=int(f[j]))
            for l,metric in enumerate(fields):
                row[metric]=m[j,l]
                row['delta_'+metric]=m[j,l]-m[0,l]
                if j:intervals.append(dict(dataset=d,variant=k,metric=metric,delta=row['delta_'+metric],lower95=lo[j,l],upper95=hi[j,l]))
            stats.append(row)
    output(OUT/'summary.csv',stats);output(OUT/'intervals.csv',intervals)
    for row in stats[-10:]:
        print(row['variant'],row['failed'],*[round(row[('' if row['variant']=='Full' else 'delta_')+m],3) for m in fields])


def label(name):
    return {"FR":"FR-C", "coverage":"FR-T", "table_precision":"P-T",
            "Macro_Recall":"R-C", "Macro_Precision":"P-C"}.get(name, name)


def paired():
    # Rebuild the original question -> seed -> intervention order before resampling.
    records = []
    for ds, n in PROFILE["datasets"].items():
        blocks = {(seed, variant): list(readtab(directory(ds, "hybrid_link", seed, variant)/"samples.csv"))
                  for seed in SEEDS for variant in names}
        gold = read(dataset_root(ds) / "paper/targets.json")
        check(all(len(x) == n for x in blocks.values()), f"Missing samples for {ds}")
        for i, ref in enumerate(gold):
            for group in blocks.values():
                sample = group[i]
                check(sample["id"] == ref["id"], f"Unpaired question {ds}/{i}")
                records.append(dict(dataset=ds, failed=sample["failed"], changed=int(sample["changed"]),
                                    **{k: float(sample[k]) for k in fields}))
    aggregate(records)
    for filename in ("summary.csv", "intervals.csv"):
        for old, new in zip(readtab(ROOT/"evidence/ablation"/filename), readtab(OUT/filename), strict=True):
            for k, value in old.items():
                key = "delta_" + label(k[6:]) if k.startswith("delta_") else label(k)
                if k in ("dataset", "variant", "setting", "metric"):
                    check(new[key] == (label(value) if k == "metric" else value), key)
                else:
                    compare(new[key], value, (filename, new["dataset"], new["variant"], key))
    print("Verified 50 ablation rows and 360 paired confidence intervals.")


if __name__ == "__main__":
    paired()
