"""Per-person native metrics and a second scoring pass on coarsened hard decisions."""
import sys
import numpy as np
import pandas as pd
from outcomes import HERE, P, SEEDS, TREE, DEEP, panel_predictions
from correction.analyze import weight_draw
sys.path.insert(0, str(P.parents[1]))
from independent_20261222.actions import LABELS, credit, split_edges

BASES = ["P2","LS10","MV","M"]
FIVE = "walk run stairs sit stand".split()


def details(panel):
    ds, df, pred = panel_predictions(panel)
    native = LABELS[ds].split()
    assert df.y.nunique() == len(native)
    rows, edges = [], []
    for mode, names in (("native",native),("five",FIVE)):
        k = len(names)
        encode = np.array([names.index("stairs" if mode=="five" and a in ("up","down") else a)
                           for a in native])
        yall = encode[df.y.to_numpy()]
        hard = {a:encode[v] for a,v in pred.items()}
        for person, ix in df.groupby("person").indices.items():
            y, h = yall[ix], df.fold.iloc[ix[0]]
            sizes = np.bincount(y)
            assert len(sizes)==k and min(sizes)>0
            for s,seed in enumerate(SEEDS):
                a = hard["Cap"][s,ix]
                for base in BASES:
                    b = hard[base][s,ix]
                    ca, cb, pts, alt = split_edges(y,a,b,k)
                    hit, old = ca.diagonal(), cb.diagonal()
                    f1 = 200*hit/(sizes+ca.sum(0))
                    before = 200*old/(sizes+cb.sum(0))
                    credit_i = credit(y,a,b,k)
                    kinds = ((b!=y)&(a==y), (b==y)&(a!=y), (b!=y)&(a!=y)&(a!=b))
                    freq = [100*np.bincount(y,weights=q,minlength=k)/sizes for q in kinds]
                    score = [np.bincount(y,weights=credit_i*q,minlength=k) for q in kinds]
                    assert abs(sum(score)-pts.sum(1)).max() < 1e-9
                    assert abs(freq[0]-freq[1]-100*(hit-old)/sizes).max() < 1e-9
                    for i,name in enumerate(names):
                        rows.append((panel,mode,base,name,person,h,seed,sizes[i],f1[i],before[i],
                                     f1[i]-before[i],100*hit[i]/sizes[i],100*old[i]/sizes[i],
                                     *(v[i] for v in freq),pts[i].sum(),alt[i].sum(),*(v[i] for v in score)))
                        for j,wrong in enumerate(names):
                            if i!=j:
                                edges.append((panel,mode,base,name,wrong,100*ca[i,j]/sizes[i],
                                              100*cb[i,j]/sizes[i],pts[i,j]))
    cols = "panel mode base action person h seed windows F1 base_F1 delta recall base_recall fixed harmed other points alt fix_pts harm_pts other_pts"
    ed = pd.DataFrame(edges,columns="panel mode base action wrong after before points".split())
    ed = ed.groupby(["panel","mode","base","action","wrong"],as_index=False).mean()
    ed["change"] = ed.after - ed.before
    return pd.DataFrame(rows,columns=cols.split()),ed


def summarize(data):
    rng = np.random.default_rng(20261223)
    keys = ["panel","mode","base","action"]
    result = data.groupby(keys)[data.columns[8:].tolist()].mean()
    counts = []
    for panel,g in data.groupby("panel"):
        u = weight_draw(rng,g.person.nunique())
        s = weight_draw(rng,len(SEEDS))
        for key,rows in g.groupby(keys):
            d = rows.pivot(index="person",columns="seed",values="delta")[SEEDS].to_numpy()
            lo,hi = np.quantile(((u@d)*s).sum(1),[.025,.975])
            counts.append((*key,int(rows.windows.sum()/len(SEEDS)),len(d),lo,hi,
                           (d.mean(1)>1e-9).sum(),(d.mean(1)<-1e-9).sum(),
                           (d.mean(0)>1e-9).sum(),(rows.groupby("h").delta.mean()>1e-9).sum()))
    stats = pd.DataFrame(counts,columns=keys+"windows people lo hi up down seeds_up folds_up".split())
    return result.join(stats.set_index(keys)).reset_index()


def main():
    panels = [details(p) for p in TREE+DEEP]
    people,edges = [pd.concat(t,ignore_index=True) for t in zip(*panels)]
    main = people[people["mode"]=="native"]
    idx = ["panel","h","person","seed"]
    old = pd.read_csv(HERE/"people.csv.gz").pivot(index=idx,columns="arm",values="F1")
    for b in BASES:
        g = main[main.base==b].groupby(idx)
        np.testing.assert_allclose(g.F1.mean().loc[old.index],old.Cap,rtol=0,atol=1e-8)
        np.testing.assert_allclose(g.points.sum().loc[old.index],old.Cap-old[b],rtol=0,atol=1e-8)
    final = summarize(people)
    final.to_csv(HERE/"actions.csv",index=False,float_format="%.10g")
    edges.to_csv(HERE/"directions.csv",index=False,float_format="%.10g")
    print(final.query("base=='LS10' and mode=='five'").pivot(index="panel",columns="action",values="delta").round(3))


if __name__=="__main__":
    main()
