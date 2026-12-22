"""Trace the same two person-allocation contrasts into actual, native action decisions."""
import sys
from allocation import HERE, ROOT, OUT, PANELS, SEEDS, FOLDS, pd, np, tables, VIEWS
sys.path.insert(0,str(ROOT/"independent_20261222"))
from actions import LABELS, split_edges


def top(z,y):
    r = z.copy()
    r[np.arange(len(r)),y] = -np.inf
    return z.argmax(1), r.argmax(1)


def panel_data(root,panel):
    table = tables(panel)[1]
    labels = LABELS[PANELS[panel]].split()
    k = len(labels)
    group = np.array(["stairs" if s in ("up","down") else s for s in labels])
    codes = np.unique(group)
    place = np.searchsorted(codes,group)
    ix = len(codes)*place[:,None] + place[None,:]
    rows,changes = [],[]
    for h in FOLDS:
        hs = table[table.fold==h].reset_index(drop=True)
        y = hs.y.to_numpy()
        for seed in SEEDS:
            key = f"fold{h}_{seed}.npz"
            with np.load(root/panel/key) as f:
                r = [a for a in f if a.startswith("R")]
                z = {a:top(f[a],y) for a in ["V",*r]}
                if root==OUT:
                    with np.load(VIEWS/panel/key) as old:
                        z.update(E=top(old["syncE"],y),P=top(old["syncPG"],y))
                else:
                    z.update(E=top(f["E"],y),P=top(f["P"],y))
            for u,p in hs.groupby("person").indices.items():
                truth = y[p]
                count = np.bincount(place[truth],minlength=5)
                for label,a,b in [("E-P","E",["P"]),("V-R","V",r)]:
                    summed = np.zeros((4,k,k))
                    events = np.zeros((2,2))
                    pa,ra = z[a][0][p],z[a][1][p]
                    for name in b:
                        pb,rb = z[name][0][p],z[name][1][p]
                        summed += np.array(split_edges(truth,pa,pb,k))
                        for j,mask in enumerate([(pa==truth)&(pb!=truth),(pb==truth)&(pa!=truth)]):
                            events[j] += [mask.sum(),(mask&(ra==rb)).sum()]
                    changes.append([panel,label,h,seed,u,*(events/len(b)).ravel()])
                    summed /= len(b)
                    for v in summed:
                        np.fill_diagonal(v,0)
                    edges = np.array([np.bincount(ix.ravel(),v.ravel(),minlength=25) for v in summed])
                    for j,(after,before,value,alt) in enumerate(edges.T):
                        i,reported = divmod(j,5)
                        if i!=reported or (codes[i]=="stairs" and k==6):
                            rows.append((panel,label,h,seed,u,codes[i],codes[reported],after,before,
                                         100*(after-before)/count[i],value,alt))
    data = pd.DataFrame(rows,columns="panel pair h seed person truth report after before rate points alt".split())
    events = pd.DataFrame(changes,columns="panel pair h seed person fix same_fix harm same_harm".split())
    ref = pd.read_csv(root/panel/"contrasts.csv").set_index(["pair","metric"])["mean"]
    changes = pd.read_csv(root/panel/"changes.csv").groupby("pair")[["fixed","harmed"]].sum()
    for pair,g in data.groupby("pair"):
        s = g[g.truth=="stairs"]
        n = len(SEEDS)*table.person.nunique()
        np.testing.assert_allclose(g.points.sum()/n,ref[pair,"F1"],atol=1e-10)
        np.testing.assert_allclose(-s[s.report!="stairs"].rate.sum()/n,ref[pair,"stairs"],atol=1e-10)
        np.testing.assert_allclose(events[events.pair==pair][["fix","harm"]].sum(),changes.loc[pair],atol=1e-8)
    return data,events


def summarize(root,panels):
    source,events = zip(*(panel_data(root,panel) for panel in panels))
    source = pd.concat(source)
    events = pd.concat(events)
    keys = ["panel","pair","truth"]
    q = source.groupby(keys+["report","person"])[["rate","points","alt"]].mean()
    z = q.groupby(keys+["report"])
    edges = z.mean().assign(median_rate=z.rate.median(),rate_up=z.rate.apply(lambda s:(s>1e-9).sum()),
                            rate_down=z.rate.apply(lambda s:(s<-1e-9).sum()))
    by = q.groupby(keys+["person"])[["points","alt"]].sum().groupby(keys)
    stats = by.mean().assign(people_down=by.points.apply(lambda s:(s<-1e-9).sum()),
                             median=by.points.median())
    if root==OUT:
        old = pd.read_csv(ROOT/"independent_20261222/results/by_action.csv").query("pair=='E-PG' and panel!='AICOS'")
        old = old.set_index(["panel","truth"]).sort_index()
        np.testing.assert_allclose(stats.xs("E-P",level="pair").sort_index().points,old.points,atol=1e-10)
    events.groupby(["panel","pair"])[["fix","same_fix","harm","same_harm"]].sum().to_csv(root/"rivals.csv")
    stats.to_csv(root/"actions.csv")
    edges.to_csv(root/"edges.csv")
    print(stats.xs("V-R",level="pair").points.unstack().round(4),flush=True)


if __name__=="__main__":
    if "regroup" in sys.argv:
        summarize(HERE/"regroup/results",["KU","MOT","WISDM"])
    else:
        summarize(OUT,PANELS)
