"""Rebuild selection, hindsight gaps, intervention support and paired test contrasts."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
U = HERE.parent/"mixture_20261225/transfer"
sys.path.insert(0,str(U/"components"))
from summarize_views import EXTERNAL, ACT, CM, contrast

ARMS = ["CE","LS10","P3","P6"]
SITE = {"HARTH_back":"HARTH","HARTH_thigh":"HARTH"}
KEYS = ["ds","person","outer","seed"]
SOURCE = ["MOT","WISDM"]


def selection():
    val = pd.read_csv(U/"curves.csv.gz").query("policy=='WM' and split=='val'").copy()
    val["outer"] = 6-val.a-val.b-val.h
    assert len(val)==15552 and val[["a","b","h","outer"]].nunique(axis=1).eq(4).all()
    fields = ["F1","balanced","NLL"]
    idx = ["outer","arm"]
    perf = val.groupby(idx+["step","ds"])[fields].mean().groupby(level=[0,1,2]).mean()
    wide = perf.balanced.unstack()
    step = wide.ge(wide.max(axis=1)-.10,axis=0).idxmax(axis=1)
    saved = pd.read_csv(U/"steps.csv").query("policy=='WM'").set_index(idx).selected
    np.testing.assert_array_equal(step,saved.loc[step.index])
    source = perf.reset_index().merge(step.rename("step").reset_index(),on=idx+["step"],validate="1:1").set_index(idx)
    selected = source.balanced.unstack().idxmax(axis=1)
    y = pd.read_csv(U/"people.csv.gz",dtype={"mode":str}).query("policy=='WM' and mode=='selected'").copy()
    assert len(y)==15840
    y.ds = y.ds.replace(SITE)
    test = y.groupby(idx+["ds"])[fields].mean()
    comparisons = {"inner":source}
    for name,ds in [("in_source",SOURCE),("external",EXTERNAL),("without_KU",set(EXTERNAL)-{"KU"}),("KU",["KU"])]:
        comparisons[name] = test[test.index.get_level_values("ds").isin(ds)].groupby(level=idx).mean()
    rows = []
    for name,x in comparisons.items():
        a = x.F1.unstack()
        r = pd.DataFrame(index=a.index)
        for field in fields:
            t = x[field].unstack()
            r["CE_"+field+"_rank"] = t.rank(ascending=field=="NLL",axis=1).CE
        r["pick"] = selected
        r["picked_F1"] = [a.loc[i,v] for i,v in selected.items()]
        r["CE"] = a.CE
        r["LS10"] = a.LS10
        r["best_teacher"] = a[["C","Half","P3","P6"]].max(axis=1)
        r["CE_minus_pick"] = r.CE-r.picked_F1
        rows.append(r.assign(scope=name))
    pd.concat(rows).reset_index().to_csv(HERE/"selection.csv",index=False)


def views():
    x = pd.read_csv(U/"components/counts.csv.gz",dtype={"person":str})
    x = x.query("mode=='fixed' and signal=='observed'").copy()
    mat = x[CM].values.reshape(-1,5,5)
    x["F1"] = (200*mat.diagonal(axis1=1,axis2=2)/(mat.sum(1)+mat.sum(2))).mean(1)
    x.ds = x.ds.replace(SITE)
    z = x.groupby(KEYS+["view","arm"]).F1.mean()
    table = z.groupby(["ds","view","arm"]).mean().unstack(["view","arm"]).loc[EXTERNAL]
    rows = []
    for omitted in ["none",*EXTERNAL]:
        m = table.drop(omitted) if omitted!="none" else table
        for family,which,subset in [("input",a,m.xs(a,axis=1,level="arm")) for a in ARMS]+[
            ("supervision",v,m[v][ARMS]) for v in ("original","center","device")]:
            best = subset.max(axis=1).mean()
            single = subset.mean().max()
            held = np.mean([subset.loc[ds,subset.drop(ds).mean().idxmax()] for ds in subset.index])
            rows.append(dict(omit=omitted,choose=family,fixed=which,one=single,by_domain=best,
                             gap=best-single,other_domains=held,choice="/".join(subset.idxmax(axis=1))))
    pd.DataFrame(rows).to_csv(HERE/"hindsight.csv",index=False)
    p = z.xs("P6",level="arm").unstack()
    p = p[p.index.get_level_values("ds").isin(EXTERNAL)]
    changes = p.device-p.original
    by = changes.groupby("ds").mean()
    v = by.drop("KU").mean()
    print("KU break-even", -v/(by.KU-v),contrast(changes))
    return z.xs("original",level="view")


def coverage():
    x = pd.read_csv(HERE/"graph.csv")
    assert not x.duplicated(["ds","person","outer","seed"]).any()
    log = pd.read_csv(U/"replication/exchange.csv")
    e = log[log.arm=="E"].set_index(["outer","seed"])
    pairs = log[log.arm!="E"].copy()
    pairs["dB"] = e.B.reindex(pd.MultiIndex.from_frame(pairs[["outer","seed"]])).values-pairs.B
    donors = np.vstack([np.fromstring(row,sep=" ",dtype=int) for row in pairs.donor])
    pairs["moved_MOT"] = (donors[:,:18]!=np.arange(18)).sum(1)
    print("MOT moves and B",pairs.groupby(pairs.moved_MOT>0).dB.agg(["size","min","mean"]))
    x["reachable_power"] = x.power*x.eligible
    x["moved_power"] = x.power*x.moves/3
    x["weighted_displacement"] = x.displacement*x.ds.map({"MOT":640,"WISDM":320})
    out = []
    for ds,d in x.groupby("ds"):
        per = d.groupby("person")[["moves","eligible"]].sum()
        count = d.groupby(["outer","seed"])[["moves","eligible","max_assignment"]].sum()
        assert (count.moves<=3*count.max_assignment).all() and len(count)==24
        out.append(dict(ds=ds,moved=d.moves.sum(),opportunities=3*len(d),
                        observed_rate=d.moves.mean()/3,eligible_rate=d.eligible.mean(),
                        max_rate=d.max_assignment.mean(),never_moved=(per.moves==0).sum(),
                        impossible_people=(per.eligible==0).sum(),impossible_cells=(count.eligible==0).sum(),
                        reachable_power=d.reachable_power.sum()/d.power.sum(),
                        moved_power=d.moved_power.sum()/d.power.sum(),
                        intervention_share=d.weighted_displacement.sum()/x.weighted_displacement.sum()))
    table = pd.DataFrame(out)
    table.to_csv(HERE/"coverage.csv",index=False)
    print(table.round(5).to_string(index=False))
    q = pd.read_csv(HERE/"energy.csv")
    assert len(q)==144 and q.rms_err.max()<1e-7 and q.mean_err.max()<1e-7
    assert q["count"].nunique()==1
    avg = q.groupby("arm")[["H","V","H2","V2"]].mean()
    avg["before"] = avg.H+avg.V
    avg["after"] = avg.H2+avg.V2
    avg["retained"] = avg.after/avg.before
    print(avg.round(7).to_string())
    print(q.groupby("arm")[["zero_H","zero_V","groups"]].sum())


def outcomes(reference):
    x = pd.read_csv(HERE/"people.csv.gz",dtype={"person":str})
    x["site"] = x.ds
    x.ds = x.ds.replace(SITE)
    assert len(x)==21120
    z = x.groupby(KEYS+["arm"]).mean(numeric_only=True)
    base = z.F1.reindex(reference.index)
    assert not base.isna().any().any() and len(base)==len(reference)
    np.testing.assert_allclose(base,reference,atol=1e-9,rtol=0)
    print("Replayed F1",len(base),"max error",abs(base-reference).max())
    t = z.F1.unstack()
    result = []
    for subset,ids in [("source",SOURCE),("external",EXTERNAL)]:
        keep = t.index.get_level_values("ds").isin(ids)
        s = t[keep]
        assert len(s)==(72*6 if subset=="source" else 75*24)
        all_diff = {}
        for pref in ["","matched_"]:
            name = pref+"P6"
            for ref in ["P3","swap","LS10","CE"]:
                other = pref+ref if ref in ["swap","P3"] else ref
                diff = s[name]-s[other]
                all_diff[name,ref] = diff
                q = z.xs(other,level="arm").loc[s.index]
                flips = q[[name+"_fix",name+"_harm"]].groupby(level="ds").mean().mean()
                result.append(dict(subset=subset,contrast=name+"-"+other,fix=flips.iloc[0],harm=flips.iloc[1],
                                   **contrast(diff)))
        for ref in ["P3","swap"]:
            result.append(dict(subset=subset,contrast="change_vs_"+ref,
                               **contrast(all_diff["matched_P6",ref]-all_diff["P6",ref])))
    detail = z.groupby(["ds","arm"])[["F1","acc","NLL"]+ACT].mean()
    detail.to_csv(HERE/"domains.csv")
    out = pd.DataFrame(result)
    out.to_csv(HERE/"effects.csv",index=False)
    print(out.round(4).to_string(index=False))
    # Post-hoc sensitivity. Keep both sites paired before counting HARTH participants.
    ext = x[x.ds.isin(EXTERNAL)]
    contrasts = []
    comparisons = [("matched_P6",b) for b in ("matched_P3","matched_swap","LS10","CE")]
    comparisons += [("matched_P3","LS10")] + [("matched_"+b,b) for b in ("P3","P6","swap")]
    for metric in ["F1","balanced","acc",*ACT]:
        blocks = {ds:g for ds,g in ext.groupby("ds")}
        blocks.update({name:g for name,g in blocks["HARTH"].groupby("site")})
        blocks.update({"without_"+ds:ext[ext.ds!=ds] for ds in EXTERNAL})
        for name,group in blocks.items():
            v = group.groupby(KEYS+["arm"])[metric].mean().unstack()
            for candidate,arm in comparisons:
                diff = v[candidate]-v[arm]
                by = diff.groupby(level="ds").mean()
                per = diff.groupby(level=["ds","person"]).mean()
                seed = diff.groupby(level=["ds","seed"]).mean().groupby(level="seed").mean()
                contrasts.append(dict(metric=metric,environment=name,candidate=candidate,reference=arm,
                                 delta=by.mean(),wins=(per>0).sum(),people=len(per),seeds=(seed>0).sum()))
    pd.DataFrame(contrasts).to_csv(HERE/"sensitivity.csv",index=False)


if __name__=="__main__":
    selection()
    reference = views()
    coverage()
    outcomes(reference)
