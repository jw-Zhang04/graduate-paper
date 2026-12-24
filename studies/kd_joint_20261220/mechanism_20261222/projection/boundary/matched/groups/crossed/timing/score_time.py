"""Paired timing experiment. All reads use fixed windows and saved decisions."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
X = HERE.parent
sys.path.insert(0,str(X.parent))
from readouts import evaluation, INDEX, ACTIONS, LABELS, DATA, M, SEEDS, describe
from independent_20261222.actions import split_edges

COMMON = ACTIONS[:5]
BASIC = ["F1","acc","fix","harm","frozen_fix","frozen_harm",*COMMON]
KEY = INDEX+["step"]
FIELDS = BASIC+["NLL","train_nll","train_acc"]


def score_ds(ds):
    frame = evaluation(ds,True)
    names = LABELS[ds].split()
    k = len(names)
    labels = ["stairs" if a in ("up","down") else a for a in names]
    idx = np.array([COMMON.index(a) for a in labels])
    log = pd.read_csv(HERE/f"{ds}_train.csv")
    assert log.err.max()<1e-7
    rows,changes,flows = [],[],[]
    with np.load(HERE/f"{ds}.npz") as archive:
        for h,t in frame.groupby("fold"):
            for seed in SEEDS:
                stem = f"fold{h}_{seed}_"
                anchor = archive[stem+"LS10_600"]
                first = {a:archive[stem+a+"_600"] for a in ("SS","MM","RR","LS10")}
                for step,group in log[(log.h==h)&(log.seed==seed)].groupby("step"):
                    z = {a:archive[stem+a+"_"+str(step)] for a in group.arm}
                    nll = {a:archive[stem+a+"_"+str(step)+"_nll"] for a in group.arm}
                    assert len(z)==(5 if step<=600 else 9)
                    for u,ix in t.groupby("person").indices.items():
                        y = t.y.values[ix]
                        ls, fixed = z["LS10"][ix]==y,anchor[ix]==y
                        key = [ds,h,u,seed,step]
                        for arm,v in z.items():
                            p = v[ix]
                            ok = y==p
                            cm = np.bincount(k*y+p,minlength=k*k).reshape(k,k)
                            f1 = 200*(cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
                            broad = np.bincount(5*idx[y]+idx[p],minlength=25).reshape(5,5)
                            rates = 200*broad.diagonal()/(broad.sum(0)+broad.sum(1))
                            ev = 100*np.mean([ok,~ls&ok,ls&~ok,~fixed&ok,fixed&~ok],axis=1)
                            rows.append([*key,arm,f1,*ev,*rates,nll[arm][ix].mean(dtype=float)])
                        if step>600:
                            for arm,ref in (("SS","MM"),("SS","RR"),("SS","LS10"),("RS","RR"),("MS","MM")):
                                # Two bits encode whether the arm and comparator are correct.
                                past = 2*(first[arm[0]*2][ix]==y)+(first[ref][ix]==y)
                                now = 2*(z[arm][ix]==y)+(z[ref][ix]==y)
                                for label,mask in [("all",np.ones(len(y),bool))]+[(a,idx[y]==j) for j,a in enumerate(COMMON)]:
                                    flow = np.bincount(4*past[mask]+now[mask],minlength=16)*100/mask.sum()
                                    flows.append([ds,step,arm,ref,label,*flow])
                        if step not in (600,1200):
                            continue
                        # Exact contribution of each true action to the native macro-F1 gap.
                        for a,other in ([("SS","RR"),("SS","MM")]+([("RS","RR"),("RS","SS"),("RS","Mix")] if step==1200 else [])):
                            p,r = z[a][ix],z[other][ix]
                            mat = split_edges(y,p,r,k)[2]
                            for j,act in enumerate(COMMON):
                                m = idx[y]==j
                                ca,cb = p[m]==y[m],r[m]==y[m]
                                fix,harm = 100*np.mean([ca&~cb,~ca&cb],axis=1)
                                difference = ca.astype(int)-cb.astype(int)
                                gain = 100*np.mean(difference*~ls[m])
                                loss = -100*np.mean(difference*ls[m])
                                assert abs(gain-loss-(fix-harm))<1e-9
                                changes.append([*key,a+"-"+other,act,mat[idx==j].sum(),fix,harm,gain,loss])
    f = pd.DataFrame(rows,columns=KEY+["arm",*BASIC,"NLL"])
    f = f.merge(log,on=["ds","h","seed","step","arm"],validate="many_to_one")
    assert len(f)==len(rows) and not f.duplicated(KEY+["arm"]).any()
    for a in ("fix","frozen_fix"):
        harm = a.replace("fix","harm")
        delta = f.acc-f[a]+f[harm]
        assert delta.groupby([f[k] for k in (INDEX if a=="frozen_fix" else KEY)]).std().max()<1e-9
    states = ["neither","ref","arm","both"]
    transitions = pd.DataFrame(flows,columns=["ds","step","arm","ref","action",*[a+"_to_"+b for a in states for b in states]])
    return f,pd.DataFrame(changes,columns=KEY+["pair","action","credit","fix","harm","ls_fix_diff","ls_harm_diff"]),transitions


def differences(v):
    pairs = ["SS-RR","SS-MM","RR-MM","SS-LS10","RR-LS10","MM-LS10","Mix-LS10"]
    if "RS" in v:
        pairs += ["RS-RR","RS-SS","RS-SR","RS-Mix","RS-LS10","MS-MM","MS-SS","MS-SM","MS-LS10","SM-MM","SR-RR","SM-LS10","SR-LS10"]
    out = {p:v[p.split("-")[0]]-v[p.split("-")[1]] for p in pairs}
    if "RS" in v:
        for ref in "RM":
            a,b,c,d = v[ref*2],v["S"+ref],v[ref+"S"],v["SS"]
            out["early_"+ref] = (b-a+d-c)/2
            out["late_"+ref] = (c-a+d-b)/2
            out["interaction_"+ref] = d-c-b+a
            np.testing.assert_allclose(out["early_"+ref]+out["late_"+ref],d-a,atol=1e-10)
    return out


def by_arm(t,fields=FIELDS):
    return {a:u.set_index(INDEX)[fields].sort_index() for a,u in t.groupby("arm")}


def budget(t):
    plan = pd.read_csv(M/"steps.csv")
    plan["fixed"] = [([400,600,350,300][h] if ds=="MOT" else 600) for ds,h in zip(plan.ds,plan.h)]
    merged = t.merge(plan,on=["ds","h"])
    parts = {}
    for mode,col in (("bridge","fixed"),("new","steps")):
        prev = pd.read_csv(X/f"{mode}_people.csv.gz")
        fields = ["F1","acc","fix","harm",*COMMON]
        orig = by_arm(prev,fields)
        same = by_arm(merged[merged.step==merged[col]],fields)
        np.testing.assert_allclose(orig["LS10"],same["LS10"],atol=1e-7,rtol=0)
        parts[mode] = orig["Signal"]-orig["Residual"]
        parts[mode+"_fixed"] = same["SS"]-same["RR"]
    parts["time"] = parts["new_fixed"]-parts["bridge_fixed"]
    parts["total"] = parts["new"]-parts["bridge"]
    parts["target"] = parts["total"]-parts["time"]
    tables = []
    for tag,u in parts.items():
        x = u.groupby("ds").mean()
        x.loc["All"] = x.mean()
        tables.append(x.reset_index().assign(component=tag,h=-1))
        tables.append(u.groupby(["ds","h"]).mean().reset_index().assign(component=tag))
    pd.concat(tables).to_csv(HERE/"budget.csv",index=False,float_format="%.10g")
    return {name:describe(parts[name].reset_index(),fields).assign(pair="budget_"+name,step=0)
            for name in ("time","total","target")}

def main():
    t,c,flows = [pd.concat(v,ignore_index=True) for v in zip(*(score_ds(ds) for ds in DATA))]
    assert t.query("step==1200").shape[0]==112*6*9
    t.to_csv(HERE/"people.csv.gz",index=False,float_format="%.11g",compression={"method":"gzip","mtime":0})
    tables = list(budget(t).values())
    rows = []
    def aggregate(v,step,label,kind):
        ds = v.groupby("ds").mean()
        ds.loc["All"] = ds.mean()
        rows.append(ds.reset_index().assign(step=step,name=label,kind=kind))
    values = {}
    for step,sub in t.groupby("step"):
        if step in (350,400):
            continue
        v = by_arm(sub)
        for name,u in v.items():
            aggregate(u,step,name,"score")
        values[step] = differences(v)
        for name,u in values[step].items():
            aggregate(u,step,name,"contrast")
            tables.append(describe(u.reset_index(),FIELDS).assign(step=step,pair=name))
    for pair in ("SS-RR","SS-MM","SS-LS10","RR-LS10"):
        delta = values[1200][pair]-values[600][pair]
        aggregate(delta,0,pair+"_change","contrast")
        tables.append(describe(delta.reset_index(),FIELDS).assign(step=0,pair=pair+"_change"))
    # Sensitivity to the endpoint. Four paired readings, never treated as new people.
    for pair in values[1200]:
        avg = sum(values[n][pair] for n in (750,900,1050,1200))/4
        aggregate(avg,0,pair+"_avg","contrast")
        tables.append(describe(avg.reset_index(),FIELDS).assign(step=0,pair=pair+"_avg"))
    for (n,key),u in c.groupby(["step","pair"]):
        np.testing.assert_allclose(u.groupby(INDEX).credit.sum().sort_index(),values[n][key].F1,atol=1e-10,rtol=0)
    group = ["step","pair","action"]
    columns = ["credit","fix","harm","ls_fix_diff","ls_harm_diff"]
    by = c.groupby(group+["ds"])[columns].mean().reset_index()
    agg = by.groupby(group)[columns].mean().reset_index().assign(ds="All")
    keys = ["step","arm","ref","action"]
    local = flows.groupby(["ds",*keys]).mean().reset_index()
    pooled = local.groupby(keys).mean(numeric_only=True).reset_index().assign(ds="All")
    for (end,arm,ref),u in local[local.action=="all"].groupby(keys[:3]):
        mat = u.iloc[:,5:].to_numpy().reshape(-1,4,4)
        np.testing.assert_allclose(mat.sum((1,2)),100)
        for step,axis in [(600,2),(end,1)]:
            gap = 0 if step==600 and arm!="SS" else values[step][arm+"-"+ref].groupby("ds").acc.mean().loc[u.ds]
            np.testing.assert_allclose(mat.sum(axis)@[0,-1,1,0],gap,atol=1e-10)
    for label,items in (("trajectory",rows),("intervals",tables),("actions",[by,agg]),("flows",[local,pooled])):
        pd.concat(items,ignore_index=True).to_csv(HERE/(label+".csv"),index=False,float_format="%.10g")
    print(len(t),"scores",len(c),"action rows")


if __name__=="__main__":
    main()
