"""Trace fitted paths to the same training response, unseen people and actual mistakes."""
import json
import sys
from pin import DIR
from allocation import PANELS, FOLDS, SEEDS, OUT, np, pd, tables, appearances, total
from measure import get_cell
from response import prob, loss
from score_assignment import INDEX, describe
from outcomes import LABELS
sys.path.insert(0,str(DIR.parent/"transfer"))
from observe import each, combine, offset, FIELDS

RESULT = DIR/"results"
TRAIN = ["B","W","cost_P","under_V"]
TEST = ["F1","accuracy","NLL","stairs","walk","fix","harm","net"]
OFFLINE = ["B_score","D_top"]
CREDIT = FIELDS.index("F1")


def paths(a,b,c):
    return {"head":a,"encoder":b,"full":c,"encoder-head":b-a,"full-head":c-a,
            "full-encoder":c-b,"interaction":c-a-b}


def training(t,g,w,q,z,arms,rs):
    w = w/w.sum()
    y = t.y.to_numpy()
    base = z["P"].astype(float)
    p,v = prob(q["P"]),prob(q["V"])
    cp = loss(base,p,y,w)
    cv = loss(base,v,y,w)
    result = {}
    for a in arms:
        u = z[a].astype(float)
        delta = prob(q[a])-p
        b = total(delta,g,w)/np.bincount(g,w)[:,None]
        B = w@((b[g]*(u-base)).sum(1))
        W = w@(((delta-b[g])*(u-base)).sum(1))
        C = loss(u,p,y,w)-cp
        V = loss(u,v,y,w)-cv
        if a=="V":
            np.testing.assert_allclose(V,C-B-W,atol=1e-10)
        result[a] = np.array([B,W,C,V])
    result["R"] = np.mean([result[a] for a in rs],axis=0)
    result["P"] = np.zeros(4)
    return result


def assess(panel,root=OUT,results=RESULT,refdir=DIR.parent/"transfer"):
    d,test = tables(panel)
    labels = LABELS[PANELS[panel]].split()
    stairs = [i for i,x in enumerate(labels) if x in ("stairs","down","up")]
    k = len(labels)
    targets,people,refs,checks = [],[],[],[]
    with np.load(refdir/(panel+".npz")) as teacher:
        for h in FOLDS:
            train = d[d.fold!=h].reset_index(drop=True)
            held = test[test.fold==h].reset_index(drop=True)
            assert set(train.person).isdisjoint(held.person)
            mot = panel=="MOT"
            ref = d[(d.fold==h)&(d.view!="other")] if mot else test[(test.fold==h)&teacher["valid"]]
            dev = offset(ref,teacher,"original",h,mot,k,1 if mot else None)
            order = sorted(set(held.person)-({1} if mot else set()))
            for seed in SEEDS:
                ids,q,seen,z,scales,meta = get_cell(panel,h,seed,root)
                file = results/panel/f"fold{h}_{seed}"
                rec = json.loads(file.with_suffix(".json").read_text())
                assert file.with_suffix(".pt").is_file() and rec["checked_P"]
                assert (rec["panel"],rec["h"],rec["seed"],rec["step"])==(panel,h,seed,meta["step"])
                assert rec["eager"] or h!=0 or seed!=SEEDS[0]
                rs = [a for a in q if a.startswith("R")]
                arms = ["E","V",*rs]
                assert rec["arms"]==arms and rec["new"]==len(arms)*2
                checks.append([panel,h,seed,rec["step"],rec["new"],rec["eager"]])
                t,g,w = appearances(train,ids)
                br = {p:dict(zip(order,combine(dev,scales,p=="V-R"),strict=True)) for p in ("E-P","V-R")}
                with np.load(file.with_suffix(".npz")) as data:
                    for mode in ("head","encoder","full"):
                        if mode=="full":
                            fit,pred = seen,z
                        else:
                            fit = {"P":seen["P"],**{a:data["train_"+mode+"_"+a] for a in arms}}
                            pred = {"P":z["P"],**{a:data[mode+"_"+a] for a in arms}}
                        scores = training(t,g,w,q,fit,arms,rs)
                        for pair in ("V-R","E-P","V-P","R-P"):
                            a,b = pair.split("-")
                            targets.append([panel,h,seed,pair,mode,*(scores[a]-scores[b])])
                        for u,grp in held.groupby("person"):
                            y = grp.y.to_numpy()
                            signal = {a:pred[a][grp.index] for a in ["P",*arms]}
                            decisions,errors,values = {},{},{}
                            for a,l in signal.items():
                                v = l.astype(float)
                                pa = v.argmax(1)
                                correct = pa==y
                                counts = np.bincount(y)+np.bincount(pa,minlength=k)
                                hits = np.bincount(y[correct],minlength=k)
                                decisions[a] = correct
                                nll = (np.logaddexp.reduce(v,axis=1)-v[np.arange(len(v)),y]).mean()
                                values[a] = np.array([200*(hits/counts).mean(),100*correct.mean(),nll])
                            values["R"] = np.mean([values[a] for a in rs],axis=0)
                            for pair in ("V-R","E-P","V-P","R-P"):
                                a,b = pair.split("-")
                                after,before = (rs,["P"]*len(rs)) if a=="R" else ([a]*len(rs),rs) if b=="R" else ([a],[b])
                                rates = np.mean([[(decisions[x]&~decisions[m]).sum(),(~decisions[x]&decisions[m]).sum()]
                                                 for x,m in zip(after,before)],axis=0)
                                diff = values[a]-values[b]
                                net = rates[0]-rates[1]
                                assert abs(diff[1]-100*net/len(y))<1e-9
                                key = [panel,h,seed,u,pair,mode]
                                if pair in br:
                                    bstar = br[pair].get(u,np.zeros((k,k)))
                                    parts = each(y,signal,a,before,bstar,np.zeros_like(bstar),True)
                                    assert abs(parts[:,CREDIT].sum()-diff[0])<1e-9
                                    errors[pair] = (parts[stairs,CREDIT].sum(),parts[labels.index("walk"),CREDIT])
                                    if u in br[pair]:
                                        refs.append([*key,*(parts[:,FIELDS.index(x)].sum() for x in OFFLINE)])
                                people.append([*key,*diff,*errors.get(pair,(np.nan,np.nan)),*rates,net])
    cols = "panel h seed person pair mode".split()
    tr = pd.DataFrame(targets,columns=[s for s in cols if s!="person"]+TRAIN)
    te = pd.DataFrame(people,columns=cols+TEST)
    off = pd.DataFrame(refs,columns=cols+OFFLINE)
    ck = pd.DataFrame(checks,columns="panel h seed step new eager".split())
    assert len(ck)==24 and ck.eager.sum()==1
    for table in (tr,te,off):
        assert not table.duplicated([s for s in cols if s in table]).any()
    # Compare every common full-network endpoint to its independent, previously stored table.
    built = tr.query("mode=='full' and pair=='V-R'").sort_values(["h","seed"])
    old = pd.read_csv(root/panel/"joint.csv").sort_values(["h","seed"])
    np.testing.assert_allclose(built[TRAIN],old[["net_B","net_W","net_C","under_V"]],atol=1e-10)
    perf = te[te["mode"]=="full"].groupby(["person","pair"])[["F1","accuracy","NLL"]].mean()
    old = pd.read_csv(root/panel/"people.csv").set_index(["person","pair"])
    np.testing.assert_allclose(perf,old.loc[perf.index,perf.columns],atol=1e-10)
    align = off[off["mode"]=="full"].set_index(["pair",*INDEX])
    old = pd.read_csv(refdir/"alignment.csv")
    old = old[(old.version=="original")&(old.panel==panel)&(old.source==("trial23" if mot else "same"))]
    old = old.set_index(["pair",*INDEX])
    np.testing.assert_allclose(align[["B_score","D_top"]],old.loc[align.index,["B_score","D_top"]],atol=1e-10)
    print(panel,len(tr),len(te),len(off),flush=True)
    return tr,te,off,ck


def contrasts(frame,ids):
    for (panel,pair),group in frame.groupby(["panel","pair"]):
        x = group.drop(columns=["panel","pair"]).set_index(["mode",*ids]).sort_index()
        for name,diff in paths(x.loc["head"],x.loc["encoder"],x.loc["full"]).items():
            for key,a in diff.items():
                if a.isna().all():
                    continue
                assert np.isfinite(a).all()
                tags = dict(panel=panel,pair=pair,comparison=name,metric=key)
                if "person" in ids:
                    out = describe(a,**tags)
                    yield dict(**out,total=a.sum())
                else:
                    yield dict(**tags,mean=a.mean(),median=a.median(),positive=(a>1e-9).sum(),
                               negative=(a<-1e-9).sum(),minimum=a.min(),maximum=a.max())


def main(panels,root=OUT,results=RESULT,refs=DIR.parent/"transfer"):
    data = [assess(panel,root,results,refs) for panel in panels]
    folder = results/panels[0] if len(panels)==1 and root==OUT else results
    for tables0,key in zip(zip(*data),("training","test","reference","checks"),strict=True):
        frame = pd.concat(tables0)
        frame.to_csv(folder/(key+".csv"),index=False)
        if key!="checks":
            ids = INDEX if "person" in frame else ["h","seed"]
            stats = pd.DataFrame(contrasts(frame,ids))
            stats.to_csv(folder/(key+"_summary.csv"),index=False)
            if key=="test":
                print(stats.query("metric=='F1' and pair in ['V-R','E-P']").pivot(
                    index=["panel","pair"],columns="comparison",values="mean").round(3).to_string())


if __name__=="__main__":
    main([sys.argv[1]] if len(sys.argv)>1 else list(PANELS))
