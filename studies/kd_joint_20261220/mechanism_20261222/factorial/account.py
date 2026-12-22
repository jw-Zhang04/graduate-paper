"""Paired simple effects, interaction and fixed-order terms for the synchronized four cells."""
from complete import SETS, MOT, OUT, VIEWS, SEEDS, steps, np, pd, json
from allocation import tables, FOLDS
from score_assignment import INDEX, describe
from design import scores

METRICS = ["F1","NLL","accuracy","net","stairs","stairs_run","stairs_walk","walk","walk_stairs"]
EDGES = ("U-G","E-P","P-G","E-U","I-CE","G-I","G-CE","E-CE","P-CE")


def collect(panel,regime):
    ds = SETS[panel]
    _,test = tables(ds)
    records,parts,events,checks = [],[],[],[]
    k = test.y.nunique()
    codes = np.arange(5) if k==5 else np.array([2,2,0,1,4,3])
    for h in FOLDS:
        held = test[test.fold==h].reset_index(drop=True)
        y,who = held.y.to_numpy(),held.person.to_numpy()
        for s in SEEDS:
            use = "original" if regime=="50" and h==1 else regime
            stem = OUT/panel/use/f"fold{h}_{s}"
            info = json.loads(stem.with_suffix(".json").read_text())
            assert (info["h"],info["seed"],info["panel"],info["regime"])==(h,s,panel,use)
            n = steps(ds,h) if regime=="original" else (450,600,450,600)[h]
            assert info["step"]==n and info["replay"] and stem.with_suffix(".pt").exists()
            if h==0 and s==SEEDS[0]:
                assert info["matches_eager"]
            tag = dict(panel=panel,regime=regime,h=h,seed=s)
            checks.append(dict(**tag,step=n,reused=use!=regime,error=info["error"]))
            for edge,values in info["parts"].items():
                parts.append(dict(**tag,pair=edge,**values))
            with np.load(stem.with_suffix(".npz")) as f:
                corr = {}
                for a in ["CE","I","G","U","P","E"]:
                    z = f[a]
                    assert z.shape==(len(y),k) and np.isfinite(z).all()
                    p = z.argmax(1)
                    corr[a] = p==y
                    for person,size,macro,nll,acc in scores(z,y,who):
                        ix = who==person
                        stairs = codes[p[ix&(codes[y]==2)]]
                        walk = codes[p[ix&(codes[y]==0)]]
                        records.append(dict(**tag,person=person,arm=a,n=size,F1=macro,NLL=nll,accuracy=acc,
                                            net=int(corr[a][ix].sum()),stairs=100*(stairs==2).mean(),
                                            stairs_run=100*(stairs==1).mean(),stairs_walk=100*(stairs==0).mean(),
                                            walk=100*(walk==0).mean(),walk_stairs=100*(walk==2).mean()))
                for edge in EDGES:
                    a,b = edge.split("-")
                    fixed = int((corr[a]&~corr[b]).sum())
                    harmed = int((~corr[a]&corr[b]).sum())
                    events.append(dict(**tag,pair=edge,fixed=fixed,harmed=harmed,net=fixed-harmed))
    frame = pd.DataFrame(records)
    assert len(frame)==test.person.nunique()*6*6
    training = pd.DataFrame(parts)
    if regime=="original":
        folder = MOT/"results/MOT" if panel=="strong" else OUT.parent.parent/"results"/panel
        old = pd.read_csv(folder/"response.csv").query("arm=='E'").set_index(["h","seed"])
        actual = training.query("pair=='E-P'").set_index(["h","seed"])
        np.testing.assert_allclose(actual[["B","W","C","gain"]],old.loc[actual.index,
                                   ["net_B","net_W","net_C","net_gain"]],atol=1e-10)
        base = pd.read_csv(folder/"scores.csv.gz").groupby(["branch",*INDEX])[METRICS[:3]].mean()
        for a in ["P","E"]:
            z = frame[frame.arm==a].set_index(INDEX)
            np.testing.assert_allclose(z[METRICS[:3]],base.loc[a].loc[z.index],atol=1e-10)
    else:
        m = pd.read_csv(MOT/"choice/paired.csv.gz").query("policy=='common'").set_index(["arm",*INDEX])
        for a in ["P","E","CE"]:
            oldarm = a if a=="CE" else ("deep" if panel=="strong" else "tree")+a+regime
            z = frame[frame.arm==a].set_index(INDEX)
            np.testing.assert_allclose(z[METRICS[:3]],m.loc[oldarm].loc[z.index,METRICS[:3]],atol=1e-10)
    return frame,training,pd.DataFrame(events),pd.DataFrame(checks)


def decompose(a):
    d = {}
    for edge in EDGES:
        p,q = edge.split("-")
        d[edge] = a.loc[p]-a.loc[q]
    d["people"] = (d["U-G"]+d["E-P"])/2
    d["window"] = (d["P-G"]+d["E-U"])/2
    d["interaction"] = d["E-P"]-d["U-G"]
    np.testing.assert_allclose(d["E-U"]-d["P-G"],d["interaction"],atol=1e-12)
    np.testing.assert_allclose(d["E-CE"],d["I-CE"]+d["G-I"]+d["people"]+d["window"],atol=1e-12)
    return d

def main():
    panels = [(a,"original") for a in SETS]+[(a,w) for a in ("MOT","strong") for w in ("25","50")]
    sets = []
    for a,w in panels:
        sets.append(collect(a,w))
        print(a,w,"verified",flush=True)
    scores_all,tr,ev,ck = (pd.concat(z,ignore_index=True) for z in zip(*sets,strict=True))
    assert len(ck)==216 and ck.reused.sum()==12 and ck.error.max()<2e-7
    checks = ck[~ck.reused]
    assert checks.step.sum()==sum(steps(ds,h)*6 for ds in SETS.values() for h in FOLDS)+6*2*(2100*2-600)
    keys = ["panel","regime"]
    groups,rows = {},[]
    for (a,w),z in scores_all.groupby(keys):
        x = z.set_index(["arm",*INDEX])[METRICS].sort_index()
        groups[a,w] = decompose(x)
        for pair in EDGES:
            net = ev[(ev.panel==a)&(ev.regime==w)&(ev.pair==pair)].net.sum()
            np.testing.assert_allclose(net,groups[a,w][pair].net.sum(),atol=1e-10)
    for a in ("MOT","strong"):
        groups[a,"50-25"] = {key:x-groups[a,"25"][key] for key,x in groups[a,"50"].items()}
    for teacher,tree in [("strong","MOT"),("deep","WISDM")]:
        for w in (["original","25","50"] if teacher=="strong" else ["original"]):
            groups[teacher+"-tree",w] = {key:x-groups[tree,w][key] for key,x in groups[teacher,w].items()}
    for (a,w),effects in groups.items():
        for pair,q in effects.items():
            for metric,value in q.items():
                rows.append(describe(value,panel=a,regime=w,pair=pair,metric=metric,total=value.sum()))
    summary = pd.DataFrame(rows)
    levels = scores_all.groupby([*keys,"arm"])[[a for a in METRICS if a!="net"]].mean().reset_index()
    tag = [*keys,"pair"]
    info = tr.assign(positive=tr.gain>0,flip=(tr.W<tr.C)&(tr.gain>0)).groupby(tag)
    compact = info[["B","W","C","gain"]].mean().join(info[["positive","flip"]].sum())
    compact = compact.join(ev.groupby(tag)[["fixed","harmed","net"]].sum())
    compact.to_csv(OUT/"links.csv")
    scores_all.rename(columns={"net":"correct"}).to_csv(OUT/"scores.csv.gz",index=False)
    for file,a in [("events",ev),("training",tr),("checks",ck),("levels",levels),("contrasts",summary)]:
        a.to_csv(OUT/(file+".csv"),index=False)
    print("models",len(checks)*3,"updates",checks.step.sum()*3)
    print(summary.query("metric=='F1'").pivot(index=keys,columns="pair",values="mean").round(3).to_string())


if __name__=="__main__":
    main()
