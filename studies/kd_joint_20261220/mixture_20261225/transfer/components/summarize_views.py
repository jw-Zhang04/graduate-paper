"""Score per person before averaging environments or contrasting methods."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ACT=["walk","run","sit","stand","stairs"]
CM=[f"n{a}{b}" for a in range(5) for b in range(5)]
EXTERNAL=["KU","AICOS","Fordham","HARTH"]
KEY=["mode","view","signal","arm"]
METRICS=["F1","balanced","acc","ls_fix","ls_harm","own_fix","own_harm","run_pred",
         "static_run","sit_stand","stand_sit","walk_stairs","stairs_walk","run_stand","stand_run","run_recall"]+ACT


def rates(r):
    cm=r[CM].to_numpy().reshape(-1,5,5)
    true=cm.sum(2)
    n=true.sum(1)
    assert true.min()>0
    r[ACT]=200*cm.diagonal(axis1=1,axis2=2)/(true+cm.sum(1))
    r["F1"]=r[ACT].mean(axis=1)
    prob=cm/true[:,:,None]
    r["balanced"]=(200*prob.diagonal(axis1=1,axis2=2)/(1+prob.sum(1))).mean(1)
    r["acc"]=100*cm.trace(axis1=1,axis2=2)/n
    r["run_pred"]=100*cm[:,:,1].sum(1)/n
    r["static_run"]=100*cm[:,2:4,1].sum(1)/true[:,2:4].sum(1)
    for col,i,j in [("sit_stand",2,3),("stand_sit",3,2),("walk_stairs",0,4),("stairs_walk",4,0),
                    ("run_stand",1,3),("stand_run",3,1),("run_recall",1,1)]:
        r[col]=100*prob[:,i,j]
    for c in ["ls_fix","ls_harm","own_fix","own_harm"]:
        r[c]=100*r[c]/n
    ix=["mode","view","ds","person","outer","seed"]
    assert not r.duplicated(ix+["arm","signal"]).any()
    for col,extra,level in [("ls","arm","LS10"),("own","signal","observed")]:
        keys=ix+(["signal"] if col=="ls" else ["arm"])
        link=r.set_index(keys)
        ref=link[link[extra]==level].acc.reindex(link.index).values
        np.testing.assert_allclose(r.acc-ref,r[col+"_fix"]-r[col+"_harm"],atol=1e-10)
    return r.drop(columns=CM)


def replay(r):
    ix=["mode","outer","seed","ds","person","arm"]
    for v,prefix in [("original",""),("center","center_")]:
        ref=pd.read_csv(ROOT/(prefix+"people.csv.gz"),dtype={"person":str})
        ref=ref.query("policy=='WM' and mode in ['selected','1800'] and arm in ['LS10','CE','P3','P6']").copy()
        ref["mode"]=ref["mode"].replace({"1800":"fixed"})
        got=r.query("signal=='observed' and view==@v and arm!='swap'")
        delta=got.set_index(ix).F1-ref.set_index(ix).F1
        print(v,"paired",len(delta),"max F1 error",delta.abs().max())
        assert len(delta)==len(ref) and delta.notna().all() and delta.abs().max()<1e-7


def contrast(d):
    # Fixed folds and domains, resample paired users within each domain and shared seeds.
    rng=np.random.default_rng(251225)
    b=np.zeros((4000,6))
    for ds,x in d.groupby(level="ds"):
        by=x.groupby(level=["person","seed"]).mean().unstack()
        assert by.shape[1]==6 and not by.isna().any().any()
        b+=by.to_numpy()[rng.integers(len(by),size=(len(b),len(by)))].mean(1)
    boot=np.take_along_axis(b,rng.integers(6,size=b.shape),axis=1).mean(1)/d.index.get_level_values("ds").nunique()
    per=d.groupby(level=["ds","person"]).mean()
    s=d.groupby(level=["ds","outer","seed"]).mean()
    by=s.groupby("ds").mean()
    return dict(delta=by.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),
                people=len(per),wins=(per>1e-9).sum(),seeds=(s.groupby("seed").mean()>0).sum(),
                folds=(s.groupby("outer").mean()>0).sum(),cells=(s.groupby(["outer","seed"]).mean()>0).sum(),
                domains=(by>0).sum(),**by.to_dict())


def main():
    logs=sorted((ROOT/"runs/components").glob("*.csv"))
    if logs:
        audit=pd.concat([pd.read_csv(p) for p in logs],ignore_index=True)
        assert len(audit)==24 and audit.err.max()<1e-7
        audit.to_csv(HERE/"audit.csv",index=False)
    r=rates(pd.read_csv(HERE/"counts.csv.gz",dtype={"person":str}))
    replay(r)
    keys=KEY+["ds","person","outer","seed"]
    sites=r[r.ds.str.startswith("HARTH")].groupby(KEY+["ds"])[METRICS].mean()
    r["ds"]=r.ds.replace({"HARTH_back":"HARTH","HARTH_thigh":"HARTH"})
    r=r.groupby(keys)[METRICS].mean().reset_index()
    by=r.groupby(KEY+["ds"])[METRICS].mean()
    ext=by[by.index.get_level_values("ds").isin(EXTERNAL)].groupby(KEY).mean().reset_index()
    pd.concat([by.reset_index(),sites.reset_index(),ext.assign(ds="Common")],ignore_index=True).to_csv(
        HERE/"summary.csv",index=False)
    turn=by.reset_index().query("mode=='fixed' and signal in ['observed','joint_turn','mean_turn','residual_turn']")
    t=turn.pivot(index=["view","ds","arm"],columns="signal",values=["F1"]+ACT)
    def at(k):
        return t.xs(k,level=1,axis=1)
    ((at("observed")+at("joint_turn")-at("mean_turn")-at("residual_turn"))/2).to_csv(HERE/"rotation.csv")
    gains=[]
    for (mode,k,sig),sub in r[r.signal.isin(["observed","U","centered"])].groupby(["mode","arm","signal"]):
        table=sub.pivot(index=["ds","person","outer","seed"],columns="view",values="F1")
        if sig=="observed":
            table=table[table.index.get_level_values("ds").isin(EXTERNAL)]
        for a,b in [("device","center"),("device","original"),("center","original")]:
            gains.append(dict(mode=mode,arm=k,signal=sig,change=a+"-"+b,**contrast(table[a]-table[b])))
    pd.DataFrame(gains).to_csv(HERE/"view_changes.csv",index=False)
    pairs=[]
    for (mode,v,sig),frame in r.groupby(["mode","view","signal"]):
        if sig not in ["observed","U","centered","joint_turn"]:
            continue
        scores=frame.pivot(index=["ds","person","outer","seed"],columns="arm",values="F1")
        assert not scores.isna().any().any()
        if sig in ["observed","joint_turn"]:
            scores=scores[scores.index.get_level_values("ds").isin(EXTERNAL)]
            assert len(scores)==75*24
        for k in ["LS10","CE","P3","swap"]:
            pairs.append(dict(mode=mode,view=v,signal=sig,ref=k,**contrast(scores.P6-scores[k])))
    pd.DataFrame(pairs).to_csv(HERE/"pairs.csv",index=False)
    # Factorial decomposition of the gap between U and demeaned total acceleration.
    mot=by.reset_index().query("ds=='MOT' and mode=='fixed'")
    terms=[]
    for (v,k),block in mot.groupby(["view","arm"]):
        z=block.set_index("signal")[["F1"]+ACT]
        a=z.loc["Uc"]-z.loc["U"]
        b=z.loc["U_Gc"]-z.loc["U"]
        inter=z.loc["centered"]-z.loc["U"]-a-b
        for name,x in [("remove_U_mean",a+inter/2),("add_G_variation",b+inter/2),("interaction",inter)]:
            terms.append(dict(view=v,arm=k,effect=name,**x))
        np.testing.assert_allclose(a+b+inter,z.loc["centered"]-z.loc["U"])
    pd.DataFrame(terms).to_csv(HERE/"decomposition.csv",index=False)
    print(ext.query("signal=='observed'").pivot(index=["mode","view"],columns="arm",values="F1").round(3))


if __name__=="__main__":
    main()