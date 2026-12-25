"""Matched training and test compositions within the four sources, using held-out people only."""
from pathlib import Path
import sys
OUT=Path(__file__).resolve().parent
M=OUT.parent
sys.path.insert(0,str(M))
from check_plan import cases,read,LABELS,np,pd
from mix_score import SEEDS, ACTIONS

DS=list(LABELS)
ARMS=["CE","LS10","P3","P6"]


def targets(observed,held):
    # Joint laws, not a grid of independent tests. Each cell is source x true class.
    eq=np.full((4,5),.05)
    src=observed.sum(1,keepdims=True)
    yield "uniform",eq
    yield "exposure",observed
    yield "held",held
    yield "source_only",src*np.full((1,5),.2)
    yield "within_only",observed/src/4
    for j,name in enumerate(ACTIONS):
        q=np.full((4,5),.05/4)
        q[:,j]=.80/4
        yield name+"80",q
    for i,d in enumerate(DS):
        q=eq*(.2/.75)
        q[i]=.16
        yield d+"80",q
    for name,q in list(cases())[3:]:
        yield name,q.to_numpy()


def tv(a,b):
    return 50*np.abs(a-b).sum()


def evaluate(include_sample):
    e=read("evaluation")
    dist=pd.read_csv(OUT/"cell_distribution.csv").query("case=='equal'")
    rows=[]
    for h in range(4):
        te=e[e.h==h].reset_index(drop=True)
        by=te.groupby(["ds","person"],sort=True).indices
        strata=np.array([DS.index(d) for d,p in by])
        people=np.bincount(strata)
        def matrix(name,method="weight"):
            a=dist[(dist.h==h)&(dist.method==method)]
            return a.pivot(index="source",columns="action",values=name).loc[DS,ACTIONS].to_numpy()
        held=matrix("held_out_share")
        actual=matrix("exposure")
        np.testing.assert_allclose(held,pd.crosstab(te.ds,te.action).loc[DS].values/len(te))
        for method in (["weight","sample"] if include_sample else ["weight"]):
            freq=matrix("exposure",method)
            loss=matrix("loss",method)
            inputs=M/("runs" if method=="weight" else "sampling")
            for s in SEEDS:
                file=f"f{h}_{s}.npz"
                with np.load(inputs/file) as f:
                    np.testing.assert_array_equal(f["index"],np.flatnonzero(e.h==h))
                    pred={a:f["equal_"+a].argmax(1) for a in ARMS if "equal_"+a in f}
                if method=="sample":
                    with np.load(M/"sampler_p3/runs"/file) as f:
                        np.testing.assert_array_equal(f["index"],np.flatnonzero(e.h==h))
                        pred["P3"]=f["equal_P3"].argmax(1)
                y=te.action.values
                cm=np.array([[np.bincount(y[ix]*5+pred[a][ix],minlength=25).reshape(5,5)
                              for ix in by.values()] for a in ARMS])
                assert cm.shape==(4,len(by),5,5) and (cm.sum(3)>0).all()
                cond=cm/cm.sum(3,keepdims=True)
                for key,q in list(targets(actual,held))+[("matched_input",freq),("matched_loss",loss)]:
                    assert abs(q.sum()-1)<1e-10 and q.min()>0
                    source=q.sum(1)
                    w=source[strata]/people[strata]
                    joint=cond*(q/source[:,None])[None,strata,:,None]
                    np.testing.assert_allclose((joint*w[None,:,None,None]).sum((1,2,3)),1)
                    f1=(200*joint.diagonal(axis1=2,axis2=3)/(joint.sum(2)+joint.sum(3))).mean(2)
                    per=f1@w
                    row=dict(h=h,seed=s,method=method,scenario=key,
                        tv_input=tv(q,freq),tv_loss=tv(q,loss),tv_input_source=tv(source,freq.sum(1)),
                        tv_input_action=tv(q.sum(0),freq.sum(0)),**dict(zip(ARMS,per)))
                    rows.append(row)
    t=pd.DataFrame(rows)
    for b in ARMS[:-1]:
        t["P6-"+b]=t.P6-t[b]
    # Equal folds give every paired model identical mass.
    cols=["tv_input","tv_loss","tv_input_source","tv_input_action",*ARMS,"P6-CE","P6-LS10","P6-P3"]
    res=t.groupby(["method","scenario"],sort=False)[cols].mean()
    for k in ["P6","P6-LS10","P6-P3"]:
        for ref in ["matched_input","matched_loss"]:
            res[k+"_change_from_"+ref]=res[k]-res.index.get_level_values("method").map(res.xs(ref,level="scenario")[k])
    np.testing.assert_allclose(res.xs("matched_input",level=1).tv_input,0)
    np.testing.assert_allclose(res.xs("matched_loss",level=1).tv_loss,0)
    w=t.pivot(index=["method","h","seed"],columns="scenario",values="P6-LS10")
    effect=pd.DataFrame(index=w.index)
    effect["source"]=((w.source_only-w.uniform)+(w.exposure-w.within_only))/2
    effect["action"]=((w.within_only-w.uniform)+(w.exposure-w.source_only))/2
    np.testing.assert_allclose(effect.source+effect.action,w.exposure-w.uniform)
    effect.to_csv(OUT/"composition_effect.csv")
    t.to_csv(OUT/"reference_by_fit.csv",index=False)
    res.to_csv(OUT/"reference_scores.csv")
    print(res[["tv_input","tv_loss","P6","P6-LS10","P6-P3"]].round(3))


if __name__=="__main__":
    evaluate("--sample" in sys.argv)
