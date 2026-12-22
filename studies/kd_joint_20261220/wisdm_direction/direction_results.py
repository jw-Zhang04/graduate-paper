"""Paired primary contrasts and decision accounting for the pre-specified WISDM readouts."""
from measure import PRED,ARMS,STEPS
from fit_direction import HERE,DEST,BASE,JOBS,TIMES,ce
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(HERE.parent/"review_7d3a564"))
from audit_mechanism import credit, summarize

ACTIONS = np.array(["walk","jog","stairs","sit","stand"])
PAIRS = [("Plus_G","Minus_G"),("Plus_G","G2"),("Minus_G","G2")]
KEY = ["h","person","seed"]


def paired(data):
    wide = data.pivot(index=KEY,columns="arm",values=["F1","recall","CE","margin"])
    diffs = {}
    for field in ["F1","recall","CE","margin"]:
        x = wide[field]
        for a,b in PAIRS:
            diffs[f"{field}_{a}-{b}"] = x[a]-x[b]
        diffs[field+"_symmetric"] = (x.Plus_G+x.Minus_G)/2-x.G2
    d = pd.DataFrame(diffs)
    users = d.groupby(["h","person"]).mean()
    users.to_csv(DEST/"individual.csv")
    stats = pd.DataFrame(summarize("WISDM",d.reset_index().assign(ds="WISDM"))).set_index("metric")
    stats["median"] = users.median()
    for h,row in users.groupby("h").mean().iterrows():
        stats["fold"+str(h)] = row
    for s,row in d.groupby("seed").mean().iterrows():
        stats[str(s)] = row
    stats.to_csv(DEST/"contrasts.csv")
    print(stats.iloc[:4].round(4).to_string())


def timecourse(frame):
    mean = frame.groupby(["side","step","arm"])[["F1","recall","CE","margin","response"]].mean()
    mean.to_csv(DEST/"levels.csv")
    rows = []
    for side in ("train","test"):
        v = frame[(frame.side==side)&(frame.step>0)].drop(columns="side").set_index(KEY+["step","arm"])
        for a,b in [*PAIRS,(STEPS[0],STEPS[1]),(STEPS[0],"G2"),(STEPS[1],"G2")]:
            d = v.xs(a,level="arm")-v.xs(b,level="arm")
            assert d.n.eq(0).all()
            for t,g in d.groupby("step"):
                people = g.groupby("person").mean()
                rows.append([side,t,a+"-"+b,*people[["F1","recall","CE","margin","response"]].mean(),
                             (people.F1>1e-9).sum(),(people.F1< -1e-9).sum(),
                             (g.groupby(["h","seed"]).CE.mean()<0).sum()])
    curve = pd.DataFrame(rows,columns="side step pair F1 recall CE margin response up down CE_lower_runs".split())
    curve.to_csv(DEST/"differences.csv",index=False)


def local_effects(frame):
    l = pd.read_csv(DEST/"local.csv")
    train = frame.query("side=='train'").groupby(["step","h","seed","arm"]).CE.mean().unstack()
    for tag,delta in [("actual_plus",train[STEPS[0]]-train.G2),
                      ("actual_minus",train[STEPS[1]]-train.G2),
                      ("actual_half",(train[STEPS[0]]-train[STEPS[1]])/2)]:
        a = delta.dropna().reset_index(name="ce_dot")
        assert len(a)==24*len(TIMES)
        l = pd.concat([l,a.assign(direction=tag,from_step=a.step-1).drop(columns="step")],ignore_index=True)
    cols = ["ce_dot","ce_cos","scaled_cos","norm"]
    t = l.groupby(["from_step","direction"])
    table = t[cols].mean()
    table["ce_down"] = t.ce_dot.apply(lambda x:(x<0).sum())
    table["runs"] = t.size()
    table.to_csv(DEST/"local_means.csv")

def decisions(data):
    index = pd.read_csv(BASE/"evaluation.csv.gz")
    expected = data.query("side=='test'").set_index(KEY+["step","arm"]).F1
    trajectories, events, flows = [], [], []
    ts = np.array((0,*TIMES))
    last = ts>=450
    for h,seed in JOBS:
        f = index[index.fold==h].reset_index(drop=True)
        with np.load(PRED/f"fold{h}_{seed}.npz") as archive:
            z = {a:np.stack([archive[a+"_"+str(t)] for t in ts]).astype(float) for a in ARMS}
        for u,part in f.groupby("person"):
            y = part.y.to_numpy()
            predictions = {}
            for arm in ARMS:
                v = z[arm][:,part.index]
                p = predictions[arm] = v.argmax(2)
                cm = np.array([np.bincount(y*5+row,minlength=25).reshape(5,5) for row in p])
                n = cm.sum(2)
                recall = cm.diagonal(axis1=1,axis2=2)/n
                f1 = 200*cm.diagonal(axis1=1,axis2=2)/(n+cm.sum(1))
                for c in range(5):
                    a = v[:,y==c]
                    rival = np.delete(a,c,axis=2).max(2)
                    margin = (a[:,:,c]-rival).mean(1)
                    jog_gap = (a[:,:,c]-a[:,:,1]).mean(1)
                    for j,t in enumerate(ts):
                        trajectories.append([h,u,seed,arm,t,ACTIONS[c],n[j,c],f1[j,c],100*recall[j,c],
                                             margin[j],jog_gap[j],*cm[j,c]])
            for first,base in PAIRS:
                new,old = predictions[first], predictions[base]
                harm = (new!=y)&(old==y)
                fix = (new==y)&(old!=y)
                switch = (new!=old)&(new!=y)&(old!=y)
                points = credit(y,new[-1],old[-1],5)
                jog_changed = (new[-1]==1) != (old[-1]==1)
                pair = first+"-"+base
                actual = [expected.at[h,u,seed,600,k] for k in (first,base)]
                np.testing.assert_allclose(points.sum(),actual[0]-actual[1],rtol=0,atol=1e-8)
                for c in range(5):
                    ix = y==c
                    durable_harm = harm[last].all(0)&ix
                    durable_fix = fix[last].all(0)&ix
                    events.append([h,u,seed,pair,ACTIONS[c],ix.sum(),fix[-1,ix].sum(),harm[-1,ix].sum(),
                                   switch[-1,ix].sum(),points[ix].sum(),durable_fix.sum(),durable_harm.sum(),
                                   points[durable_fix|durable_harm].sum(),
                                   points[ix&jog_changed].sum(),points[ix&~jog_changed].sum()])
                    for j,t in enumerate(ts[1:],1):
                        a,b = new[j,ix],old[j,ix]
                        flows.append([pair,t,ACTIONS[c],(a!=b).sum(),fix[j,ix].sum(),harm[j,ix].sum(),
                                      switch[j,ix].sum(),((a==1)&(b==c)&(a!=b)).sum(),
                                      ((a==c)&(b==1)&(a!=b)).sum(),
                                      ((a==1)&switch[j,ix]).sum(),((b==1)&switch[j,ix]).sum()])
    act = pd.DataFrame(trajectories,columns="h person seed arm step action n F1 recall margin jog_gap".split()+
                       ["to_"+a for a in ACTIONS])
    assert len(act)==48*6*5*3*len(ts)
    scores = act.groupby(KEY+["step","arm"]).F1.mean()
    np.testing.assert_allclose(scores,expected.loc[scores.index],atol=1e-8,rtol=0)
    act.to_csv(DEST/"action_by_person.csv.gz",index=False,float_format="%.10g")
    for a in ACTIONS:
        act["to_"+a] *= 100./act.n
    act.groupby(["arm","step","action"])[list(act.columns[7:])].mean().to_csv(DEST/"actions.csv")
    cols = ("h person seed pair action n fix harm switch credit lasting_fix lasting_harm lasting_credit "
            "jog_change_credit other_credit")
    events = pd.DataFrame(events,columns=cols.split())
    np.testing.assert_allclose(events.jog_change_credit+events.other_credit,events.credit,rtol=0,atol=1e-10)
    assert events.groupby("pair").n.sum().eq(21407*6).all()
    events.to_csv(DEST/"events_by_person.csv.gz",index=False)
    totals = events.groupby(["pair","action"])[list(events.columns[5:])].sum()
    totals[["credit","lasting_credit","jog_change_credit","other_credit"]] /= 48*6
    totals.to_csv(DEST/"events.csv")
    # Keep the unit of uncertainty at person and paired seed, including for window credits.
    primary = events[events.pair=="Plus_G-Minus_G"]
    changes = primary.pivot(index=KEY,columns="action",values="credit").add_prefix("credit_")
    changes = changes.join(primary.groupby(KEY)[["jog_change_credit","other_credit","lasting_credit"]].sum())
    changes["lasting_stairs"] = primary[primary.action=="stairs"].set_index(KEY).lasting_credit
    measured = act[act.step==600].set_index(KEY+["action","arm"])[["recall","margin","F1"]]
    delta = (measured.xs("Plus_G",level="arm")-measured.xs("Minus_G",level="arm")).unstack("action")
    delta.columns = ["_".join(c) for c in delta.columns]
    summary = changes.join(delta).reset_index().assign(ds="WISDM")
    pd.DataFrame(summarize("WISDM",summary)).to_csv(DEST/"action_contrasts.csv",index=False)
    cols = "pair step action changed fix harm switch correct_to_jog jog_to_correct wrong_to_jog jog_to_wrong"
    changes = pd.DataFrame(flows,columns=cols.split()).groupby(["pair","step","action"]).sum()
    assert changes.changed.eq(changes.fix+changes.harm+changes.switch).all()
    for col in ("fix","harm","switch"):
        np.testing.assert_array_equal(changes.xs(600,level="step")[col],totals[col])
    changes.to_csv(DEST/"flows.csv")


if __name__=="__main__":
    frame = pd.read_csv(DEST/"people.csv.gz")
    test = frame.query("side=='test' and step==600 and arm in @ARMS")
    paired(test)
    timecourse(frame)
    local_effects(frame)
    decisions(frame[frame.arm.isin(ARMS)])
