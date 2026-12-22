"""Condense paired endpoint, permutation and held-out checks without treating runs as people."""
from pathlib import Path
import pandas as pd
import numpy as np

DATA = Path(__file__).resolve().parent/"results"
KEY = ["panel","h","seed"]


def common():
    g = pd.read_csv(DATA/"gradient.csv")
    j = pd.read_csv(DATA/"joint.csv")
    rows = []
    for (panel,state,part,weight),x in g.groupby(["panel","state","part","weight"]):
        assert len(x)==24
        for k in ["HH","HD","DD"]:
            y = x["V_"+k]
            base = x["R_"+k]
            diff = y-base
            raw = diff-x["self_"+k]
            cen = diff-x["center_"+k]-x["cself_"+k]
            inter = diff-x["add_"+k]
            rows.append(dict(panel=panel,state=state,part=part,weight=weight,measure=k,
                             mean_V=y.mean(),mean_perm=base.mean(),difference=diff.mean(),
                             median_ratio=np.median(y/base) if (base>0).all() else np.nan,
                             positive=(diff>0).sum(),latin_positive=(y>x["latin_"+k]).sum(),
                             raw_cross=(raw>0).sum(),centered_cross=(cen>0).sum(),
                             additive=x["add_"+k].mean(),interaction=inter.mean(),
                             interaction_positive=(inter>0).sum(),both_positive=((inter>0)&(raw>0)).sum()))
    pd.DataFrame(rows).to_csv(DATA/"grad_summary.csv",index=False)
    key = g.query("state=='P' and part=='all' and weight=='equal'").copy()
    key["interaction"] = key.V_HD-key.R_HD-key.add_HD
    key["HH_ratio"] = key.V_HH/key.R_HH
    key["HD_gap"] = key.V_HD-key.R_HD
    f = key[[*KEY,"HH_ratio","HD_gap","interaction","nll_direction"]].merge(j,on=KEY,validate="1:1")
    assert len(f)==96
    f["nll_opposite"] = f.nll_direction*f.NLL<0
    f["both_down"] = (f.F1<-1e-9)&(f.net<-1e-9)
    f["both_up"] = (f.F1>1e-9)&(f.net>1e-9)
    f.to_csv(DATA/"links.csv",index=False)
    print(f.groupby("panel")[["both_down","both_up","nll_opposite"]].sum())


def allocation(root):
    j = pd.read_csv(root/"joint.csv")
    costs = pd.read_csv(root/"response.csv")
    z = pd.read_csv(root/"contrasts.csv")
    rows = []
    for panel,a in j.groupby("panel"):
        q = costs[costs.panel==panel]
        v = q[q.arm=="V"].set_index(KEY)
        r = q[q.arm.str.startswith("R")].groupby(KEY).mean(numeric_only=True)
        m = pd.read_csv(root/panel/"scores.csv.gz").groupby(["branch","h","person","seed"]).F1.mean()
        d = (m["V"]-m["R"]).unstack("seed")
        folds = d.groupby("h").mean()
        np.testing.assert_allclose(folds.stack().sort_index(),
                                   a.set_index(["h","seed"]).F1.sort_index(),atol=1e-10)
        primary = z[(z.panel==panel)&(z.metric=="F1")].set_index("pair")["mean"]
        assert abs(primary["V-R"]-d.mean(1).mean()) < 1e-10
        drop = [d.drop(columns=s).mean(1) for s in d.columns]
        minus = [d.drop(h,level="h").mean(1).mean() for h in folds.index]
        a1 = d.mean(1)
        rows.append(dict(panel=panel,V_B=v.net_B.mean(),R_B=r.net_B.mean(),
            free_B=a.free_B.mean(),free_positive=(a.free_B>0).sum(),
            net_B=a.net_B.mean(),net_positive=(a.net_B>0).sum(),batch_positive=(a.batch_B>0).sum(),
            V_loss_advantage=-a.under_V.mean(),V_preferred=(a.under_V<0).sum(),
            P_loss_cost=a.net_C.mean(),P_costly=(a.net_C>0).sum(),
            F1=primary["V-R"],median=a1.median(),down=(a1<-1e-9).sum(),up=(a1>1e-9).sum(),
            no_worst_two=a1.sort_values().iloc[2:].mean(),
            drop_fold_low=min(minus),drop_fold_high=max(minus),
            drop_seed_low=min(w.mean() for w in drop),drop_seed_high=max(w.mean() for w in drop),
            drop_seed_majority=sum((w.mean()<0) and (w<-1e-9).sum()>len(w)/2
                                 and (w.groupby("h").mean()<-1e-9).sum()>=3
                                 and (d.drop(columns=s).mean()<-1e-9).sum()>=3
                                 for w,s in zip(drop,d.columns)),
            fixed=a.fixed.sum(),harmed=a.harmed.sum(),net=a.net.sum(),windows=a.n.sum()))
    pd.DataFrame(rows).to_csv(root/"allocation_summary.csv",index=False)


def paired_teachers():
    from allocation import VIEWS
    from score_assignment import INDEX,describe
    measures = ["F1","stairs","NLL","accuracy"]
    cells = {}
    for tag in ["WISDM","deep"]:
        t = pd.read_csv(DATA/tag/"scores.csv.gz").groupby(["branch",*INDEX])[measures].mean()
        base = pd.read_csv(VIEWS/tag/"scores.csv.gz").set_index(["arm",*INDEX]).sort_index()[measures]
        np.testing.assert_allclose(t.loc["E"],base.loc["syncE"],atol=1e-10)
        np.testing.assert_allclose(t.loc["P"],base.loc["syncPG"],atol=1e-10)
        cells[tag] = {arm:t.loc[arm] for arm in "EPVR"}
        cells[tag]["CE"] = base.loc["CE"]
    pd.testing.assert_frame_equal(cells["WISDM"]["CE"],cells["deep"]["CE"])
    rows = []
    for pair in ["E-CE","P-CE","E-P","V-R"]:
        a,b = pair.split("-")
        u,v = (cells[tag][a]-cells[tag][b] for tag in ["WISDM","deep"])
        assert len(u)==len(v)==48*6
        for key in measures:
            rows.append(describe(v[key]-u[key],pair=pair,metric=key,tree=u[key].mean(),deep=v[key].mean()))
    pd.DataFrame(rows).to_csv(DATA/"teachers.csv",index=False)


if __name__=="__main__":
    paired_teachers()
    common()
    allocation(DATA)
    if (DATA.parent/"regroup/results/joint.csv").is_file():
        allocation(DATA.parent/"regroup/results")
