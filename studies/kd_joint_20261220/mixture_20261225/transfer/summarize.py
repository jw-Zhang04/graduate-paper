"""Matched summaries. A location, fold or seed does not create another person."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
COMMON = ["KU","AICOS","Fordham","HARTH"]
VALUE = ["F1","balanced","NLL","balanced_NLL","acc","fix","harm","walk","run","sit","stand","stairs"]


def history():
    files = sorted((OUT/"runs").glob("*.csv"))
    if files:
        assert len(files)==72
        audit = pd.concat([pd.read_csv(p).assign(run=p.stem) for p in files])
        assert audit.mean_err.max()<1e-7 and audit.quota_err.max()==0
        audit.to_csv(OUT/"audit.csv",index=False)
    data = pd.read_csv(OUT/"curves.csv.gz")
    keys = ["policy","arm","a","b","seed","step","split"]
    by = data.groupby(keys+["ds"])[VALUE[:4]].mean().groupby(keys).mean()
    by.groupby(["policy","arm","step","split"]).mean().reset_index().to_csv(OUT/"trajectory.csv",index=False)
    tail = by.balanced.unstack(["step","split"])
    a = tail[1800,"fit"]-tail[1500,"fit"]
    b = tail[1800,"val"]-tail[1500,"val"]
    print(pd.DataFrame(dict(train=a,valid=b,opposite=(a>0)&(b<0),decline=b<0)).groupby(level=[0,1]).mean().round(3))


def contrasts(t):
    keys = ["outer","seed","ds","person"]
    wide = t.set_index(keys+["policy","arm"]).F1.unstack(["policy","arm"]).sort_index()
    assert not wide.isna().any().any()
    out = []
    for label,first,second in [
        *((s+" "+a+"-"+b,(s,a),(s,b)) for s in ("W","WM") for a,b in
          [("P6","LS10"),("P6","P3"),("P6","CE"),("Half","P6"),("Half","LS10"),("C","P6"),("C","LS10")]),
        *((a+" WM-W",("WM",a),("W",a)) for a in ["LS10","CE","P6","P3","Half","C"])]:
        z = wide[first]-wide[second]
        rng = np.random.default_rng(20261225)
        n = 4000
        # Fixed environments and split plan. Resample people within each domain and shared seeds.
        bs = np.zeros((n,6))
        for ds,g in z.groupby(level="ds"):
            u = g.groupby(level=["person","seed"]).mean().unstack()
            assert u.shape[1]==6 and not u.isna().any().any()
            draw = rng.integers(len(u),size=(n,len(u)))
            bs += u.to_numpy()[draw].mean(1)/4
        boot = np.take_along_axis(bs,rng.integers(6,size=bs.shape),axis=1).mean(1)
        values = z.groupby(level=["ds","outer","seed"]).mean()
        by = values.groupby("ds").mean()
        loo = (by.sum()-by)/3
        out.append(dict(comparison=label,delta=by.mean(),low=np.quantile(boot,.025),
              high=np.quantile(boot,.975),domains=(by>0).sum(),folds=(values.groupby("outer").mean()>0).sum(),
              seeds=(values.groupby("seed").mean()>0).sum(),loo_min=loo.min(),loo_max=loo.max(),**by))
    return pd.DataFrame(out)


def report():
    r = pd.read_csv(OUT/"people.csv.gz")
    keys = ["policy","mode","arm","ds","outer","seed","person"]
    assert not r.duplicated(keys).any()
    assert set(r["mode"])=={"selected","at_LS","600","1200","1800"}
    np.testing.assert_allclose(r.F1,r[VALUE[-5:]].mean(axis=1),atol=1e-9)
    r["ds"] = r.ds.replace({"HARTH_thigh":"HARTH","HARTH_back":"HARTH"})
    by = r.groupby(keys)[VALUE].mean().reset_index()
    common = by[by.ds.isin(COMMON)]
    assert common.groupby(keys[:3]).size().eq(75*24).all()
    domains = by.groupby(keys[:4])[VALUE].mean()
    average = common.groupby(keys[:4])[VALUE].mean().groupby(keys[:3]).mean()
    pd.concat([domains.reset_index(),average.reset_index().assign(ds="Common")]).to_csv(OUT/"domains.csv",index=False)
    chosen = common[common["mode"]=="selected"]
    result = contrasts(chosen)
    result.to_csv(OUT/"contrasts.csv",index=False)
    print(average[["F1","balanced","fix","harm"]].round(3).to_string())
    print(result.round(3).to_string(index=False))
    if (OUT/"center_people.csv.gz").exists():
        control = by.query("policy=='WM' and mode in ['selected','1800'] and arm in ['LS10','P3','CE','P6']")
        extra = pd.read_csv(OUT/"center_people.csv.gz")
        extra["ds"] = extra.ds.replace({"HARTH_back":"HARTH","HARTH_thigh":"HARTH"})
        extra = extra.groupby(keys)[VALUE+["predict_run_pct"]].mean().sort_index()
        control = control.set_index(keys).sort_index()
        pd.testing.assert_index_equal(control.index,extra.index)
        extra["gain"] = extra.F1-control.F1
        rows = extra.reset_index().groupby(["mode","ds","arm"]).mean(numeric_only=True)
        rows = rows[VALUE+["predict_run_pct","gain"]]
        rows.to_csv(OUT/"center_domains.csv")
        print(rows.loc["selected",["F1","gain","predict_run_pct"]].round(3).to_string())
        logs = sorted((OUT/"runs/center").glob("*.csv"))
        if logs:
            assert len(logs)==24
            meta = pd.concat([pd.read_csv(p).assign(run=p.stem) for p in logs]).set_index("run")
            orig = pd.read_csv(OUT/"audit.csv").set_index("run").loc[meta.index]
            cols = ["train","cover","min_group","quota_err","mean_err","max_repeat"]
            pd.testing.assert_frame_equal(orig[cols],meta[cols])
            meta.to_csv(OUT/"center_audit.csv")


if __name__=="__main__":
    history()
    report()