"""Recompute all results from compressed counts, constraint checks and training responses."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"components"))
from summarize_views import contrast, ACT, CM, EXTERNAL

ID=["mode","ds","person","outer","seed"]
METRICS=["F1","acc","fix","harm","ls_fix","ls_harm"]+ACT


def participants():
    r=pd.read_csv(HERE/"counts.csv.gz",dtype={"person":str})
    assert len(r)==55440 and not r.duplicated(ID+["arm"]).any()
    cm=r[CM].values.reshape(-1,5,5)
    n=cm.sum((1,2))
    assert cm.sum(2).min()>0
    r[ACT]=200*cm.diagonal(axis1=1,axis2=2)/(cm.sum(1)+cm.sum(2))
    r["F1"]=r[ACT].mean(axis=1)
    r["acc"]=100*cm.trace(axis1=1,axis2=2)/n
    for a,tag in [("LS10","ls_"),("P6","")]:
        ref=r[r.arm==a].set_index(ID).acc.reindex(pd.MultiIndex.from_frame(r[ID])).values
        for col in ["fix","harm"]:
            r[tag+col]=100*r[a+"_"+col]/n
        np.testing.assert_allclose(r.acc-ref,r[tag+"fix"]-r[tag+"harm"],atol=1e-9)
    # Prior WM replay covers both budgets, including both HARTH sites.
    prior=pd.read_csv(HERE.parent/"people.csv.gz",dtype={"person":str})
    prior=prior[(prior.policy=="WM")&prior["mode"].isin(["at_LS","1800"])&prior.arm.isin(["P6","LS10"])]
    key=ID+["arm"]
    match=r[r.arm.isin(["P6","LS10"])].merge(prior,on=key,validate="1:1",suffixes=("","_old"))
    assert len(match)==len(prior)==24*110*4
    for field in ["F1","acc","step"]:
        np.testing.assert_allclose(match[field],match[field+"_old"],rtol=0,atol=1e-9)
    r.ds=r.ds.replace({"HARTH_back":"HARTH","HARTH_thigh":"HARTH"})
    r["arm"]=r.arm.replace({"F0":"F","F1":"F","F2":"F"})
    return r.groupby(ID+["arm"])[METRICS].mean().reset_index()


def main():
    checks=pd.read_csv(HERE/"constraints.csv")
    assert len(checks)==288 and checks.err.max()<1e-7 and checks.mean_err.max()<1e-7
    amp=checks.pivot(index=["outer","seed","end"],columns="arm",values="full")
    assert len(amp)==144 and abs(amp.RD-amp.SD).max()<1e-7
    exchange=pd.read_csv(HERE/"exchange.csv")
    assert len(exchange)==96 and exchange.error.max()<2e-7
    ex=exchange.pivot(index=["outer","seed"],columns="arm",values="B")
    response=ex.E-ex[["F0","F1","F2"]].mean(axis=1)
    assert len(response)==24 and ex.notna().all().all()
    assert exchange.groupby(["outer","seed"]).mass.agg(np.ptp).max()<1e-8
    rival=checks.pivot(index=["outer","seed","end"],columns="arm",values="rival")
    print("smaller rival RMS",sum(rival.RD<rival.SD),"of",len(amp),
          "energy decrease",1-(rival.RD**2).mean()/(rival.SD**2).mean())
    x=participants()
    summary=[]
    effects=[]
    cells=[]
    for (mode,external),block in x.groupby(["mode",x.ds.isin(EXTERNAL)]):
        domain="external" if external else "source"
        t=block.groupby(["ds","arm"])[METRICS].mean()
        summary.extend([t.reset_index().assign(mode=mode,domain=domain),
                        t.groupby("arm").mean().reset_index().assign(mode=mode,domain=domain,ds="Mean")])
        data={k:g.set_index(ID[1:])[METRICS] for k,g in block.groupby("arm")}
        assert all(a.index.equals(data["P6"].index) for a in data.values())
        pairs=["R-S","RD-SD","R-P6","R-LS10","R-CE","S-P6","S-LS10","P6-LS10","P6-P3","RD-R","SD-S"]
        if mode=="1800":
            pairs.extend(["E-F","E-P","F-P"])
        diffs={name:data[name.split("-")[0]]-data[name.split("-")[1]] for name in pairs}
        diffs["attenuation"]=diffs["R-S"]-diffs["RD-SD"]
        for name,v in diffs.items():
            stats=contrast(v.F1)
            avg=v.groupby(level="ds").mean().mean()
            np.testing.assert_allclose(avg.F1,stats["delta"])
            effects.append(dict(mode=mode,domain=domain,pair=name,**stats,**avg.drop("F1").to_dict()))
            grid=v.F1.groupby(level=["ds","outer","seed"]).mean().groupby(level=["outer","seed"]).mean()
            cells.append(grid.rename("dF1").to_frame().assign(mode=mode,domain=domain,pair=name,
                         dB=response if name=="E-F" else np.nan).reset_index())
    pd.concat(summary,ignore_index=True).to_csv(HERE/"domains.csv",index=False)
    pd.concat(cells,ignore_index=True).to_csv(HERE/"cells.csv",index=False)
    effects=pd.DataFrame(effects)
    effects.to_csv(HERE/"effects.csv",index=False)
    print("positive response",sum(response>0),"of",len(response),"mean",response.mean())
    print(effects[effects.pair.isin(["E-F","R-S","attenuation","R-P6","R-LS10"])][
        ["mode","domain","pair","delta","wins","people","seeds","fix","harm"]].round(4).to_string(index=False))


if __name__=="__main__":
    main()
