"""Evaluate frozen source-only decisions and fixed trajectory contrasts."""
import sys
from pathlib import Path
from validate import (OUT, RUN, SOURCES, ARMS, CACHE, inputs, np, pd, torch,
                      Student, base, score, group, forward)
from source_fit import M, SEEDS
sys.path.insert(0,str(M/"ood"))
from pair_score import external_data


def test_sets():
    _,_,ev,query = inputs(CACHE)
    pieces,waves = [ev],[query]
    archive = Path.home()/"Downloads/HAR_Mixture_Audit_addce464.zip"
    for ds,site,t,x in external_data(archive):
        if ds not in ("Fordham","HARTH"):
            continue
        complete = t.groupby("person").action.transform("nunique").eq(5).to_numpy()
        pieces.append(t.loc[complete,["person","action"]].assign(
            ds=ds if ds=="Fordham" else ds+"_"+site,h=-1))
        waves.append(x[complete])
    table = pd.concat(pieces,ignore_index=True)
    assert table.groupby("ds").person.nunique().to_dict()==dict(
        WISDM=48,MOT=24,KU=18,AICOS=22,Fordham=18,HARTH_back=17,HARTH_thigh=17)
    return table,torch.cat(waves)


@torch.inference_mode()
def run(center=False):
    root = RUN/"center" if center else RUN
    policies = ["WM"] if center else SOURCES
    modes = ["selected","1800"] if center else ["selected","at_LS","600","1200","1800"]
    methods = ARMS[:4] if center else ARMS
    choices = pd.read_csv(OUT/"steps.csv").set_index(["policy","outer","arm"]).selected
    net = Student("motion",5).eval().cuda()
    ev,x = test_sets()
    rows = []
    for h in reversed(range(4)):
        folds = "".join(str(i) for i in range(4) if i!=h)
        for policy in policies:
            src = SOURCES[policy]
            selected = choices.loc[policy,h].to_dict()
            assert set(selected)==set(ARMS)
            test = (~ev.ds.isin(src)|(ev.h==h)).to_numpy()
            meta = group(ev[test])
            batch = x[test].cuda()
            for seed in SEEDS:
                snapshots = torch.load(root/f"{policy}_{folds}_{seed}.pt",weights_only=True)
                cache = {}
                for mode in modes:
                    arms = methods if mode in ("selected","1800") else ["LS10","P6"]
                    for arm in arms:
                        step = selected["LS10" if mode=="at_LS" else arm] if mode in ("selected","at_LS") else int(mode)
                        if (arm,step) not in cache:
                            cache[arm,step] = forward(net,batch,snapshots[step][arm])
                        z = cache[arm,step]
                        if arm=="LS10":
                            anchor = z.argmax(1)==meta[2]
                        r = score(meta,z,anchor)
                        if center:
                            _,g,_,counts = meta
                            r["predict_run_pct"] = 100*np.bincount(g,z.argmax(1)==1)/counts.sum(1)
                        rows.append(r.assign(policy=policy,outer=h,seed=seed,mode=mode,arm=arm,step=step))
                del cache
            print(h,policy,flush=True)
    out = pd.concat(rows,ignore_index=True)
    assert np.isfinite(out.NLL).all()
    baseline = out.groupby(["ds","person","policy","outer","seed","mode"]).acc.transform("first")
    np.testing.assert_allclose(out.acc-baseline,out.fix-out.harm,atol=1e-10)
    if center:
        print(out.query("ds=='KU'").groupby(["mode","arm"])[["F1","run","stairs"]].mean())
    out.to_csv(OUT/("center_people.csv.gz" if center else "people.csv.gz"),index=False)


if __name__=="__main__":
    base.setup()
    assert sys.argv[1:] in ([],["center"])
    run(sys.argv[1:]==["center"])