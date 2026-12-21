"""Replay all new weights and independently recount the two target interactions."""
import numpy as np
import pandas as pd
import torch
from train_views import OUT, FIRST, ce, pools
from model import load


def main():
    torch.set_num_threads(1)
    d, raw = pools.build("MOT",verify=True)
    d["eval"] = False
    x, label, people, fold, _, _ = ce.worker_args(d,raw,{})
    scores = pd.read_csv(OUT/"scores.csv.gz")
    fits = pd.read_csv(OUT/"training.csv").set_index(["fold","seed","arm"],verify_integrity=True)
    expected = scores.groupby(["view","fold","seed","arm"])[["F1","NLL"]].mean()
    steps = pd.read_csv(FIRST/"stops.csv",index_col="fold").CE
    extra = d.groupby(["person","y","trial"]).score.transform("any")
    counts = []
    for h in range(4):
        keep = fold==h
        tests = {"index":d.score.to_numpy()[keep],"other":~extra.to_numpy()[keep]}
        for seed in ce.SEEDS:
            path = OUT/f"fold{h}_{seed}"
            saved = {}
            for name in ["predictions","loss","means","joint"]:
                with np.load(path/(name+".npz")) as a:
                    saved.update({k:a[k] for k in a.files})
            assert len(saved)==30 and len(list(path.glob("*.pt")))==28
            for arm,z in saved.items():
                old = arm in ("6_raw_E","6_raw_H")
                file = FIRST/arm[-1]/f"{steps[h]}_fold{h}_{seed}.pt" if old else path/(arm+".pt")
                net,meta = load(file)
                if not old:
                    assert meta["condition"]==arm
                assert (meta["held"],meta["seed"],meta["step"])==([h],seed,steps[h])
                assert set(meta["people"])==set(people[~keep]) and meta["n"]==(~keep).sum()
                with torch.no_grad():
                    actual = net(torch.from_numpy(x[keep])).numpy()
                np.testing.assert_array_equal(actual,z)
                for v,take in tests.items():
                    result = ce.train.by_person(actual[take],label[keep][take],people[keep][take])
                    np.testing.assert_allclose(result,expected.loc[(v,h,seed,arm)].to_numpy(),atol=1e-9,rtol=0)
            for name in ("3","6","J1_25","J1_50","J2_25"):
                for suffix in (("_E","_H") if name in ("3","6") else ("",)):
                    cols = ["p_true","entropy","top_correct","tv_raw"]
                    a,b = [fits.loc[(h,seed,name+"_"+v+suffix),cols] for v in ("same","shift")]
                    np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
            counts.append((h,seed,28,len(saved),int(keep.sum())))
        print("exact replay",h,flush=True)
    contrasts = pd.read_csv(OUT/"contrasts.csv").query("metric=='F1'").set_index(["view","contrast"])
    for view,sub in scores.groupby("view"):
        pivot = sub.groupby(["person","arm"]).F1.mean().unstack()
        def cost(a):
            return pivot[a+"_E"]-pivot[a+"_H"]
        checks = {
            "l_E-H.bxc":(cost("T1_50")+cost("6_raw")-cost("T1_25")-cost("T2_25"))/2,
            "v_raw.axc":(cost("6_raw")+cost("6_same")-cost("3_raw")-cost("3_same"))/2,
            "J2_weight_x_same-raw":pivot["6_same_E"]-pivot["6_raw_E"]-pivot["J2_25_same"]+pivot["T2_25_E"]}
        for name,values in checks.items():
            np.testing.assert_allclose(values.mean(),contrasts.at[(view,name),"mean"],atol=1e-10)
    pd.DataFrame(counts,columns="fold seed new_models replayed_models held_windows".split()).to_csv(
        OUT/"verified.csv",index=False)


if __name__=="__main__":
    main()
