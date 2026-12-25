"""Post-hoc input diagnosis. Do not use for model selection."""
import sys
from validate import OUT, RUN, CACHE, inputs, torch, Student, base, np, pd, group, forward, score
from source_fit import SEEDS


@torch.inference_mode()
def main(center):
    root = RUN/"center" if center else RUN
    prefix = "center_" if center else ""
    _,_,ev,x = inputs(CACHE)
    net = Student("motion",5).eval().cuda()
    steps = pd.read_csv(OUT/"steps.csv").set_index(["policy","outer","arm"]).selected
    ref = pd.read_csv(OUT/(prefix+"people.csv.gz")).query("mode=='selected' and policy=='WM' and arm in ['LS10','P6']")
    ref = ref[ref.ds.isin(["KU","MOT","WISDM"])].copy()
    ref["person"] = ref.person.astype(int)
    rows = []
    for h in range(4):
        folds = "".join(str(i) for i in range(4) if i!=h)
        for ds in ["KU","WISDM","MOT"]:
            mask = ((ev.ds==ds)&((ev.h==h)|(ds=="KU"))).to_numpy()
            meta = group(ev[mask])
            people,g,y,counts = meta
            a = x[mask]
            mu = a.mean(2,keepdim=True)
            share = (mu.square().mean((1,2))/a.square().mean((1,2))).numpy()
            assert share.max()<=1+1e-6
            all_x = [a]
            if ds!="KU":
                b = a-mu
                scale = b.square().mean((1,2),keepdim=True).sqrt()
                assert scale.min()>0
                all_x.append(b/scale)
            batch = torch.cat(all_x).cuda()
            for seed in SEEDS:
                states = torch.load(root/f"WM_{folds}_{seed}.pt",weights_only=True)
                for arm in ("LS10","P6"):
                    step = steps.loc["WM",h,arm]
                    pred = forward(net,batch,states[step][arm])
                    for j,z in enumerate(np.split(pred,len(all_x))):
                        r = score(meta,z)
                        if j==0:
                            q = ref[(ref.ds==ds)&(ref.outer==h)&(ref.seed==seed)&(ref.arm==arm)]
                            np.testing.assert_allclose(r.F1,q.set_index("person").loc[r.person,"F1"],atol=1e-8)
                        p = z.argmax(1)
                        r["mean_energy_pct"] = 100*np.bincount(g,share)/counts.sum(1)
                        r["predict_run_pct"] = 100*np.bincount(g,p==1)/counts.sum(1)
                        r["static_to_run_pct"] = 100*np.bincount(g,(p==1)&np.isin(y,[2,3]))/counts[:,2:4].sum(1)
                        r["true_run_pct"] = 100*counts[:,1]/counts.sum(1)
                        rows.append(r.assign(arm=arm,outer=h,seed=seed,centered=j))
    r = pd.concat(rows)
    tab = r.groupby(["ds","arm","centered"])[["mean_energy_pct","true_run_pct","predict_run_pct","static_to_run_pct","F1"]].mean()
    print(tab.round(3).to_string())
    tab.to_csv(OUT/(prefix+"input_check.csv"))


if __name__=="__main__":
    base.setup()
    assert sys.argv[1:] in ([],["center"])
    main(sys.argv[1:]==["center"])