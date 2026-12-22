"""Post hoc link between the parameter intervention and the fixed-logit diagnostic."""
from pin import DIR
from readout import RESULT, INDEX, contrasts, tables, FOLDS, SEEDS, np, pd, offset, combine
from score import examine, predictions, OUT, KEYS
from observe import DIR as TRIAL


def main(root=OUT,results=RESULT,refs=TRIAL):
    data,test = tables("MOT")
    complete = pd.read_csv(refs/"score_rows.csv")
    cols = [*KEYS,"mode","F1","first","last","average","residual"]
    rows = []
    with np.load(refs/"MOT.npz") as f,np.load(TRIAL/"control_refs.npz") as hard:
        for h in FOLDS:
            trial = data[(data.fold==h)&(data.view!="other")]
            dev = offset(trial,f,"original",h,True,6,1)
            held = test[test.fold==h]
            use = (held.person!=1).to_numpy()
            held = held[use].reset_index(drop=True)
            for seed in SEEDS:
                key = f"fold{h}_{seed}"
                scale = pd.read_csv(root/"MOT"/(key+".csv"))
                base,rs = predictions(root,"MOT",key)
                with np.load(results/"MOT"/(key+".npz")) as fitted:
                    for mode in ("encoder","head"):
                        z = {"P":base["P"][use].astype(float)}
                        z.update({a:fitted[mode+"_"+a][use].astype(float) for a in ("V","E",*rs)})
                        for name,arms in (("V",rs),("E",["P"])):
                            b = combine(dev,scale,name=="V")
                            for arm in arms:
                                meta = dict(version=mode,pair="V-R" if name=="V" else "E-P",h=h,seed=seed,arm=arm)
                                _,values,_ = examine(held,z[arm],z[name],b,hard[key],meta)
                                rows.extend(values)
    full = complete.query("version=='original'")[cols].assign(version="full")
    raw = pd.concat([full,pd.DataFrame(rows)[cols]])
    x = raw.groupby([*KEYS,"mode"]).mean()
    scores = x.xs("matched",level="mode").copy()
    scores["beyond_uniform"] = x.xs("difference",level="mode").average
    scores["omit"] = x.xs("omit",level="mode").average
    scores = scores.reset_index().rename(columns={"version":"mode"}).assign(panel="MOT")
    assert len(scores)==2*3*23*6
    by = ["mode","pair",*INDEX]
    old = pd.read_csv(results/"test.csv").query("panel=='MOT' and person!=1 and pair in ['V-R','E-P']")
    np.testing.assert_allclose(scores.set_index(by).F1.sort_index(),old.set_index(by).F1.sort_index(),atol=1e-10)
    np.testing.assert_allclose(scores.residual+scores.average,scores.F1,atol=1e-10)
    summary = pd.DataFrame(contrasts(scores,INDEX))
    scores.to_csv(results/"bridge.csv",index=False)
    summary.to_csv(results/"bridge_summary.csv",index=False)
    print(summary.pivot(index=["pair","comparison"],columns="metric",values="mean").round(4).to_string())


if __name__=="__main__":
    main()
