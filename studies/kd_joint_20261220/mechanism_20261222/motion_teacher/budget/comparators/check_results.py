"""Verify predictions then compare the three controls to the locked five-arm experiment."""
from baselines import HERE, ARMS, STEPS, FOLDS, SEEDS, results, lock, check, pd, np
from extend import read, lock as locked_five, ARMS as FIVE
from report import FIELDS, INDEX, describe
from allocation import tables


def verify(test):
    _,frame = tables("MOT")
    with np.load(HERE/"decisions.npz") as z:
        assert len(z.files)==len(ARMS)*len(STEPS)*4*len(SEEDS)
        for h in FOLDS:
            t = frame[frame.fold==h]
            y = t.y.to_numpy()
            for s in SEEDS:
                ref = test[(test.h==h)&(test.seed==s)].set_index(["arm","step","person"])
                for arm in ARMS:
                    for n in STEPS:
                        pred = z[f"fold{h}_{s}_{arm}_{n}"]
                        assert pred.shape==y.shape and pred.max()<6
                        for u in t.person.unique():
                            use = (t.person==u).to_numpy()
                            cm = np.zeros((6,6),int)
                            np.add.at(cm,(y[use],pred[use]),1)
                            r = ref.loc[arm,n,u]
                            assert cm.sum()==r.n
                            score = (200*np.diag(cm)/(cm.sum(1)+cm.sum(0))).mean()
                            assert abs(score-r.F1)<1e-10 and abs(100*np.trace(cm)/r.n-r.accuracy)<1e-10


def coefficients():
    for part,groups in [("inner",18),("outer",24)]:
        ck = pd.read_csv(HERE/(part+"_checks.csv"),dtype={"held":str})
        assert len(ck)==len(STEPS)*groups and ck.view_error.max()<2e-5
        assert ck.groupby(["held","seed"]).beta.nunique().eq(1).all()
        assert ck[ck.step==1200].delta.abs().max()<1e-7
        diag = ck.filter(like="_gradient")
        assert diag.count().eq(1).all() and diag.max().max()<1e-3
        for n,g in ck.groupby("step"):
            yield dict(split=part,step=n,groups=len(g),beta_mean=g.beta.mean(),beta_min=g.beta.min(),
                       beta_max=g.beta.max(),prefix_mean=g.prefix_mean.mean(),max_abs=g.delta.abs().max(),
                       max_relative=(g.delta/g.prefix_mean).abs().max())


def contrasts(tab,policy):
    pairs = [(a,"CE") for a in ARMS]+[("DKD50","DKD25")]
    for w in ("25","50"):
        for b in ("deepE"+w,"deepP"+w,"LS10"):
            pairs.append(("DKD"+w,b))
        pairs.extend([("deepE"+w,"LS10"),("deepP"+w,"LS10")])
    deltas = {a+"-"+b:tab.loc[a]-tab.loc[b] for a,b in pairs}
    deltas["DKD50-DKD25_minus_E50-E25"] = deltas["DKD50-deepE50"]-deltas["DKD25-deepE25"]
    for pair,diff in deltas.items():
        assert len(diff)==144 and not diff.isna().any().any()
        for metric in ("F1","NLL"):
            yield describe(diff[metric],policy=policy,pair=pair,metric=metric)


def main():
    check()
    pick = pd.concat([locked_five(),lock()])
    test = results("outer")
    assert set(test.split)=={"test"}
    verify(test)
    common = read("outer").query("split=='test'")
    d = pd.concat([common,test],ignore_index=True)
    policies = {str(n):d[d.step==n] for n in STEPS}
    policies["own"] = d.merge(pick.reset_index(),validate="m:1")
    policies["common"] = d.merge(pick.xs("CE",level="arm").reset_index(),validate="m:1")
    old = pd.read_csv(HERE.parent/"levels.csv").set_index(["policy","arm"])
    rows,levels = [],{}
    for policy,frame in policies.items():
        tab = frame.set_index(["arm",*INDEX])[FIELDS].sort_index()
        assert tab.index.is_unique and len(tab)==144*(len(FIVE)+len(ARMS))
        levels[policy] = tab.groupby("arm").mean()
        pd.testing.assert_frame_equal(levels[policy].loc[FIVE],old.loc[policy].loc[FIVE],rtol=0,atol=1e-10)
        rows.extend(contrasts(tab,policy))
    scores = pd.concat(levels,names=["policy"])
    coeff = pd.DataFrame(coefficients())
    stats = pd.DataFrame(rows)
    scores.to_csv(HERE/"levels.csv")
    stats.to_csv(HERE/"contrasts.csv",index=False)
    coeff.to_csv(HERE/"coefficient.csv",index=False)
    print(coeff.round(6).to_string(index=False))
    print(scores.F1.unstack().round(4).to_string())
    print(stats.query("metric=='F1' and policy in ('own','common')")[
        ["policy","pair","mean","low","high","down","folds_down","seeds_down"]].round(4).to_string(index=False))


if __name__=="__main__":
    main()
