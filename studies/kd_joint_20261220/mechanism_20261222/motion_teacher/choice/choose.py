"""Lock one step per method per outer fold from nested validation only."""
import json
from inner import (POINTS, INNER, RECIPES, ARMS, DIR, combinations, FOLDS, SEEDS, pd, np, torch)
from allocation import tables
from quality import metric
from swap import stream_f1


def data(outer=False):
    d,test = tables("MOT")
    rows,audit = [],[]
    root = DIR/("outer" if outer else "inner")
    seeds = SEEDS if outer else INNER
    for held in combinations(FOLDS,1 if outer else 2):
        name = "".join(map(str,held))
        t = d[~d.fold.isin(held)].reset_index(drop=True)
        heldout = test[test.fold.isin(held)].reset_index(drop=True)
        for s in seeds:
            file = root/f"fold{name}_{s}"
            info = json.loads(file.with_suffix(".json").read_text())
            assert tuple(info["held"])==held and info["seed"]==s
            assert len(info["ledger"])==4-len(held)
            for rec in info["ledger"]:
                who = lambda field:set(map(int,rec[field].split()))
                assert who("teacher")==set(t[t.fold!=rec["v"]].person)
                assert who("score")==set(t[t.fold==rec["v"]].person)
                assert who("outer")==set(heldout.person)
            weights = torch.load(file.with_suffix(".pt"),map_location="cpu",weights_only=True)
            with np.load(file.with_suffix(".npz")) as f:
                ids = f["ids"]
                assert len(ids)==600*96 and set(ids[:150*96])==set(range(len(t)))
                quality = {r:stream_f1(t,ids,f[r],len(set(t.person))) for r in RECIPES}
                for n in POINTS:
                    assert max(info[str(n)][r] for r in RECIPES)<2e-7
                    for arm in ARMS:
                        label = f"{arm}_{n}"
                        assert weights[label]["conv.1.num_batches_tracked"].item()==n
                        z = f[label]
                        assert z.shape==(len(heldout),6) and np.isfinite(z).all()
                        for h in held:
                            v = h if outer else next(i for i in held if i!=h)
                            keep = heldout.fold==v
                            for row in metric(heldout[keep],z[keep],h,v,arm):
                                rows.append(dict(**row,seed=s,step=n,split="test" if outer else "validation"))
                        if outer:
                            fit = test[~test.fold.isin(held)]
                            for row in metric(fit,f["fit_"+label],held[0],-1,arm):
                                rows.append(dict(**row,seed=s,step=n,split="fit"))
                audit.append(dict(excluded=name,seed=s,view=info["view_error"],delta=info.get("prefix_delta"),
                                  replay=sum(bool(info[str(n)].get("replay")) for n in POINTS),**quality))
    df = pd.DataFrame(rows)
    assert len(df)==(4*24*6 if outer else 4*18*3)*len(POINTS)*len(ARMS)
    assert not df.duplicated(["h","person","arm","step","seed"]).any()
    pd.DataFrame(audit).to_csv(root/"checks.csv",index=False)
    df.to_csv(root/"scores.csv.gz",index=False)
    return df


def choose(val,save=False):
    assert set(val.split)=={"validation"} and (val.h!=val.v).all()
    assert val.groupby(["h","step","arm"]).person.nunique().eq(18).all()
    def select(a):
        curve = a.groupby(["h","arm","step"],as_index=False)[["F1","NLL"]].mean()
        return curve.sort_values(["F1","NLL","step"],ascending=[False,True,True]).drop_duplicates(
            ["h","arm"]).set_index(["h","arm"]).step.sort_index()
    win = select(val)
    assert len(win)==4*len(ARMS)
    if save:
        val.groupby(["h","arm","step"])[["F1","NLL"]].mean().to_csv(DIR/"validation.csv")
        leave = []
        for v in FOLDS:
            minus = select(val[(val.v!=v)&(val.h!=v)])
            leave.append(pd.DataFrame({"step":minus,"same":minus==win.loc[minus.index],"dropped":v}))
        pd.concat(leave).to_csv(DIR/"stability.csv")
    return win


def locked():
    old = pd.read_csv(DIR/"selected.csv").set_index(["h","arm"]).step.sort_index()
    pd.testing.assert_series_equal(old,choose(pd.read_csv(DIR/"inner/scores.csv.gz",float_precision="round_trip")))
    return old


if __name__=="__main__":
    val = data()
    chosen = choose(val,True)
    if (DIR/"selected.csv").is_file():
        pd.testing.assert_series_equal(locked(),chosen)
    else:
        chosen.to_csv(DIR/"selected.csv")
    print(locked().unstack().to_string())
    print(pd.read_csv(DIR/"inner/checks.csv")[list(RECIPES)].mean().round(3))
