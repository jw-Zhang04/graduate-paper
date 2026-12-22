"""Compare fixed lengths and nested choices, with paired person and seed resampling."""
from extend import HERE, OLD, FOLDS, ARMS, LATE, POINTS, SEEDS, read, lock, select, pd, np
from score_assignment import INDEX, describe
from allocation import tables

FIELDS = ["F1","NLL","accuracy","stairs","stairs_run","stairs_walk","walk"]
PAIRS = [("deep"+a+w,"CE") for a in "EP" for w in ("25","50")]
PAIRS += [("deepE"+w,"deepP"+w) for w in ("25","50")]
PAIRS += [("deep"+a+"50","deep"+a+"25") for a in "EP"]


def audit(part):
    root = HERE/part
    checks = pd.read_csv(root/"checks.csv",dtype={"held":str})
    live = checks[checks.step>600]
    cells = 24 if part=="outer" else 18
    assert len(checks)==2*cells+1 and (live.changed<=600*96).all()
    assert not live.duplicated(["held","step","seed"]).any()
    assert live.column_error.max()<2e-7 and live.view_error.max()<2e-5
    return live.assign(split=part)


def decisions(test):
    _,frame = tables("MOT")
    for h in FOLDS:
        people = frame[frame.fold==h]
        truth = people.y.to_numpy()
        for seed in SEEDS:
            ref = test[(test.h==h)&(test.seed==seed)].set_index(["arm","step","person"])
            with np.load(HERE/"outer/decisions.npz") as f:
                for n in LATE:
                    for a in ARMS:
                        p = f[f"fold{h}_{seed}_{a}_{n}"]
                        assert p.shape==truth.shape and p.max()<6
                        for u in people.person.unique():
                            keep = (people.person==u).to_numpy()
                            cm = np.zeros((6,6),int)
                            np.add.at(cm,(truth[keep],p[keep]),1)
                            r = ref.loc[a,n,u]
                            assert r.n==cm.sum()
                            f1 = (200*np.diag(cm)/(cm.sum(0)+cm.sum(1))).mean()
                            assert abs(r.F1-f1)<1e-10 and abs(r.accuracy-100*np.trace(cm)/r.n)<1e-10


def policies(test,old,win):
    keys = ["arm",*INDEX]
    def ordered(data):
        tab = data.set_index(keys)[FIELDS].sort_index()
        assert tab.index.is_unique and len(tab)==24*6*len(ARMS)
        return tab
    grid = {str(n):ordered(test[test.step==n]) for n in (*POINTS,*LATE)}
    for k,pick in [("old_",old),("",win)]:
        for name,steps in [("own",pick),("common",pick.xs("CE",level="arm"))]:
            grid[k+name] = ordered(test.merge(steps.reset_index(),validate="m:1"))
        pd.testing.assert_frame_equal(grid[k+"own"].loc["CE"],grid[k+"common"].loc["CE"])
    for g in grid.values():
        pd.testing.assert_index_equal(g.index,grid["600"].index)
    return grid


def stats(grid):
    def report(x,policy,pair):
        assert len(x)==144 and x.index.is_unique
        for field in ("F1","NLL"):
            yield describe(x[field],policy=policy,pair=pair,metric=field)
    for key,tab in grid.items():
        for a,b in PAIRS:
            yield from report(tab.loc[a]-tab.loc[b],key,a+"-"+b)
    for x,y in [("1200","600"),("900","600"),("own","old_own"),("common","old_common"),("own","common")]:
        changes = grid[x]-grid[y]
        for a in ARMS:
            yield from report(changes.loc[a],x+"-"+y,a)
        for a,b in PAIRS:
            yield from report(changes.loc[a]-changes.loc[b],x+"-"+y,a+"-"+b)


def main():
    win = lock()
    val = read("inner")
    old = select(val[val.step<=600])
    stability = []
    for v in FOLDS:
        subs = select(val[(val.v!=v)&(val.h!=v)])
        stability.append(pd.DataFrame({"dropped":v,"step":subs,"same":subs==win.loc[subs.index]}))
    pd.concat(stability).to_csv(HERE/"stability.csv")
    d = read("outer")
    test = d[d.split=="test"]
    decisions(test)
    checks = pd.concat([audit("inner"),audit("outer")])
    print(checks.groupby(["split","step"]).agg({"TV_mean":"mean","TV_max":"max","column_error":"max","view_error":"max"}))
    grid = policies(test,old,win)
    levels = pd.concat({k:v.groupby("arm").mean() for k,v in grid.items()},names=["policy"])
    previous = pd.read_csv(OLD/"levels.csv").set_index(["policy","arm"])
    for rule in ("own","common"):
        pd.testing.assert_frame_equal(levels.loc["old_"+rule],previous.loc[rule].loc[sorted(ARMS)],atol=1e-10,rtol=0)
    levels.to_csv(HERE/"levels.csv")
    curves = d.groupby(["split","arm","step"])[FIELDS].mean()
    curves.to_csv(HERE/"curves.csv")
    out = pd.DataFrame(stats(grid))
    out.to_csv(HERE/"contrasts.csv",index=False)
    print(levels.F1.unstack().round(4).to_string())
    print(out.query("metric=='F1' and policy=='own'").round(4).to_string(index=False))
    print((curves.xs(1200,level="step")-curves.xs(600,level="step"))[["F1","NLL"]].round(4))


if __name__=="__main__":
    main()
