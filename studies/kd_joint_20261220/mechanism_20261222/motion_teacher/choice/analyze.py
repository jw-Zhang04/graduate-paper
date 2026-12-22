"""Score all fixed budgets and the two validation-only choices."""
from choose import locked, data, DIR, POINTS, ARMS, RECIPES, SEEDS, pd, np, FOLDS
from score_assignment import INDEX, describe

FIELDS = ["F1","NLL","accuracy","stairs","stairs_run","stairs_walk","walk"]


def selected(test,win):
    order = ["arm",*INDEX]
    results = {str(n):test[test.step==n].set_index(order)[FIELDS] for n in POINTS}
    for name,stops in [("own",win),("common",win.xs("CE",level="arm"))]:
        result = test.merge(stops.reset_index(),validate="m:1")
        results[name] = result.set_index(order)[FIELDS]
    for key,x in results.items():
        assert x.index.is_unique and len(x)==24*len(SEEDS)*len(ARMS)
        pd.testing.assert_index_equal(x.index.sort_values(),results["150"].index.sort_values())
    pd.testing.assert_frame_equal(results["own"].loc["CE"].sort_index(),results["common"].loc["CE"].sort_index())
    return {k:v.sort_index() for k,v in results.items()}


def contrasts(all_scores):
    diffs = {}
    def report(tab,policy,teacher,weight,pair):
        assert tab.shape==(144,len(FIELDS)) and not tab.isna().any().any()
        for field in FIELDS[:5]:
            yield describe(tab[field],policy=policy,teacher=teacher,weight=weight,pair=pair,metric=field)
    for rule,g in all_scores.items():
        for r in RECIPES:
            for w in ("25","50"):
                e,p,c = g.loc[r+"E"+w],g.loc[r+"P"+w],g.loc["CE"]
                for pair,x in [("E-CE",e-c),("P-CE",p-c),("E-P",e-p)]:
                    diffs[rule,r,w,pair] = x
                    yield from report(x,rule,r,w,pair)
    for (rule,r,w,pair),x in diffs.items():
        if r=="deep":
            yield from report(x-diffs[rule,"tree",w,pair],rule,"deep-tree",w,pair)
        if w=="50":
            yield from report(x-diffs[rule,r,"25",pair],rule,r,"50-25",pair)
        if rule=="own":
            yield from report(x-diffs["common",r,w,pair],"own-common",r,w,pair)


def main():
    win = locked()
    d = data(True)
    ck = pd.read_csv(DIR/"outer/checks.csv")
    assert len(ck)==24 and ck.replay.sum()==12
    raw = d[d.split=="test"]
    grid = selected(raw,win)
    levels = pd.concat({key:v.groupby("arm").mean() for key,v in grid.items()},names=["policy"])
    levels.to_csv(DIR/"levels.csv")
    pd.concat(grid,names=["policy"]).to_csv(DIR/"paired.csv.gz")
    stats = pd.DataFrame(contrasts(grid))
    stats.to_csv(DIR/"contrasts.csv",index=False)
    gaps = d.groupby(["split","arm","step"])[FIELDS].mean()
    gaps.to_csv(DIR/"curves.csv")
    diff = gaps.xs(600,level="step")-gaps.xs(300,level="step")
    diff.to_csv(DIR/"later.csv")
    same = pd.read_csv(DIR/"stability.csv").groupby("arm").same.sum()
    print(win.unstack().to_string())
    print("retained out of twelve",same.to_dict())
    print(stats.query("metric=='F1' and policy=='own'").pivot(
        index=["teacher","weight"],columns="pair",values="mean").round(4).to_string())
    print(diff.F1.unstack(0).round(4).to_string())


if __name__=="__main__":
    main()
