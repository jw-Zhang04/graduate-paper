"""Compare MotionSense teacher recipes without pooling panels, seeds or people."""
from residual import HERE, DEST, np, pd, sys
from allocation import VIEWS, OUT
from score_assignment import INDEX, describe

sys.path.insert(0,str(HERE.parent/"path"))
import readout, observe, score, bridge


def paired():
    measures = ["F1","stairs","stairs_run","NLL","accuracy"]
    baseline = pd.read_csv(VIEWS/"MOT/scores.csv.gz").set_index(["arm",*INDEX]).sort_index()[measures]
    differences = {}
    for tag,folder in [("tree",OUT),("deep",DEST)]:
        g = pd.read_csv(folder/"MOT/scores.csv.gz").groupby(["branch",*INDEX])[measures].mean()
        if tag=="tree":
            np.testing.assert_allclose(g.loc["E"],baseline.loc["syncE"],atol=1e-10)
            np.testing.assert_allclose(g.loc["P"],baseline.loc["syncPG"],atol=1e-10)
        levels = {a:g.loc[a] for a in "EPVRA"}
        levels["CE"] = baseline.loc["CE"]
        for pair in ["E-CE","P-CE","E-P","V-P","R-P","V-R"]:
            a,b = pair.split("-")
            differences[pair,tag] = levels[a]-levels[b]
    rows = []
    for (pair,tag),frame in differences.items():
        assert frame.shape==(24*6,len(measures)) and not frame.isna().any().any()
        for key in measures:
            rows.append(describe(frame[key],pair=pair,recipe=tag,metric=key))
            if tag=="deep":
                diff = frame[key]-differences[pair,"tree"][key]
                rows.append(describe(diff,pair=pair,recipe="deep-tree",metric=key))
    summary = pd.DataFrame(rows)
    summary.to_csv(HERE/"teachers.csv",index=False)
    print(summary.query("metric=='F1'").pivot(index="pair",columns="recipe",values="mean").round(4))


def alignment():
    frame,actions = observe.audit("MOT","original",DEST,HERE)
    frame.to_csv(HERE/"alignment.csv",index=False)
    actions.to_csv(HERE/"trial_actions.csv",index=False)
    rows = []
    for (source,pair),g in frame.groupby(["source","pair"]):
        grouped = g.set_index(INDEX)
        for field in observe.FIELDS:
            rows.append(describe(grouped[field],source=source,pair=pair,metric=field))
    pd.DataFrame(rows).to_csv(HERE/"contrasts.csv",index=False)
    score.main(HERE,[("original",DEST)])


if __name__=="__main__":
    if "path" in sys.argv:
        readout.main(["MOT"],DEST,HERE/"path",HERE)
        bridge.main(DEST,HERE/"path",HERE)
    else:
        paired()
        alignment()
