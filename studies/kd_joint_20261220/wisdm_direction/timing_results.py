"""Read the prespecified timing contrasts. Held-out intervals reuse the original paired draws."""
from direction_results import DEST,KEY,summarize
import numpy as np
import pandas as pd


def compare(t):
    def arm(a):
        return t.xs(a[0]+"_to_"+a[1],level="arm")
    for a in "PM":
        late = arm("G"+a)-arm("GG")
        early = arm(a+"G")-arm("GG")
        keep = arm(a+a)-arm(a+"G")
        both = arm(a+a)-arm("GG")
        np.testing.assert_allclose(early+keep,both,atol=1e-10)
        for name,d in (("late",late),("early",early),("keep",keep),("both",both),("interaction",keep-late)):
            yield a+"_"+name,d
    for name,a,b in (("late","GP","GM"),("early","PG","MG"),("both","PP","MM")):
        yield "P-M_"+name,arm(a)-arm(b)
    # Compare paired contrasts directly instead of inferring differences from separate intervals.
    yield "P-M_late_minus_early",(arm("GP")-arm("GM"))-(arm("PG")-arm("MG"))


if __name__=="__main__":
    f = pd.read_csv(DEST/"timing_people.csv.gz")
    fields = ["CE","F1","margin","response","walk_jog","jog_recall","stairs_jog"]
    f.groupby(["side","step","arm"])[fields].mean().to_csv(DEST/"timing_levels.csv")
    values = f.set_index(KEY+["side","arm","step"])[fields]
    rows,intervals = [],[]
    for name,delta in compare(values):
        train = delta.xs("train",level="side").groupby(["h","seed","step"]).mean()
        for step,v in train.groupby("step"):
            assert len(v)==24
            rows.append([name,step,*v.mean(),(v.CE<0).sum(),(v.F1<0).sum()])
        test = delta.xs(("test",600),level=("side","step")).drop(columns="response")
        for row in summarize("WISDM",test.reset_index().assign(ds="WISDM")):
            x = test[row["metric"]]
            intervals.append(dict(pair=name,**row,folds_up=(x.groupby("h").mean()>0).sum(),
                                  seeds_up=(x.groupby("seed").mean()>0).sum()))
    out = pd.DataFrame(rows,columns=["pair","step",*fields,"CE_down","F1_down"])
    out.to_csv(DEST/"timing_train.csv",index=False)
    stats = pd.DataFrame(intervals)
    base = stats[stats.pair=="P-M_both"].set_index("metric")
    orig = pd.read_csv(DEST/"contrasts.csv").set_index("metric")
    jog = pd.read_csv(DEST/"jog_contrasts.csv").query("pair=='Plus_G-Minus_G'").set_index("metric")
    for k,expected in [("F1",orig.loc["F1_Plus_G-Minus_G"]),("walk_jog",jog.loc["walk"]),
                       ("stairs_jog",jog.loc["stairs"]),("jog_recall",jog.loc["jog"])]:
        cols = ["mean","low","high","up","down"]
        np.testing.assert_allclose(base.loc[k,cols].astype(float),expected[cols].astype(float),atol=1e-8,rtol=0)
    stats.to_csv(DEST/"timing_test.csv",index=False)
    print(out.loc[out.pair.str.startswith("P_"),["pair","step","CE","CE_down","F1","response"]].round(6).to_string(index=False))
    print(stats[stats.pair.str.startswith("P-M")].round(5).to_string(index=False))
