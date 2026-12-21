"""Within the original student, does the encoder intervention survive improved supervision?"""
import sys
import pandas as pd
import numpy as np

from probe import factorial,summarize
from effects import METRICS,OUT,wisdm
from transfer import KEYS


def analyze(ds):
    dest = {"MOT":OUT,"WISDM":wisdm.DEST}[ds]
    scores = pd.concat([pd.read_csv(dest/(name+".csv.gz")) for name in ("scores","routed","recipe")])
    scores = scores.query("width=='base' and stop=='common'")
    s = {arm:t.set_index(KEYS)[METRICS].sort_index() for arm,t in scores.groupby("arm")}
    assert all(t.index.equals(s["CE"].index) for t in s.values())
    scores.groupby(["view","arm"])[METRICS].mean().to_csv(dest/"recipes.csv")
    effects = {"LS10-CE":s["LS10"]-s["CE"]}
    for src in ("","S"):
        for w in ("25","50"):
            hh,he,eh,ee = [s[src+a+w] for a in ("H","HE","EH","E")]
            diff = factorial(hh,he,eh,ee)
            diff.update({"HE-EE":he-ee,"HE-HH":he-hh,"EH-HH":eh-hh})
            for ref in ("CE","LS10","D25"):
                for name,level in [("HH",hh),("HE",he),("EE",ee)]:
                    diff[name+"-"+ref] = level-s[ref]
            for name,val in diff.items():
                effects[src+w+"_"+name] = val
    for part in ("HE-EE","encoder","head","interaction","diagonal"):
        for w in ("25","50"):
            effects["sync"+w+"_"+part] = effects["S"+w+"_"+part]-effects[w+"_"+part]
        for src in ("","S"):
            effects[src+"weight_"+part] = effects[src+"50_"+part]-effects[src+"25_"+part]
        triple = effects["sync50_"+part]-effects["sync25_"+part]
        np.testing.assert_allclose(triple,effects["Sweight_"+part]-effects["weight_"+part],atol=1e-10)
        effects["sync_x_weight_"+part] = triple
    summarize(effects,dest/"recipe_effects.csv")


if __name__=="__main__":
    analyze(sys.argv[1])
