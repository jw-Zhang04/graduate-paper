"""Recount the existing OPPORTUNITY pilot by actual adjacent annotation runs."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[1]/"har_policy_20261127/research/round6_policy"
NAMES = ["stand","walk","sit","lie"]


def summarize(g):
    return pd.Series(dict(events=g.event_id.nunique(),people=g.person.nunique(),
        confirmed=100*g.detected.mean(),missed=100*(~g.detected).mean(),
        by_one_second=100*g.confirmation_delay_s.le(1).mean(),
        early=100*g.early_new_confirmation.mean(),
        no_early_confirmed=100*(g.detected & ~g.early_new_confirmation).mean(),
        median_confirmed_seconds=g.confirmation_delay_s.median() if g.detected.any() else np.nan,
        median_target_seconds=g.new_duration_s.median()))


def main():
    truth = pd.read_csv(PILOT/"events.csv").query("eligible").set_index("event_id").sort_index()
    assert len(truth)==805 and truth.index.is_unique
    rows = []
    for i,tag in enumerate(["","_rep2","_rep3"]):
        scores = pd.read_csv(PILOT/("continuous"+tag)/"event_scores.csv")
        for method in ["ce_end","ls_end","kd_end","kd_mode"]:
            g = scores[scores.method==method].set_index("event_id").sort_index()
            cols = ["person","old_label","new_label","onset_index","stop_index"]
            pd.testing.assert_frame_equal(g[cols],truth[cols])
            assert g.detected.equals(g.confirmation_delay_s.notna())
            assert g.loc[g.detected,"confirmation_delay_s"].between(0,5).all()
            rows.append(g.reset_index().assign(rep=i+1))
    x = pd.concat(rows,ignore_index=True)
    x["old"] = x.old_label.map(dict(enumerate(NAMES)))
    x["new"] = x.new_label.map(dict(enumerate(NAMES)))
    x["duration"] = np.where(x.new_duration_s<2,"<2s",">=2s")
    assert x.groupby(["method","event_id"]).size().eq(3).all()
    out = HERE/"results"
    out.mkdir(exist_ok=True)
    for level in ["all","person","duration","one_second"]:
        # The complete-event horizon is shorter for brief actions. Compare a common first second too.
        data = x[x.new_duration_s>=1] if level=="one_second" else x
        fields = ["duration","person"] if level=="one_second" else [] if level=="all" else [level]
        keys = ["method","old","new"]+fields
        t = pd.DataFrame([dict(zip(keys,key),**summarize(g)) for key,g in data.groupby(keys)])
        if level=="one_second":
            t = t[keys+["events","by_one_second"]]
        t.to_csv(out/f"transitions_{level}.csv",index=False)
        if level=="all":
            print(t.query("method=='ce_end'").round(2).to_string(index=False))


if __name__=="__main__":
    main()
