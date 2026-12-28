"""Choose each protocol's pooled winner using only inner, person-held-out validation scores."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FAIR = HERE.parents[1] / "journal_20261226/fair_kd"
sys.path.insert(0, str(FAIR))
from score import LABELS, manifest

POOLS = {
    "Math64": ["P2", "Signal", "Residual", "Shared", "Pair", "Cone"],
    "Base64": ["KD", "Temp1", "DKD", "DIST", "BT", "Mass"],
    "Low64": ["Low", "Temp1", "DKD", "DIST", "BT", "Mass"],
}


def choose(ds):
    frames = []
    for prefix in ["reference/validation", "validation"]:
        df = pd.read_csv(HERE / prefix / f"{ds}_candidates.csv")
        frames.append(df[df.arm != "LS10"])
    data = pd.concat(frames, ignore_index=True)
    assert not data.duplicated(["h", "config", "steps"]).any() and set(data.ds) == {ds}
    selected = []
    for h, t in data.groupby("h"):
        for group, methods in POOLS.items():
            q = t[t.arm.isin(methods)].copy()
            assert len(q) == 64 and q.arm.nunique() == 6
            q["method_order"] = q.arm.map(methods.index)
            ranked = q.sort_values(
                ["F1", "steps", "method_order", "rank"], ascending=[False, True, True, True]
            )
            best = ranked.iloc[0]
            other = ranked[ranked.arm != best.arm].iloc[0]
            selected.append(
                dict(
                    ds=ds,
                    h=h,
                    pool=group,
                    arm=best.arm,
                    config=best.config,
                    steps=best.steps,
                    validation=best.F1,
                    next_arm=other.arm,
                    gap=best.F1 - other.F1,
                )
            )
    assert len(selected) == 12
    return pd.DataFrame(selected)


if __name__ == "__main__":
    chosen = pd.concat([choose(ds) for ds in LABELS], ignore_index=True)
    chosen.to_csv(HERE / "locks" / "pools.csv", index=False)
    print(chosen.groupby(["pool", "arm"]).size())
