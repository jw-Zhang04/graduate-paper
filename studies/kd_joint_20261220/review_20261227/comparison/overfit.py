"""Inner subjects only. A training-evaluation gap also includes the change in people and window sets."""
from pathlib import Path
import pandas as pd

c = Path(__file__).resolve().parent
base = pd.concat(
    [
        pd.read_csv(c / path / f"{ds}_candidates.csv")
        for ds in ["KU", "MOT", "WISDM", "AICOS"]
        for path in ["validation", "reference/validation"]
    ],
    ignore_index=True,
)
base = base[base.arm != "LS10"]
locked = pd.concat([pd.read_csv(path) for path in (c / "locks").glob("*_locked.csv")])
locked = locked[locked["mode"] == "tuned"]
key = ["ds", "h", "arm"]
pick = locked.merge(base, on=key + ["config", "steps"], suffixes=["", "_check"], validate="1:1")
assert len(pick) == 16 * 16
pick["gap"] = pick.train_F1 - pick.F1


def pathfit(a):
    t = a.set_index(key + ["steps"])[["train_F1", "F1"]].unstack()
    p = pd.DataFrame(index=t.index)
    for metric, short in [("train_F1", "train"), ("F1", "val")]:
        for step in [300, 450, 600, 1200]:
            p[short + str(step)] = t[metric, step]
        p["delta_" + short] = t[metric, 1200] - t[metric, 600]
    p["up_down"] = (p.delta_train > 1e-8) & (p.delta_val < -1e-8)
    p["val_down_1"] = p.delta_val < -1
    return p


default = pathfit(base[base["rank"] == 0])
same = pathfit(base.merge(pick[key + ["config"]], on=key + ["config"], validate="m:1"))

locked_scores = pick.set_index(key)[["steps", "value", "train_F1", "F1", "gap"]].rename(
    columns={
        "steps": "locked_steps",
        "value": "locked_weight",
        "train_F1": "locked_train",
        "F1": "locked_validation",
        "gap": "locked_gap",
    }
)
out = []
for label, curve in [("default", default), ("selected_strength", same)]:
    z = locked_scores.join(curve, how="inner", validate="1:1")
    z["series"] = label
    z["series_weight"] = (
        z.locked_weight
        if label == "selected_strength"
        else base[base["rank"] == 0].groupby(key).value.first()
    )
    assert len(z) == 16 * 16 and not z.isna().any().any()
    for n in [300, 450, 600, 1200]:
        if label == "selected_strength":
            used = z[z.locked_steps == n]
            assert used.locked_validation.eq(used["val" + str(n)]).all()
            assert used.locked_train.eq(used["train" + str(n)]).all()
    out.append(z)
(c / "results").mkdir(exist_ok=True)
pd.concat(out).to_csv(c / "results/overfit.csv", float_format="%.10g")
print(locked_scores.groupby("arm")[["locked_train", "locked_validation", "locked_gap"]].mean().round(3))
print(
    default.groupby("arm")
    .agg({"delta_train": "mean", "delta_val": "mean", "up_down": "sum", "val_down_1": "sum"})
    .round(3)
)
