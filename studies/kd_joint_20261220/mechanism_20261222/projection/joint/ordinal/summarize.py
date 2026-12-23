"""Order-only supplement to the prespecified joint versus P2 comparison."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from report import read, save, KEYS, INDEX, contrasts

if __name__ == "__main__":
    log, data = read(HERE, ["O"])
    base = pd.read_csv(HERE.parent / "training.csv").set_index(KEYS).loc[log.index]
    np.testing.assert_allclose(log[["kl_j", "kl_p2"]], base[["kl_j", "kl_p2"]], atol=1e-9, rtol=0)
    previous = pd.read_csv(HERE.parent / "people.csv.gz")
    data = pd.concat([data, previous[previous.arm == "J"]], ignore_index=True)
    wide = data.pivot(index=INDEX, columns="arm", values="F1")
    np.testing.assert_allclose(wide.P2 - wide.J, (wide.P2 - wide.O) + (wide.O - wide.J))
    pairs = ["O-J", "P2-O", "O-LS10"]
    effects = pd.concat([contrasts(data, "F1", pairs)] + [
        contrasts(data, metric, pairs[:2]) for metric in ("accuracy", "fixed", "harmed", "NLL")])
    save(HERE, data, effects)
    geo = log.groupby(level=0)[["order_cost", "spacing_cost", "kl_j", "kl_o", "kl_p2"]].mean()
    geo["order_pct"] = 100 * geo.order_cost / (geo.kl_p2 - geo.kl_j)
    geo["reversal_pct"] = (100 * log.reversed_pairs / log.distinct_pairs).groupby(level=0).mean()
    geo[["groups", "groups_violated"]] = log.groupby(level=0)[["groups", "groups_violated"]].sum()
    geo.to_csv(HERE / "geometry.csv")
    print(geo.round(6).to_string())
