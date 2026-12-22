"""Post-hoc audit of saved synchronous E vs PG predictions. No refitting."""
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
AICOS = ROOT / "independent_20261222/results"
VIEWS = ROOT / "reviewer_20261222/views/results"
SEEDS = [9101, 9102, 9103, 9201, 9202, 9203]
KEY = ["h", "seed"]
EPS = 1e-9


def score(panel, test, folder, prefix):
    rows = []
    k = test.y.nunique()
    assert test.groupby("person").fold.nunique().eq(1).all()
    for h, held in test.groupby("fold"):
        for seed in SEEDS:
            with np.load(folder / f"fold{h}_{seed}.npz") as f:
                # AICOS appends training rows after the held-out rows.
                e, pg, ce = [f[a][:len(held)].argmax(1) for a in (prefix+"E", prefix+"PG", "CE")]
            for person, ix in held.groupby("person").indices.items():
                y = held.y.to_numpy()[ix]

                def f1(pred):
                    cm = np.bincount(k*y + pred[ix], minlength=k*k).reshape(k, k)
                    return (200 * cm.diagonal() / (cm.sum(0) + cm.sum(1))).mean()

                good, old = e[ix] == y, pg[ix] == y
                rows.append((panel, h, seed, person, len(ix), f1(ce), f1(e), f1(pg),
                             (good & ~old).sum(), (~good & old).sum()))
    d = pd.DataFrame(rows, columns="panel h seed person windows CE E PG fixed harmed".split())
    d["delta"] = d.E - d.PG
    d["net"] = d.fixed - d.harmed
    assert d.windows.sum() == len(test) * len(SEEDS)
    return d


def compare(panel):
    if panel == "AICOS":
        test = pd.read_csv(AICOS / "evaluation.csv")
        d = score(panel, test, AICOS / "paired", "")
        obj = pd.read_csv(AICOS / "response.csv")
        changes = pd.read_csv(AICOS / "changes.csv").query("pair == 'E-PG'").groupby(KEY).sum(numeric_only=True)
        ref = pd.read_csv(AICOS / "people.csv").query("pair == 'E-PG' and step == '600'")
    else:
        name = "WISDM" if panel == "deep" else panel
        test = pd.read_csv(ROOT / "selection/results" / name / "evaluation.csv.gz")
        d = score(panel, test, VIEWS / panel, "sync")
        obj = pd.read_csv(VIEWS / panel / "objectives.csv").query("view == 'sync'")
        changes = pd.read_csv(VIEWS / panel / "changes.csv").query("pair == 'syncE-syncPG'")
        changes = changes.rename(columns={"n": "windows"}).set_index(KEY)
        ref = pd.read_csv(VIEWS / panel / "people.csv").query("pair == 'syncE-syncPG'")

    u = d.groupby("person").delta.mean()
    np.testing.assert_allclose(u, ref.set_index("person").F1.sort_index(), atol=EPS, rtol=0)
    cells = d.groupby(KEY).agg(people=("person", "size"), windows=("windows", "sum"),
                               delta=("delta", "mean"), fixed=("fixed", "sum"), harmed=("harmed", "sum"))
    cols = ["windows", "fixed", "harmed"]
    pd.testing.assert_frame_equal(cells[cols], changes.sort_index()[cols], check_dtype=False)
    c = cells.join(obj.set_index(KEY)[["B", "W", "C", "gain", "no_B", "flip"]], validate="1:1")
    assert len(c) == len(obj) == 24 and c.notna().all().all()
    np.testing.assert_allclose(c.gain, c.B + c.W - c.C, atol=EPS, rtol=0)
    np.testing.assert_allclose(c.no_B, c.W - c.C, atol=EPS, rtol=0)
    flip = (c.gain > 0) & (c.no_B < 0)
    assert flip.eq(c.flip).all()
    c.insert(0, "panel", panel)
    c["net"] = c.fixed - c.harmed
    c["both_down_flip"] = flip & (c.delta < -EPS) & (c.net < 0)
    c["both_up_flip"] = flip & (c.delta > EPS) & (c.net > 0)
    worst = u.nsmallest(2)
    summary = dict(panel=panel, people=len(u), windows=len(test), decisions=c.windows.sum(),
                   delta=u.mean(), people_down=(u < -EPS).sum(), omitted=" ".join(map(str, worst.index)),
                   without_two=u.drop(worst.index).mean(), cells=len(c), flips=flip.sum(),
                   F1_down=(c.delta < -EPS).sum(), net_down=(c.net < 0).sum(),
                   both_down_flip=c.both_down_flip.sum(), both_up_flip=c.both_up_flip.sum(),
                   fixed=c.fixed.sum(), harmed=c.harmed.sum(), net=c.net.sum())
    if panel == "AICOS":
        devices(test, d)
    return c.reset_index(), summary


def devices(test, d):
    with ZipFile(ROOT.parents[1] / "data/AICOS-HAR_24304932_leg.zip") as z:
        ids = pd.read_csv(z.open("AICOS-HAR/metadata.csv")).AcquisitionID
    assert ids.is_unique and test.name.isin(ids).all()
    names = ids.str.split("/").str[-1].str.rsplit("_", n=1).str[0].drop_duplicates()
    wrist = names.str.fullmatch(r"W\d+")
    print("metadata rows, non-W names, W names:", len(ids), (~wrist).sum(), wrist.sum())
    train = pd.read_csv(AICOS / "train.csv")
    for tab in (test, train):
        tab["device"] = tab.name.str.split("/").str[-1].str.removesuffix("_Leg")
        tab["model"] = tab.device.str.replace(r"-\d+$", "", regex=True)
    test["seen"] = False
    for h, held in test.groupby("fold"):
        fit = train[train.fold != h]
        assert set(fit.person).isdisjoint(held.person)
        seen = held.device.isin(fit.device)
        assert seen.equals(held.model.isin(fit.model))
        test.loc[held.index, "seen"] = seen
    assert test.groupby("person").seen.nunique().eq(1).all()
    print("device names, models, person-device pairs:", test.device.nunique(), test.model.nunique(),
          test.groupby(["person", "device"]).ngroups)
    counts = test.groupby(["person", "device"]).size().reset_index(name="n")
    counts["detail"] = counts.device + "=" + counts.n.astype(str)
    u = test.groupby("person").agg(h=("fold", "first"), seen=("seen", "first"),
                                   devices=("device", "nunique"), models=("model", "nunique"))
    u["device_windows"] = counts.groupby("person").detail.agg(" | ".join)
    u = u.join(d.groupby("person").agg({**dict.fromkeys(["windows", "CE", "E", "PG", "delta"], "mean"),
                                       **dict.fromkeys(["fixed", "harmed", "net"], "sum")}))
    u["windows"] = u.windows.astype(int)
    u["accuracy_delta"] = 100 * u.net / (u.windows * len(SEEDS))
    u.to_csv(OUT / "aicos_people.csv", float_format="%.9f")
    seen = u[u.seen]
    groups = []
    for name, g in [("all", u), ("unseen", u[~u.seen]), ("seen", seen),
                    ("seen_single", seen[seen.devices == 1]), ("seen_multiple", seen[seen.devices > 1])]:
        seeds = d[d.person.isin(g.index)].groupby("seed").delta.mean()
        groups.append(dict(group=name, people=len(g), windows=g.windows.sum(), windows_per_person=g.windows.mean(),
                           CE=g.CE.mean(), delta=g.delta.mean(), median=g.delta.median(),
                           people_down=(g.delta < -EPS).sum(), seeds_down=(seeds < -EPS).sum(),
                           accuracy_delta=g.accuracy_delta.mean(), fixed=g.fixed.sum(), harmed=g.harmed.sum(),
                           net=g.net.sum(), net_people_down=(g.net < 0).sum(),
                           net_share=g.net.sum()/u.net.sum(), delta_share=g.delta.sum()/u.delta.sum()))
    pd.DataFrame(groups).to_csv(OUT / "aicos_groups.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    rows, summary = zip(*(compare(p) for p in ("KU", "MOT", "WISDM", "deep", "AICOS")))
    pd.concat(rows).to_csv(OUT / "paired_cells.csv", index=False, float_format="%.12f")
    pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False, float_format="%.9f")
