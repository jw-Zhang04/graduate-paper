"""Score locked inner choices, aligned references and the two original information paths."""
from scipy.special import log_softmax
from select_steps import BASE, RAW, DEST, CANDIDATES, FOLDS, np, pd, ce
from stair_effects import OUT, INDEX, METRICS, decision, diffs, describe, events
from group_reward import account

PAIRS = (
    "E25-CE",
    "E50-CE",
    "U25-G25",
    "U50-G50",
    "E25-PG25",
    "E50-PG50",
    "G25-CE",
    "G50-CE",
    "PG25-CE",
    "PG50-CE",
    "U25-CE",
    "U50-CE",
)
EVENTS = "fix harm stair_fix stair_harm stair_to_walk stair_to_jog stair_n".split()


def reward(d, q, pred, level, full, shared):
    """At fixed endpoints only. The mean term tracks the reward in the direction of each person group."""
    y, u = d.y.to_numpy(), d.person.to_numpy()
    w = ce.weights(u, y, 5)
    w /= w.sum()
    alpha = level / 100
    e, pg = q[full], q[shared]
    z0, z1 = [pred[f"{name}{level}_train"].astype(float) for name in (shared, full)]
    diff = e - pg
    idx = d.groupby(["person", "y"]).ngroup().to_numpy()
    sums = np.zeros((idx.max() + 1, 5))
    np.add.at(sums, idx, diff)
    mean = (sums / np.bincount(idx)[:, None])[idx]
    between = 2 * alpha * (w @ (mean * (z1 - z0)).sum(1))
    within = 2 * alpha * (w @ ((diff - mean) * (z1 - z0)).sum(1))
    hard = log_softmax(z0, axis=1) - log_softmax(z1, axis=1)
    hard = w @ hard[np.arange(len(y)), y]
    soft = log_softmax(z1 / 2, axis=1) - log_softmax(z0 / 2, axis=1)
    cost = (1 - alpha) * hard - 4 * alpha * (w @ (pg * soft).sum(1))
    gain = 4 * alpha * (w @ (e * soft).sum(1)) - (1 - alpha) * hard
    np.testing.assert_allclose(between + within - cost, gain, atol=1e-11, rtol=0)
    flipped = int(gain > 0 and gain - between < 0)
    if level == 50:
        old = account(y, u, e, pg, z0, z1, q["U"] - q["G"])
        np.testing.assert_allclose(
            old[:7], [between, within, cost, gain, gain - between, flipped, hard], atol=1e-11, rtol=0
        )
    return [between, within, cost, gain, gain - between, flipped, hard]


def collect():
    train = pd.read_csv(BASE / "train.csv.gz")
    test = pd.read_csv(BASE / "evaluation.csv.gz")
    selected = pd.read_csv(DEST / "selected.csv").pivot(index="h", columns="arm", values="step")
    with np.load(OUT / "deep_reference.npz") as ref:
        valid, teacher = ref["valid"], ref["reference"]
    rows, flow, gains = [], [], []
    for h in FOLDS:
        d = train[train.fold != h].reset_index(drop=True)
        sub = test.fold.to_numpy() == h
        table = test[sub].reset_index(drop=True)
        with np.load(DEST / f"targets{h}.npz") as td:
            q = {k: td[k].astype(float) for k in ("G", "U", "E", "PG")}
            for x in q.values():
                x /= x.sum(1, keepdims=True)
        for s in ce.SEEDS:
            name = f"fold{h}_{s}"
            with np.load(RAW / f"{name}.npz") as arch:
                stops = selected.loc[h].to_dict()
                assert [stops[a] for a in CANDIDATES] == list(arch["readouts"])
                for level in (25, 50):
                    for a, b in (("E", "PG"), ("U", "G")):
                        gains.append((h, s, level, a + "-" + b, *reward(d, q, arch, level, a, b)))
                for mode in ("fixed", "chosen"):
                    z = {
                        a: arch[f"{a}_{600 if mode=='fixed' else stops[a]}"].astype(float)
                        for a in CANDIDATES
                    }
                    for u, g in table.groupby("person"):
                        i = g.index
                        y = g.y.to_numpy()
                        for arm, v in z.items():
                            m = decision(v[i], y, teacher[sub][i], valid[sub][i])
                            rows.append((mode, h, u, s, arm, *m))
                        p = {k: v[i].argmax(1) for k, v in z.items()}
                        for pair in PAIRS:
                            a, b = pair.split("-")
                            flow.append((mode, h, u, s, pair, *events(y, p[a], p[b])))
    t = pd.DataFrame(rows, columns=["mode", *INDEX, "arm", *METRICS])
    assert len(t) == 2 * 48 * 6 * len(CANDIDATES) and not t.duplicated(["mode", *INDEX, "arm"]).any()
    t.to_csv(DEST / "people.csv.gz", index=False)
    led = pd.DataFrame(flow, columns=["mode", *INDEX, "pair", *EVENTS])
    led.groupby(["mode", "pair"])[EVENTS].sum().to_csv(DEST / "events.csv")
    gains = pd.DataFrame(
        gains,
        columns="h seed weight pair between within cost gain without_between flipped hard_change".split(),
    )
    gains.to_csv(DEST / "reward.csv", index=False)
    return t, gains


def report(t, gains):
    summary = []
    for mode, g in t.groupby("mode"):
        summary.append(diffs(g, PAIRS, METRICS, mode=mode))
    d = pd.concat(summary, ignore_index=True)
    d.to_csv(DEST / "contrasts.csv", index=False)
    levels = t.groupby(["mode", "arm"])[METRICS].mean()
    levels.to_csv(DEST / "levels.csv")
    print(levels[["F1", "stairs", "walk", "KL"]].round(3).to_string())
    print(
        d.query("metric=='F1'")[["mode", "pair", "mean", "low", "high", "up", "down"]]
        .round(3)
        .to_string(index=False)
    )
    print(
        gains.groupby(["weight", "pair"])[["between", "within", "gain", "flipped", "hard_change"]]
        .mean()
        .round(5)
        .to_string()
    )
    paired = t.set_index([*INDEX, "mode", "arm"]).sort_index()
    shift = paired.xs("chosen", level="mode") - paired.xs("fixed", level="mode")
    checks = []
    for pair in PAIRS[:6]:
        a, b = pair.split("-")
        change = shift.xs(a, level="arm") - shift.xs(b, level="arm")
        checks.append(describe(change.F1, pair=pair))
    pd.DataFrame(checks).to_csv(DEST / "selection_shift.csv", index=False)
    focus = paired.xs("fixed", level="mode")
    counts = []
    for pair in PAIRS[:6]:
        a, b = pair.split("-")
        per = (focus.xs(a, level="arm") - focus.xs(b, level="arm")).groupby("person").mean()
        closer = per.KL < 0
        counts.append(
            dict(
                pair=pair,
                closer=closer.sum(),
                F1_matched_down=(closer & (per.F1_matched < -1e-9)).sum(),
                F1_all_down=(closer & (per.F1 < -1e-9)).sum(),
                people=len(per),
            )
        )
    pd.DataFrame(counts).to_csv(DEST / "alignment.csv", index=False)


if __name__ == "__main__":
    report(*collect())
