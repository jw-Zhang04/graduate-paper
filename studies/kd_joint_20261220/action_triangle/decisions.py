"""Decision statistics on the original windows, with a separate merged-label control."""
from common import np, pd, ROOT, RESULT, DS, SEEDS, FOLDS, classes, frames, original, reference, sys

sys.path.insert(0, str(ROOT / "stairs_control"))
from stair_effects import describe, INDEX
from scipy.stats import rankdata
from scipy.special import logsumexp

NAMES = ("walk", "run", "stairs", "stand", "sit")
EDGES = dict(
    WS=(0, 2),
    SW=(2, 0),
    SR=(2, 1),
    WR=(0, 1),
    RS=(1, 2),
    RW=(1, 0),
    SS=(2, 2),
    RR=(1, 1),
    WW=(0, 0),
    stand_sit=(3, 4),
    sit_stand=(4, 3),
)
FACTORS = ("PG", "S", "N", "E")
BASIC = ("WS", "SW", "gap", "WS_AUC", "SR", "RR", "WR", "RS", "SR_AUC")


def rank_probability(s, positive, negative):
    # Probability a random positive window outranks a random negative, half credit for ties.
    p, n = s[positive], s[negative]
    total = rankdata(np.r_[p, n])[: len(p)].sum()
    return 100 * (total - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


def grouped(z, mapping, merge=False):
    op = (lambda v: logsumexp(v, axis=1)) if merge else (lambda v: v.max(1))
    return np.stack([op(z[:, mapping == i]) for i in range(5)], 1)


def measures(y, z, mapping, merge=False):
    a = mapping[y]
    g = grouped(z, mapping, merge)
    p = g.argmax(1) if merge else mapping[z.argmax(1)]
    ws, sr = g[:, 2] - g[:, 0], g[:, 1] - g[:, 2]
    w, r, s = a == 0, a == 1, a == 2
    vals = {k: 100 * (p[a == x] == b).mean() for k, (x, b) in EDGES.items()}
    vals.update(
        gap=vals["WS"] - vals["SW"],
        WS_AUC=rank_probability(ws, s, w),
        SR_AUC=rank_probability(sr, r, s),
        WS_distance=ws[s].mean() - ws[w].mean(),
        SR_distance=sr[r].mean() - sr[s].mean(),
        W_at_WS=ws[w].mean(),
        S_at_WS=ws[s].mean(),
        S_at_SR=sr[s].mean(),
        R_at_SR=sr[r].mean(),
        SR_margin=(g[s, 1] - g[s][:, [0, 2, 3, 4]].max(1)).mean(),
        WR_margin=(g[w, 1] - g[w][:, [0, 2, 3, 4]].max(1)).mean(),
        RR_margin=(g[r, 1] - g[r][:, [0, 2, 3, 4]].max(1)).mean(),
    )
    if len(mapping) == 6:
        for i, c in enumerate(("D", "U")):
            vals[c + "R"] = 100 * (p[y == i] == 1).mean()
            vals[c + "W"] = 100 * (p[y == i] == 0).mean()
            if not merge:
                vals["W" + c] = 100 * (z[w].argmax(1) == i).mean()
    return vals


def flow(y, z0, z1, ref, mapping):
    old, new = mapping[z0.argmax(1)], mapping[z1.argmax(1)]
    valid = np.isfinite(ref).all(1)
    tp = mapping[ref.argmax(1)]
    a = mapping[y]
    rows = []
    for key, mask in [("stairs", a == 2), ("run", a == 1), ("walk", a == 0)]:
        inc = mask & (old != 1) & (new == 1)
        dec = mask & (old == 1) & (new != 1)
        line = dict(
            activity=key,
            n=mask.sum(),
            added=inc.sum(),
            removed=dec.sum(),
            gained_true=(inc & (old == a)).sum(),
            returned_true=(dec & (new == a)).sum(),
        )
        for i, tag in enumerate(NAMES):
            line["from_" + tag] = (inc & (old == i)).sum()
            line["to_" + tag] = (dec & (new == i)).sum()
            line["ref_add_" + tag] = (inc & valid & (tp == i)).sum()
            line["ref_remove_" + tag] = (dec & valid & (tp == i)).sum()
        line["ref_add_missing"] = (inc & ~valid).sum()
        line["ref_remove_missing"] = (dec & ~valid).sum()
        assert line["added"] - line["removed"] == (new[mask] == 1).sum() - (old[mask] == 1).sum()
        rows.append(line)
    return rows


def collect(ds, extra):
    _, d = frames(ds)
    mapping = classes(ds)
    rows, events = [], []
    for teacher in ("tree", "deep") if ds == "WISDM" else ("tree",):
        ref = reference(ds, d, teacher)
        for h in FOLDS:
            sub = d.fold.to_numpy() == h
            t = d.loc[sub].reset_index(drop=True)
            q = ref[sub]
            for seed in SEEDS:
                arms = original(ds, h, seed, teacher)
                if extra:
                    with np.load(RESULT / "fit" / ds / f"fold{h}_{seed}.npz") as raw:
                        for a in ("S", "N"):
                            arms[a] = raw[teacher + "_" + a]
                        if ds != "WISDM":
                            arms.update(sumCE=arms["CE"])
                            arms.update({a: raw[a] for a in ("half", "merged", "both")})
                for u, g in t.groupby("person"):
                    i = g.index
                    info = dict(ds=ds, teacher=teacher, h=h, seed=seed, person=u)
                    y = g.y.to_numpy()
                    for a, z in arms.items():
                        merge = a in ("sumCE", "half", "merged", "both")
                        rows.append(dict(**info, arm=a, **measures(y, z[i], mapping, merge)))
                    for a, b in [("E", "PG"), ("U", "G")]:
                        for row in flow(y, arms[b][i], arms[a][i], q[i], mapping):
                            events.append(dict(**info, pair=a + "-" + b, **row))
    return pd.DataFrame(rows), pd.DataFrame(events)


def verify(d, flow_table):
    # Match original rates and interventions before making further comparisons.
    path = ROOT / "action_review/results"
    old = (
        pd.read_csv(path / "mistakes.csv")
        .query("source=='common' and arm=='CE'")
        .set_index(["ds", "activity", "pred"])
    )
    oldchanges = pd.read_csv(path / "common_changes.csv").set_index(["ds", "activity", "pred", "pair"])
    for (ds, teacher), part in d.groupby(["ds", "teacher"]):
        table = part.groupby("arm").mean(numeric_only=True)
        for key, (x, y) in EDGES.items():
            if x == y:
                continue
            index = (ds, NAMES[x], NAMES[y])
            assert abs(table.loc["CE", key] - old.loc[index, "error"]) < 1e-9
            if teacher == "tree":
                for a, b in [("E", "PG"), ("U", "G")]:
                    expected = oldchanges.loc[(*index, a + "2-" + b + "2"), "mean"]
                    assert abs(table.loc[a, key] - table.loc[b, key] - expected) < 1e-9
        for a, b in [("E", "PG"), ("U", "G")]:
            f = flow_table.query("ds==@ds and teacher==@teacher and activity=='stairs'")
            f = f[f.pair == a + "-" + b]
            assert len(f) == part.person.nunique() * len(SEEDS)
            assert (
                abs(((f.added - f.removed) * 100 / f.n).mean() - (table.loc[a, "SR"] - table.loc[b, "SR"]))
                < 1e-9
            )


def contrasts(df, extra):
    rows = []
    for (ds, teacher), t in df.groupby(["ds", "teacher"]):
        a = {k: v.set_index(INDEX).sort_index().select_dtypes("number") for k, v in t.groupby("arm")}

        def record(key, frame, metrics):
            for col in metrics:
                x = frame[col]
                if x.notna().all():
                    rows.append(describe(x, ds=ds, teacher=teacher, pair=key, metric=col))

        record("CE", a["CE"], BASIC)
        for x in ("E", "PG"):
            change = a[x] - a["CE"]
            change["walk_stairs_recall"] = (change.WW + change.SS) / 2
            record(x + "-CE", change, ("WW", "SS", "WS", "SW", "SR", "walk_stairs_recall"))
        for x, y in [("E", "PG"), ("U", "G")]:
            delta = a[x] - a[y]
            record(x + "-" + y, delta, delta.columns)
        if extra:
            if ds != "WISDM":
                for x, y in [
                    ("sumCE", "CE"),
                    ("half", "sumCE"),
                    ("merged", "sumCE"),
                    ("both", "merged"),
                    ("both", "half"),
                    ("both", "sumCE"),
                ]:
                    record(x + "-" + y, a[x] - a[y], ("WS", "SW", "gap", "WS_AUC"))
            s, n = a["S"] - a["PG"], a["N"] - a["PG"]
            mix = a["E"] - a["PG"] - s - n
            np.testing.assert_allclose((s + mix / 2 + n + mix / 2).SR, (a["E"] - a["PG"]).SR, atol=1e-10)
            for name, frame in [
                ("S-PG", s),
                ("N-PG", n),
                ("E-N", a["E"] - a["N"]),
                ("E-S", a["E"] - a["S"]),
                ("interaction", mix),
                ("stair_source", s + mix / 2),
                ("other_source", n + mix / 2),
                ("S-N", s - n),
            ]:
                record(name, frame, ("SR", "RR", "WR", "SR_AUC"))
    return pd.DataFrame(rows)


def main(extra):
    rows, ev = zip(*(collect(ds, extra) for ds in DS))
    d, f = pd.concat(rows), pd.concat(ev)
    ix = ["ds", "teacher", "arm"]
    assert not d.duplicated(ix + INDEX).any()
    verify(d, f)
    levels = d.groupby(ix).mean(numeric_only=True).drop(columns=INDEX)
    print(levels[list(BASIC)].round(3).to_string())
    df = contrasts(d, extra)
    print(
        df.query("metric=='SR'")[["ds", "teacher", "pair", "mean", "low", "high", "up", "down", "same"]]
        .round(3)
        .to_string(index=False)
    )
    if extra:
        d.to_csv(RESULT / "people.csv.gz", index=False)
        f.to_csv(RESULT / "changes.csv.gz", index=False)
        f.groupby(["ds", "teacher", "activity", "pair"]).sum(numeric_only=True).drop(columns=INDEX).to_csv(
            RESULT / "changes.csv"
        )
        levels.to_csv(RESULT / "levels.csv")
        df.to_csv(RESULT / "contrasts.csv", index=False)


if __name__ == "__main__":
    main("--archive" not in sys.argv)
