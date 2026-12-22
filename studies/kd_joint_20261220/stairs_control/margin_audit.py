"""Independent re-indexing of pockets and exact accounting of the stair decision margin."""
from zipfile import ZipFile

from outside import DATA, DEST, BASE, OUT, USE, ARMS, FOLDS, ce, torch, np, pd, folder, Student
from stair_effects import describe
from model import predict
from cohorts import data

SAVE = OUT / "decisions"
OTHER = [0, 1, 3, 4]


def audit_inputs():
    # Use sensor names, physical file order and complete fixed blocks, independent of outside.windows.
    table = pd.read_csv(DEST / "index.csv.gz")
    arrays = []
    actions = ["walking", "standing", "jogging", "sitting", "biking", "upstairs", "downstairs"]
    mapping = [0, 4, 1, 3, -1, 2, 2]
    with ZipFile(DATA) as arch:
        for person in range(1, 11):
            (filename,) = [a for a in arch.namelist() if a.endswith(f"/DataSet/Participant_{person}.csv")]
            raw = pd.read_csv(arch.open(filename), header=1, low_memory=False)
            assert len(raw) == 63000
            selected = np.full((540 * 2, 100, 3), np.nan, dtype="float32")
            part = table[table.person == person].reset_index(drop=True)
            for y, name in zip(mapping, actions):
                if y < 0:
                    continue
                tag = "upsatirs" if person == 8 and name == "upstairs" else name
                block = raw[raw.iloc[:, -1] == tag]
                assert len(block) == 9000 and np.diff(block.index).min() == np.diff(block.index).max() == 1
                for side, suffix in [("left", ""), ("right", ".1")]:
                    g = part[(part.side == side) & (part.source == name)].sort_values("slot")
                    assert g.y.eq(y).all() and list(g.slot) == list(range(90))
                    selected[g.index] = (
                        block[[a + suffix for a in ("Ax", "Ay", "Az")]].to_numpy().reshape(90, 100, 3)
                    )
            arrays.append(selected)
    x = np.concatenate(arrays)
    assert np.isfinite(x).all() and len(x) == len(table) == 10800
    _, six, _, _ = data("WISDM")
    training = six[:, :, :3].copy()
    complete = np.concatenate([training, x]).reshape(-1, 300)
    _, where, count = np.unique(complete, axis=0, return_inverse=True, return_counts=True)
    internal = where[len(training) :]
    overlap = np.intersect1d(where[: len(training)], internal).size
    cross = table.groupby(internal).person.nunique().gt(1).sum()
    assert overlap == 0 and cross == 0
    print("No exact 2s duplicates across studies or test people", flush=True)
    pd.DataFrame(
        [
            dict(
                train_pool=len(training),
                external=len(x),
                external_stairs=table.y.eq(2).sum(),
                unique_external=len(np.unique(internal)),
                cross_study=overlap,
                cross_person=cross,
            )
        ]
    ).to_csv(SAVE / "overlap.csv", index=False)
    return table, x


def components(z):
    # Shift-invariant decomposition. Second term is the strongest rival relative to the rival mean.
    z = z.astype(float)
    b = z[:, OTHER]
    return z[:, 2] - b.mean(1), b.max(1) - b.mean(1)


def margin(a, b):
    s1, r1 = components(a)
    s0, r0 = components(b)
    p1, p0 = (a.argmax(1) == 2).astype(float), (b.argmax(1) == 2).astype(float)
    assert (p1 == (s1 > r1)).all() and (p0 == (s0 > r0)).all()
    first = (s1 > r0).astype(float)
    second = (s0 > r1).astype(float)
    cred_s = 0.5 * ((first - p0) + (p1 - second))
    cred_r = 0.5 * ((second - p0) + (p1 - first))
    np.testing.assert_array_equal(cred_s + cred_r, p1 - p0)
    return dict(
        stairs=100 * (p1 - p0),
        stair_score=100 * cred_s,
        rival=100 * cred_r,
        delta_margin=(s1 - s0) - (r1 - r0),
        delta_stair=s1 - s0,
        delta_rival=r1 - r0,
        corrected=(p1 > p0).astype(float),
        harmed=(p1 < p0).astype(float),
    )


@torch.inference_mode()
def compute():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    SAVE.mkdir(exist_ok=True)
    table, x = audit_inputs()
    test = pd.read_csv(BASE / "evaluation.csv.gz")
    net = Student("motion", 5).eval()
    rows, checks = [], []
    for h in FOLDS:
        wdf = test[test.fold == h].reset_index(drop=True)
        which = wdf.y.to_numpy() == 2
        take = table.y.to_numpy() == 2
        # A second normalization path in base_ce/model.py, using torch instead of NumPy.
        for seed in ce.SEEDS:
            nm = f"fold{h}_{seed}"
            with np.load(DEST / (nm + ".npz")) as stored:
                for teacher in USE:
                    path = folder(teacher, 50)
                    model = torch.load(path / (nm + ".pt"), weights_only=True, map_location="cpu")
                    val = {}
                    with np.load(path / (nm + ".npz")) as z:
                        within = {k: z[k][which] for k in ARMS}
                    for arm in ARMS:
                        net.load_state_dict(model[arm])
                        val[arm] = torch.cat([predict(net, v) for v in np.array_split(x[take], 8)]).numpy()
                        expected = stored[teacher + "_" + arm][take]
                        n = int((val[arm].argmax(1) != expected).sum())
                        checks.append((teacher, h, seed, arm, len(expected), n))
                    for label, meta, scores in [
                        ("WISDM", wdf[which], within),
                        ("pocket", table[take], val),
                    ]:
                        ids = meta.person.to_numpy()
                        for pair in ("O-G", "F-G", "A-G", "O-A", "O-F"):
                            a, b = pair.split("-")
                            terms = margin(scores[a], scores[b])
                            for u in np.unique(ids):
                                col = ids == u
                                rows.append(
                                    dict(
                                        dataset=label,
                                        teacher=teacher,
                                        h=h,
                                        seed=seed,
                                        person=u,
                                        pair=pair,
                                        **{k: v[col].mean() for k, v in terms.items()},
                                    )
                                )
        print("margin audit", h, flush=True)
    status = pd.DataFrame(checks, columns="teacher h seed arm windows changed".split())
    status.to_csv(SAVE / "replay.csv", index=False)
    print(
        "stair label differences using torch normalization", status.changed.sum(), "/", status.windows.sum()
    )
    frame = pd.DataFrame(rows)
    frame.to_csv(SAVE / "person.csv.gz", index=False)
    summary = []
    for (dataset, teacher, pair), part in frame.groupby(["dataset", "teacher", "pair"]):
        key = ["person", "seed"] if dataset == "pocket" else ["h", "person", "seed"]
        agg = part.groupby(key)[
            ["stairs", "stair_score", "rival", "delta_margin", "delta_stair", "delta_rival"]
        ].mean()
        for field in agg:
            summary.append(describe(agg[field], dataset=dataset, teacher=teacher, pair=pair, metric=field))
    out = pd.DataFrame(summary)
    out.to_csv(SAVE / "account.csv", index=False)
    print(
        out.pivot(index=["dataset", "teacher", "pair"], columns="metric", values="mean")
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    compute()
