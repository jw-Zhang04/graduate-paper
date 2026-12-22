"""No fitting. Evaluate the frozen WISDM endpoints on two simultaneous pocket recordings per person."""
from zipfile import ZipFile
from student import HERE, BASE, OUT, ce, FOLDS, Student, np, pd, torch
from run_stairs import USE, ARMS, folder
from stair_effects import describe, FIELDS, measurements, PAIRS

DATA = HERE.parents[2] / "data/imu_intake/Shoaib_Koyel_dd3dac5.zip"
DEST = OUT / "pockets"
LABEL = {"walking": 0, "jogging": 1, "upstairs": 2, "downstairs": 2, "sitting": 3, "standing": 4}


def windows():
    rows, signals = [], []
    with ZipFile(DATA) as z:
        prefix = next(p for p in z.namelist() if p.endswith("/Raw Datasets/DataSet/"))
        note = z.read(prefix + "Readme.txt").decode("latin-1")
        assert "50 samples per second" in note
        for person in range(1, 11):
            name = prefix + f"Participant_{person}.csv"
            with z.open(name) as stream:
                header = stream.readline().decode("ascii").strip().split(",")
                fields = stream.readline().decode("ascii").strip().split(",")
            assert header[0].lower() == "left_pocket" and header[14].lower() == "right_pocket"
            assert fields[1:4] == fields[15:18] == ["Ax", "Ay", "Az"]
            data = pd.read_csv(z.open(name), skiprows=2, header=None, usecols=[1, 2, 3, 15, 16, 17, 69])
            labels = data[69].str.strip().str.lower()
            if person == 8:
                # The sole upstairs block in file 8 is spelled upsatirs throughout.
                assert labels.eq("upsatirs").sum() == 9000 and not labels.eq("upstairs").any()
                labels = labels.replace({"upsatirs": "upstairs"})
            assert set(labels) == set(LABEL) | {"biking"} and len(data) == 63000
            for _, part in data.groupby(labels.ne(labels.shift()).cumsum()):
                label = labels.iloc[part.index[0]]
                if label == "biking":
                    continue
                assert len(part) == 9000
                for side, cols in (("left", [1, 2, 3]), ("right", [15, 16, 17])):
                    raw = part[cols].to_numpy(dtype="float32").reshape(-1, 100, 3)
                    signals.append(raw)
                    rows.extend((person, side, label, LABEL[label], i) for i in range(len(raw)))
    d = pd.DataFrame(rows, columns="person side source y slot".split())
    x = np.concatenate(signals)
    assert x.shape == (10800, 100, 3) and np.isfinite(x).all()
    assert len(d.drop_duplicates()) == len(d) and d.groupby(["person", "side"]).size().eq(540).all()
    assert d.groupby(["person", "side", "y"]).ngroups == 100
    return d, torch.from_numpy(ce.worker_args(d.assign(fold=0, **{"eval": False}), x, {})[0])


@torch.inference_mode()
def collect():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    DEST.mkdir(exist_ok=True, parents=True)
    table, x = windows()
    table.to_csv(DEST / "index.csv.gz", index=False)
    net = Student("motion", 5).eval()

    def predict(state):
        net.load_state_dict(state, strict=True)
        return torch.cat([net(b).argmax(1) for b in x.split(512)]).numpy().astype("uint8")

    rows = []
    for h in FOLDS:
        for s in ce.SEEDS:
            name = f"fold{h}_{s}"
            baseline = torch.load(BASE / name / "CE.pt", weights_only=True, map_location="cpu")
            assert baseline["held"] == [h] and baseline["step"] == 600 and baseline["seed"] == s
            pred = {"CE": predict(baseline["state"])}
            for teacher in USE:
                state = torch.load(
                    folder(teacher, 50) / (name + ".pt"), weights_only=True, map_location="cpu"
                )
                pred.update({teacher + "_" + a: predict(state[a]) for a in ARMS})
                for (u, side), g in table.groupby(["person", "side"]):
                    for arm in (*ARMS, "CE"):
                        v = pred[arm if arm == "CE" else teacher + "_" + arm][g.index]
                        rows.append((teacher, h, s, u, side, arm, *measurements(g.y.to_numpy(), v)))
            np.savez_compressed(DEST / (name + ".npz"), **pred)
        print("locked WISDM fold", h, flush=True)
    return pd.DataFrame(rows, columns=["teacher", "h", "seed", "person", "side", "arm", *FIELDS])


def report(t):
    assert len(t) == 2 * 4 * 6 * 10 * 2 * 6
    t.to_csv(DEST / "details.csv.gz", index=False)
    level = t.groupby(["teacher", "arm"])[FIELDS].mean()
    level.to_csv(DEST / "levels.csv")
    print(level[["F1", "stairs", "stairs_walk", "stairs_jog"]].round(3).to_string())
    rows = []
    for teacher, g in t.groupby("teacher"):
        m = g.set_index(["person", "seed", "side", "h", "arm"])[FIELDS].sort_index()
        for pair in PAIRS:
            a, b = pair.split("-")
            d = m.xs(a, level="arm") - m.xs(b, level="arm")
            # First average the two pockets and four trained folds, leaving 10 participants x 6 seeds.
            x = d.groupby(["person", "seed"]).mean()
            for field in ["F1", "stairs", "stairs_walk", "stairs_jog"]:
                info = describe(x[field], teacher=teacher, pair=pair, metric=field)
                folds = d[field].groupby("h").mean()
                info.update(folds_down=(folds < -1e-9).sum(), folds_up=(folds > 1e-9).sum())
                rows.append(info)
    res = pd.DataFrame(rows)
    res.to_csv(DEST / "contrasts.csv", index=False)
    print(
        res.query("metric=='stairs'")[
            ["teacher", "pair", "mean", "low", "high", "up", "down", "folds_down", "seeds_down"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    report(collect())
