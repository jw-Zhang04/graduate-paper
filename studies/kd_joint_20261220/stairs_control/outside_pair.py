"""Locked stair decisions on both pockets, for the matched real and reassigned profiles."""
import sys
from outside import windows, DEST, OUT, Student, torch, ce, FOLDS, USE, np, pd
from stair_effects import describe


@torch.inference_mode()
def transfer(source):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = OUT / ("fixed_correspondence" if source == "F" else "correspondence")
    table, x = windows()
    pd.testing.assert_frame_equal(table, pd.read_csv(DEST / "index.csv.gz"))
    stairs = table.y.to_numpy() == 2
    person = table.person.to_numpy()[stairs]
    x = x[stairs]
    net = Student("motion", 5).eval()
    rows = []
    for teacher in USE:
        for h in FOLDS:
            for seed in ce.SEEDS:
                key = f"fold{h}_{seed}"
                path = root / teacher / (key + ".pt")
                state = torch.load(path, map_location="cpu", weights_only=True)
                with np.load(DEST / (key + ".npz")) as prior:
                    baseline = prior[teacher + "_G"][stairs]
                    actual = prior[teacher + "_" + source][stairs]
                for j in range(3):
                    pred = {"G": baseline}
                    for arm in ("real", "shuffle"):
                        model = state[f"{arm}{j}"]
                        if isinstance(model, str):
                            assert model == source
                            pred[arm] = actual
                        else:
                            net.load_state_dict(model)
                            pred[arm] = torch.cat([net(b).argmax(1) for b in x.split(512)]).numpy()
                    for u in range(1, 11):
                        mask = person == u
                        assert mask.sum() == 360
                        rows.append(
                            (
                                teacher,
                                h,
                                seed,
                                j,
                                u,
                                *[100 * (pred[k][mask] == 2).mean() for k in ("G", "real", "shuffle")],
                            )
                        )
            print(source, teacher, h, flush=True)
    frame = pd.DataFrame(rows, columns="teacher h seed draw person G real shuffle".split())
    assert len(frame) == 1440
    frame.to_csv(root / "pockets.csv.gz", index=False)
    results = []
    for teacher, group in frame.groupby("teacher"):
        paired = group.groupby(["person", "seed"])[["G", "real", "shuffle"]].mean()
        for pair in ("real-shuffle", "real-G", "shuffle-G"):
            a, b = pair.split("-")
            d = describe(paired[a] - paired[b], pair=pair, teacher=teacher)
            d["folds_down"] = ((group[a] - group[b]).groupby(group.h).mean() < -1e-9).sum()
            results.append(d)
    table = pd.DataFrame(results)
    table.to_csv(root / "pocket_contrasts.csv", index=False)
    print(
        table[["teacher", "pair", "mean", "low", "high", "up", "down", "folds_down", "seeds_down"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    for condition in sys.argv[1:] or ["O", "F"]:
        assert condition in ("O", "F")
        transfer(condition)
