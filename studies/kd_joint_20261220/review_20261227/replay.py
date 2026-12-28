"""Optional CPU replay from local signals and trusted local model code. No training or extraction."""
import sys
from zipfile import ZipFile
import numpy as np
import torch

from check_cloud import ZIP, ROOT, FOLDS, arrays, file, runs

sys.path.insert(0, str(ROOT / "journal_20261226/matched_cnn"))
import matched as base


def restore(archive, key):
    return torch.load(file(archive, key), weights_only=True, map_location="cpu")


def model(ck, d, mag, fit, n, axes):
    assert ck["axis"] == axes
    net = base.Net(axes)
    net.load_state_dict(ck["state"], strict=True)
    assert net.conv[1].num_batches_tracked.item() == n
    weights = base.weights(d.loc[fit])
    amp = np.log(mag[fit]).astype(float)
    mu = np.average(amp, axis=0, weights=weights)
    sd = np.sqrt(np.average((amp - mu) ** 2, axis=0, weights=weights))
    np.testing.assert_allclose(ck["mu"], mu, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(ck["sd"], sd, atol=1e-6, rtol=1e-6)
    return net


def run(archive):
    students, teachers = [], []
    current = None
    for ds, stage, seed, i, omit in runs():
        if current != ds:
            current = ds
            d, x, ev = base.dataset(ds, "body")
            norm, mag = base.signals(x)
            raw = torch.cat([base.expanded(v) for v in norm], 1)
        tag = f"{ds}_{seed}_{i}"
        path = f"results/{stage}/{tag}"
        train = ~d.fold.isin(omit).values
        ix = ev[~train[ev]]
        assert set(d.loc[train, "person"]).isdisjoint(d.iloc[ix].person)
        ids = d.index[train].to_numpy()
        rng = np.random.default_rng([239, seed, i])
        route = np.concatenate([rng.permutation(ids) for _ in range((600 * 96 - 1) // len(ids) + 1)])[
            : 600 * 96
        ]
        fs = d.fold.values[route]
        with arrays(archive, path) as meta:
            for col in ("person", "row", "y", "fold"):
                np.testing.assert_array_equal(meta[col], d.iloc[ix][col])
            np.testing.assert_array_equal(meta["train_row"], d.row.values[route])
            np.testing.assert_array_equal(meta["train_fold"], fs)
            if stage == "inner":
                caches = {6: meta["q6"]}
            else:
                with arrays(archive, "teachers/" + tag) as t:
                    caches = {3: t["q3"], 6: t["q6"]}
                    for col in ("person", "row", "y"):
                        np.testing.assert_array_equal(d[col].values[route], t[col])
        pts = [
            k[len(ZIP.stem) + 1 :]
            for k in archive.namelist()
            if k.startswith(ZIP.stem + "/" + path + "_") and k.endswith(".pt")
        ]
        assert len(pts) == (20 if stage == "outer" else 16)
        for pt in pts:
            states = restore(archive, pt)
            assert set(states) == {"s300", "s450", "s600"}
            with arrays(archive, pt[:-3]) as logits:
                for step, ck in states.items():
                    net = model(ck, d, mag, train, int(step[1:]), 3)
                    assert sum(v.numel() for v in net.parameters()) == 6860
                    amp = torch.as_tensor((np.log(mag[ix]) - ck["mu"]) / ck["sd"], dtype=torch.float32)
                    pred = base.predict(net, raw[ix], amp)
                    truth = logits[step]
                    students.append(abs(pred - truth).max())
                    np.testing.assert_array_equal(pred.argmax(1), truth.argmax(1))
        # Consume initialization and dropout draws at their positions in the paired training stream.
        torch.manual_seed(101 * seed + i)
        base.Net(6)
        wave = []
        for batch in route.reshape(-1, 96):
            state = torch.get_rng_state()
            acc = base.augment(norm[0][batch])
            torch.set_rng_state(state)
            gyr = base.augment(norm[1][batch])
            wave.append(torch.cat([base.expanded(acc), base.expanded(gyr)], 1))
            torch.nn.functional.dropout(torch.ones(96, 64), 0.15)
        aug = torch.cat(wave)
        del wave
        for axes, truth in caches.items():
            pred = np.zeros_like(truth)
            for target in np.unique(fs):
                mask = fs == target
                fit = train & (d.fold.values != target)
                if stage == "inner":
                    key = f"results/reference/{ds}_{int(d.fold[fit].iat[0])}.pt"
                else:
                    pair = FOLDS.index(tuple(sorted([target, i])))
                    key = f"teachers/T_{ds}_{seed}_{pair}_{axes}.pt"
                ck = restore(archive, key)
                net = model(ck, d, mag, fit, 600, axes)
                amp = torch.tensor((np.log(mag[route[mask]]) - ck["mu"]) / ck["sd"], dtype=torch.float32)
                z = base.predict(net, aug[mask], amp)
                q = np.sqrt(torch.tensor(z).softmax(1).numpy().astype(float).clip(1e-9))
                pred[mask] = q / q.sum(1, keepdims=True)
            teachers.append(abs(pred - truth).max())
            np.testing.assert_array_equal(pred.argmax(1), truth.argmax(1))
        del aug
        print(tag, len(students), len(teachers), max(students), max(teachers), flush=True)
    assert len(students) == 1536 and len(teachers) == 44
    assert max(students) < 1e-4 and max(teachers) < 2e-5


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with ZipFile(ZIP) as archive:
        run(archive)
