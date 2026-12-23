"""Separate changes of confidence from rival identity on the MotionSense training stream."""
import numpy as np
import pandas as pd
from sources import HERE, appearances, base, ce, data, labels
from allocation import tables
from ceiling import at_ceiling

OUT = HERE / "sources"


def main():
    train, _ = tables("MOT")
    ref = pd.read_csv(OUT / "MOT_energy.csv").set_index(["h", "seed", "control", "bit"])
    rows = []
    for (_, h, seed), (ids, e) in data("MOT").items():
        t = train[train.fold != h].reset_index(drop=True)
        frame, _, _ = appearances(t, ids)
        k = e.shape[1]
        y = frame.y.to_numpy()
        ix = np.arange(len(y)), y
        w = ce.weights(t.person.values, t.y.values, k)[ids].reshape(base.steps("MOT", h), -1)
        w = (w / w.sum(1, keepdims=True)).ravel()
        swaps, q, _ = labels(e, frame, w, seed, h)
        q = q.astype("float32").astype(float)
        peak = at_ceiling(e, y)
        for ctrl, b in swaps.items():
            delta = q - b
            energy = w * (delta**2).sum(1)
            confidence = w * delta[ix] ** 2 * k / (k - 1)
            remainder = delta + delta[ix][:, None] / (k - 1)
            remainder[ix] = 0
            np.testing.assert_allclose(energy, confidence + w * (remainder**2).sum(1), atol=2e-8, rtol=1e-6)
            for bit, mask in [(1, y == 2), (2, y < 2), (4, y == 3), (8, y >= 4)]:
                val = energy[mask].sum()
                np.testing.assert_allclose(
                    val / energy.sum(), ref.loc[(h, seed, ctrl, bit), "fraction"], atol=1e-9
                )
                weight = w[mask]
                rows.append(
                    (
                        h,
                        seed,
                        ctrl,
                        bit,
                        np.average(peak[mask], weights=weight),
                        np.average((e.argmax(1) == y)[mask], weights=weight),
                        np.sqrt(np.average((q[ix][mask] - (0.9 + 0.1 / k)) ** 2, weights=weight)),
                        val / energy.sum(),
                        confidence[mask].sum() / val,
                    )
                )
    tab = pd.DataFrame(
        rows, columns="h seed control bit ceiling recall true_sd fraction confidence_share".split()
    )
    assert len(tab) == len(ref) == 288
    tab.to_csv(OUT / "spread.csv", index=False)
    print(tab.groupby("bit").mean(numeric_only=True).round(5).to_string())


if __name__ == "__main__":
    main()
