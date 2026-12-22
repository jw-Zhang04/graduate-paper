"""Two additional targets on the original MotionSense streams; replay both controls."""
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import sys

HERE = Path(__file__).resolve().parent
M = HERE.parent
sys.path.insert(0, str(M / "factorial"))
from complete import (
    SEEDS,
    MOT,
    OUT,
    setup,
    batches,
    streams,
    solve,
    steps,
    appearances,
    quarter,
    loss,
    response,
    torch,
    np,
    pd,
)
from strength.support import cells, ARCHIVE
from train_pairs import projection
from scipy.special import log_softmax


def load_targets():
    original = {}
    selected = {(p, h, s) for p in ("MOT", "strong") for h in range(4) for s in SEEDS}
    for p, h, s, ids, e, _ in cells(selected):
        original[p, h, s] = (ids, e)
    assert set(original) == selected
    return original


def mix(conf, ratio, y):
    ij = np.arange(len(y)), y
    other = ratio.astype(float)
    other[ij] = 0
    other /= other.sum(1, keepdims=True)
    q = (other * (1.0 - conf[ij].astype(float))[:, None]).astype("float32")
    q[ij] = conf[ij]
    assert q.min() > 0 and abs(q.sum(1, dtype=float) - 1).max() < 2e-7
    np.testing.assert_array_equal(q[ij], conf[ij])
    recovered = q.astype(float)
    recovered[ij] = 0
    err = np.max(abs(recovered / recovered.sum(1, keepdims=True) - other))
    assert err < 1e-7
    return q, float(err)


def train(temp, projected):
    start = perf_counter()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    source = load_targets()
    path = (MOT / "choice/outer").relative_to(M.parents[2])
    run(
        [
            "tar",
            "-xf",
            str(ARCHIVE / "mechanism_motion_teacher_slim.tar.zst"),
            "-C",
            temp,
            "--strip-components=6",
            (path / "*.npz").as_posix(),
        ],
        check=True,
    )
    dest = HERE / ("projected" if projected else "results")
    dest.mkdir(exist_ok=True)
    budget = pd.read_csv(MOT / "choice/selected.csv").query("arm=='CE'").set_index("h").step
    assert budget.sort_index().tolist() == [450, 600, 450, 600]
    print("sources ready", round(perf_counter() - start, 1), flush=True)
    for h, train, test, raw, query in batches("MOT"):
        assert train.person.nunique() == 18 and test.person.nunique() == 6
        for s in SEEDS:
            ids, tree = source["MOT", h, s]
            ids2, deep = source["strong", h, s]
            np.testing.assert_array_equal(ids, ids2)
            name = f"fold{h}_{s}.npz"
            with np.load(Path(temp) / name) as f:
                newer = f["ids"], f["tree"], f["deep"]
            for regime in ["original", "25", "50"]:
                n = steps("MOT", h) if regime == "original" else int(budget[h])
                if regime == "50" and h == 1:
                    assert n == steps("MOT", h)
                    continue
                file = dest / f"{regime}_{name}"
                if file.exists():
                    with np.load(file) as done:
                        assert set(done.files) == {"TD", "DT", "audit"}
                    continue
                alpha = 0.25 if regime == "25" else 0.50
                batch, t, d = (ids, tree, deep) if regime == "original" else (a[: 96 * n] for a in newer)
                schedule = streams(raw, h, s, n, 6)
                np.testing.assert_array_equal(schedule[1][0].flatten().cpu().numpy(), batch)
                frame, g, w = appearances(train, batch)
                y = frame.y.to_numpy()
                td, e1 = mix(t, d, y)
                dt, e2 = mix(d, t, y)
                q = {"TT": t, "DD": d, "TD": td, "DT": dt}
                gaps = {}
                if projected:
                    pt, gaps["TD"] = projection(frame, td, w)
                    pd_target, gaps["DT"] = projection(frame, dt, w)
                    q = {"pTD": pt, "pDT": pd_target, "TD": td, "DT": dt}
                verify = h == 0 and s == SEEDS[0]
                _, z, seen, check = solve(
                    raw,
                    train,
                    query,
                    h,
                    s,
                    n,
                    q,
                    verify,
                    presentations=schedule,
                    criterion=quarter if regime == "25" else loss,
                )
                if projected:
                    with np.load(HERE / "results" / file.name) as prev:
                        for label in ("TD", "DT"):
                            np.testing.assert_array_equal(z[label], prev[label])
                    parts = response(q, seen, frame, g, w, alpha, pairs=(("TD", "pTD"), ("DT", "pDT")))
                    audit = dict(
                        h=h,
                        seed=s,
                        step=n,
                        regime=regime,
                        alpha=alpha,
                        replay=True,
                        projection_error=max(gaps.values()),
                        parts=parts,
                        **check,
                    )
                    np.savez_compressed(file, TD=z["pTD"], DT=z["pDT"], audit=json.dumps(audit))
                    continue
                for label, panel in [("TT", "MOT"), ("DD", "strong")]:
                    with np.load(OUT / panel / regime / name) as prev:
                        np.testing.assert_array_equal(z[label], prev["E"])
                stats = {}
                for arm, logit in seen.items():
                    stats[arm] = dict(
                        acc=float(100 * np.average(logit.argmax(1) == y, weights=w)),
                        nll=float(
                            -np.average(
                                log_softmax(logit.astype(float), 1)[np.arange(len(y)), y], weights=w
                            )
                        ),
                    )
                parts = response(
                    q,
                    seen,
                    frame,
                    g,
                    w,
                    alpha,
                    pairs=(("DT", "TT"), ("DD", "TD"), ("TD", "TT"), ("DD", "DT")),
                )
                audit = dict(
                    h=h,
                    seed=s,
                    step=n,
                    regime=regime,
                    alpha=alpha,
                    ratio_error=max(e1, e2),
                    replay=True,
                    train=stats,
                    parts=parts,
                    **check,
                )
                np.savez_compressed(file, TD=z["TD"], DT=z["DT"], audit=json.dumps(audit))
            print(h, s, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    setup()
    with TemporaryDirectory() as temp, torch.cuda.stream(torch.cuda.Stream()):
        train(temp, "--project" in sys.argv)
    torch.cuda.synchronize()
