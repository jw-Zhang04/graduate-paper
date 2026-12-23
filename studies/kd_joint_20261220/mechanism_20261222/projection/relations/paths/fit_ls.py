"""Matched LS10 control for the frozen-feature readout. Check original logits before scoring."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
import pandas as pd

from fit_paths import HERE, P, SEEDS, torch, base, batches, streams, solve, predict, probe
from panel_records import save_panel


def run(ds):
    out, log = {}, []
    with TemporaryDirectory() as tmp, np.load(P / f"{ds}.npz") as main:
        for h, t, held, x, test, _ in batches(ds, Path(tmp)):
            assert set(t.person).isdisjoint(held.person)
            n = 600 if ds == "AICOS" else base.steps(ds, h)
            k = t.y.nunique()
            for seed in SEEDS:
                stem = f"fold{h}_{seed}_"
                sched = streams(x, h, seed, n, k)
                y = t.y.values[sched[1][0].cpu().numpy().ravel()]
                ls = (0.9 * np.eye(k)[y] + 0.1 / k).astype("float32")
                mid = {}
                end, z, _, _ = solve(
                    x,
                    t,
                    test,
                    h,
                    seed,
                    n,
                    {"L": ls},
                    presentations=sched,
                    criterion=base.soft_ce,
                    midpoint=mid,
                )
                np.testing.assert_array_equal(z["L"][: len(held)], main[stem + "LS10"])
                diag = base.monitor(t, held, x, test, mid["L"], end["L"])
                net = base.Student("motion", k).cuda()
                net.load_state_dict(end["L"])
                net.head = torch.nn.Identity()
                out[stem + "L_probe"], err = probe(
                    predict(net, x.cuda()), predict(net, test[: len(held)]), t, k
                )
                log.append(dict(panel=ds, h=h, seed=seed, arm="L", n=n, probe_grad=err, **diag))
            print(ds, h, "LS10 matched", flush=True)
    assert len(out) == 24
    np.savez_compressed(HERE / f"{ds}_ls.npz", **out)
    save_panel(HERE / "ls.csv", pd.DataFrame(log))


if __name__ == "__main__":
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in sys.argv[1:] or ["KU", "MOT", "WISDM", "AICOS"]:
            assert ds in base.TREE
            run(ds)
    torch.cuda.synchronize()
