"""Rebuild the original aligned training windows and acceleration-only evaluation inputs."""
from pathlib import Path
import sys

from check_plan import ROOT, LABELS, read, np, pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "mechanism_20261222/projection/boundary/selection"))
from inner_fit import data, ce, torch, base, projected, teacher_parts
from model import Student, augment


def inputs(cache=None):
    t, e = read("train"), read("evaluation")
    if cache is not None and cache.exists():
        with np.load(cache) as z:
            return t, z["raw"], e, torch.from_numpy(z["eval"])
    waves, tests = [], []
    for ds in LABELS:
        d, six, acc, v, query = data(ds)
        for source, index in ((d,t), (v,e)):
            pd.testing.assert_frame_equal(source[["person","y"]], index[index.ds==ds][["person","y"]].reset_index(drop=True))
        assert six.shape == (len(d),100,6) and query.shape == (len(v),3,100)
        assert torch.isfinite(query).all() and np.isfinite(six).all()
        a = torch.from_numpy(six[:,:,:3].copy())
        torch.testing.assert_close(acc,(a/a.square().mean((1,2),keepdim=True).sqrt()).transpose(1,2),atol=2e-6,rtol=1e-5)
        waves.append(six)
        tests.append(query)
        print(ds, len(d), len(v), "windows aligned",flush=True)
    raw, query = np.concatenate(waves), torch.cat(tests)
    if cache is not None:
        np.savez(cache, raw=raw, eval=query.numpy())
    return t, raw, e, query


if __name__ == "__main__":
    inputs(Path(sys.argv[1]))
