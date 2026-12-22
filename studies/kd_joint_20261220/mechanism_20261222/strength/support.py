"""Find the support of training-side geometry over whole-person reassignments."""
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tarfile
import warnings

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from allocation import ROOT, OUT, np, pd, appearances, total, project
from response import prob
from scipy.optimize import linear_sum_assignment, milp, Bounds, LinearConstraint

ARCHIVE = ROOT.parents[1] / "archives/HAR_20261222_local/experiment_data"
STRONG = HERE.parent / "motion_teacher/results"
PANEL = dict(strong="MOT", MOT="MOT", KU="KU", WISDM="WISDM", deep="WISDM")


def archive(pack, suffix, selected):
    """Stream only needed members from a compressed tar without extracting files."""
    package = ARCHIVE / (pack + ".tar.zst")
    strong = pack == "mechanism_motion_teacher_slim"
    with subprocess.Popen(["tar.exe", "-cf", "-", "@" + str(package)], stdout=subprocess.PIPE) as pipe:
        with tarfile.open(fileobj=pipe.stdout, mode="r|") as tf:
            for member in tf:
                path = Path(member.name)
                if not path.name.endswith(suffix) or path.parent.parent.name != "results":
                    continue
                if strong and path.parent.parent.parent.name != "motion_teacher":
                    continue
                panel = "strong" if strong else path.parent.name
                h, seed = map(int, path.name.removesuffix(suffix).removeprefix("fold").split("_"))
                if selected is None or (panel, h, seed) in selected:
                    yield (panel, h, seed), BytesIO(tf.extractfile(member).read())
        assert pipe.wait() == 0


def cells(selected=None):
    for pack, suffix, e, p in [("mechanism_motion_teacher_slim", ".held.npz", "q_E", "q_P"),
                               ("reviewer_views", ".npz", "q_syncE", "q_syncPG")]:
        for key, raw in archive(pack, suffix, selected):
            with np.load(raw) as f:
                yield *key, f["ids"], f[e], f[p]


def references(panel):
    ds = PANEL[panel]
    train = pd.read_csv(ROOT / "selection/results" / ds / "train.csv.gz")
    folder = STRONG / ds if panel == "strong" else OUT / panel
    ref = pd.read_csv(folder / "response.csv").set_index(["h", "seed", "arm"])
    scales = pd.read_csv(folder / "scales.csv").set_index(["h", "seed", "v", "y"])
    return train, ref, scales.scale


def margins(t, g, w, e, p, scale):
    groups = t[["person", "fold", "y"]].groupby(g).first()
    who = t.groupby("person").fold.first()
    by_person = np.searchsorted(who.index, groups.person)
    m = total(e, g, w)
    m[np.arange(len(m)), groups.y] = 0
    base, b = np.zeros_like(m), np.zeros_like(m)
    for v, block in groups.groupby("fold"):
        people = np.flatnonzero(who.to_numpy() == v)
        for y, part in block.groupby("y"):
            j = part.index
            np.testing.assert_array_equal(by_person[j], people)
            a = m[j]
            base[j] = a.sum(1)[:, None] * a.sum(0) / a.sum()
            b[j] = (a - base[j]) * (1. if scale is None else scale.loc[v, y])
    np.testing.assert_allclose(np.where(np.arange(m.shape[1]) == groups.y.to_numpy()[:, None],
                                      0., total(p, g, w)), base, atol=1e-7, rtol=0)
    np.testing.assert_array_equal(by_person, np.repeat(np.arange(len(who)), m.shape[1]))
    return who, base, b


def targets(t, g, w, e, p, scale):
    who, base, b = margins(t, g, w, e, p, scale)
    factor = (w * np.bincount(g)[g])[:, None]
    scaled = e * factor

    def target(donor):
        np.testing.assert_array_equal(np.sort(donor), np.arange(len(who)))
        np.testing.assert_array_equal(who.to_numpy()[donor], who)
        shift = b.reshape(len(who), -1)[donor].reshape(b.shape)
        cols = base + shift
        if scale is None:  # Full strength requires a feasible permutation.
            assert (cols[base > 0] > 0).all()
        else:
            assert (cols >= .009999 * base).all()
        q = (project(scaled, cols[g], t) / factor).astype("float32")
        np.testing.assert_array_equal(q[np.arange(len(t)), t.y], e[np.arange(len(t)), t.y])
        assert q.min() > 0 and abs(q.sum(1, dtype=float)-1).max() < 2e-7
        return q
    return target, who, b.reshape(len(who), -1)


def geometry(t, g, w, e, p, scale):
    target, who, b = targets(t, g, w, e, p, scale)
    idx = np.searchsorted(who.index, t.person)
    reweight = w / w.sum()
    blocks = list(who.groupby(who).indices.values())

    # Cyclic covers enumerate all donor edges, irrespective of the old Latin sample.
    n = len(who)
    H, K, L, D = np.full((4, n, n), np.nan)
    p0 = prob(p)
    lp = np.log(p0)
    for step in range(max(map(len, blocks))):
        donor = np.arange(n)
        for block in blocks:
            donor[block] = np.roll(block, step)
        q = prob(target(donor))
        lq = np.log(q)
        r = np.arange(n), donor
        H[r] = np.bincount(idx, -reweight * (q * lq).sum(1))
        K[r] = np.bincount(idx, reweight * (q * (lq - lp)).sum(1))
        L[r] = np.bincount(idx, reweight * ((q-p0)**2).sum(1))
        D[r] = ((b[donor] - b)**2).sum(1) / (2 * (b*b).sum())
    return H, K, L, D


def maximize(ii, jj, distance, constraints, **options):
    n = ii.max() + 1
    mat = np.vstack([np.eye(n)[ii].T, np.eye(n)[jj].T, constraints])
    count = len(constraints)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options detected")
        return milp(-distance, integrality=1, bounds=Bounds(0, 1),
                    constraints=LinearConstraint(mat, np.r_[np.ones(2*n), np.zeros(count)],
                                                 np.r_[np.ones(2*n), np.full(count,np.inf)]),
                    options={"threads": 1, "mip_rel_gap": 1e-6, **options})


def gaps(H, K, L, D, check_l2):
    # H_R - H_V and KL_V - KL_R. Both nonnegative reverses both scalar advantages of V.
    h = H - np.diag(H)[:, None]
    k = np.diag(K)[:, None] - K
    l = L - np.diag(L)[:, None]
    ii, jj = np.where(np.isfinite(H))
    def maximum(x):
        return x[linear_sum_assignment(np.nan_to_num(-x, nan=1e6))].sum()
    n = len(H)
    constraints = [1e5*h[ii,jj], 1e5*k[ii,jj]]
    if check_l2:
        constraints.append(1e6*l[ii,jj])
    fit = maximize(ii, jj, D[ii,jj], constraints)
    assert fit.success, fit.message
    take = fit.x > .5
    donor = jj[take]
    np.testing.assert_array_equal(np.sort(donor), np.arange(n))
    edge = ii[take], donor
    assert h[edge].sum() >= -1e-10 and k[edge].sum() >= -1e-10
    assert not check_l2 or l[edge].sum() >= -1e-10
    return dict(max_H=maximum(h), max_K=maximum(k), moved=int((edge[0] != donor).sum()),
                people=n, distance=D[edge].sum(), reverse_H=h[edge].sum(), reverse_K=k[edge].sum(),
                reverse_L=l[edge].sum(), donor=" ".join(map(str, donor)))


def main():
    refs = {p: references(p) for p in PANEL}
    rows = []
    for panel, h, seed, ids, e, p in cells():
        data, ref, scales = refs[panel]
        train = data[data.fold != h].reset_index(drop=True)
        t, g, w = appearances(train, ids)
        H, K, L, D = geometry(t,g,w,e,p,scales.loc[h, seed])
        tab = ref.loc[h,seed]
        old = tab[tab.index.str.startswith("R")]
        for a, key in [(H, "entropy"), (K, "kl"), (L, "norm2")]:
            np.testing.assert_allclose([np.trace(a), np.nansum(np.nanmean(a,1))],
                                       [tab.loc["V",key], old[key].mean()], atol=1e-11, rtol=0)
        assert abs(np.nanmean(D, 1).sum() - 1.) < 1e-10
        pair = gaps(H,K,L,D,False)
        triple = gaps(H,K,L,D,True) if pair["reverse_L"] < 0 else pair
        rows.append(dict(panel=panel, h=h, seed=seed, draws=len(old),
                         old_H=(old.entropy >= tab.loc["V","entropy"]).sum(),
                         old_K=(old.kl <= tab.loc["V","kl"]).sum(),
                         pair_moved=pair["moved"], pair_distance=pair["distance"],
                         **triple))
        if len(rows) % 6 == 0:
            df = pd.DataFrame(rows)
            print(panel, h, df.tail(6)[["pair_distance","moved","distance"]].mean().to_dict(),flush=True)
    assert len(rows) == 24 * len(PANEL)
    pd.DataFrame(rows).to_csv(HERE / "support_l2.csv", index=False)


if __name__ == "__main__":
    main()
