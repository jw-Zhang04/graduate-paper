"""Replay P and V, then fit one training-target-selected whole-person assignment."""
from time import perf_counter
from support import HERE, PANEL, archive, cells, references, targets, np, pd, prob, appearances, total
from allocation import ce, torch, streams, steps, solve
from cohorts import data, ku_windows
from fit_allocation import setup
from response import contrast


def checkpoints(selected):
    saved = {key:{} for key in selected}
    for pack, arms in [("reviewer_views", {"P":"syncPG"}), ("mechanism_results_slim", {"V":"V"}),
                       ("mechanism_motion_teacher_slim", {"P":"P","V":"V"})]:
        for key, raw in archive(pack, ".pt", selected):
            state = torch.load(raw, map_location="cpu", weights_only=True)
            saved[key].update({arm:state[name] for arm,name in arms.items()})
    assert all(set(s) == {"P","V"} for s in saved.values())
    return saved


def signals(ds, table):
    source, x, *_ = ku_windows(True) if ds == "KU" else data(ds)
    pd.testing.assert_frame_equal(source, table)
    a = ce.worker_args(source.assign(**{"eval":False}), x, {})[0]
    return torch.from_numpy(a)


def check(t, g, w, p, q, shift):
    np.testing.assert_array_equal(p[np.arange(len(t)),t.y], q[np.arange(len(t)),t.y])
    delta = total(q.astype(float) - p, g, w)
    column_error = abs(delta.reshape(shift.shape) - shift).max()
    l = np.log(q.astype(float) / p)
    l -= l.sum(1, keepdims=True) / (l.shape[1] - 1)
    l[np.arange(len(t)), t.y] = 0
    odds_error = abs(l - total(l,g,w)[g]).max()
    assert column_error < 2e-7 and odds_error < 1e-6
    return column_error, odds_error


def batch_stats(train, ids, g, p, q, change):
    w = ce.weights(train.person.to_numpy(), train.y.to_numpy(), q.shape[1])[ids].reshape(-1,96)
    w = (w / w.sum(1,keepdims=True)).ravel() / len(w)
    q, p = prob(q), prob(p)
    b = total(q-p,g,w) / np.bincount(g,w)[:,None]
    return dict(batch_B=w @ (b[g] * change).sum(1), batch_kl=w @ (q*np.log(q/p)).sum(1),
                batch_entropy=-w @ (q*np.log(q)).sum(1), batch_norm2=w @ ((q-p)**2).sum(1))


def train_all():
    design = pd.read_csv(HERE / "support_l2.csv").set_index(["panel","h","seed"])
    selected = design[design.moved > 0]
    assert not design.index.has_duplicates and len(design) == 120
    out = HERE / "training.csv"
    rows = []
    started = perf_counter()
    print(torch.__version__, torch.cuda.get_device_name(), len(selected), "pairs",flush=True)
    refs = {p: references(p) for p in PANEL}
    saved = checkpoints(selected.index)
    x = {}
    done = set()
    for panel, h, seed, ids, e, p in cells(selected.index):
        key = panel, h, seed
        cell = selected.loc[key]
        ds = PANEL[panel]
        d, ref, scale = refs[panel]
        if ds not in x:
            x[ds] = signals(ds, d)
        train = d[d.fold != h].reset_index(drop=True)
        assert set(train.person).isdisjoint(d[d.fold == h].person)
        t, g, w = appearances(train, ids)
        target, who, shift = targets(t,g,w,e,p,scale.loc[h,seed])
        donor = np.fromstring(cell.donor, sep=" ", dtype=int)
        own = np.arange(len(who))
        assert (own != donor).sum() == cell.moved
        distance = ((shift - shift[donor])**2).sum() / (2*(shift**2).sum())
        np.testing.assert_allclose(distance, cell.distance, atol=1e-12, rtol=0)
        q = {"P":p, "V":target(own), "R":target(donor)}
        errors = np.maximum(check(t,g,w,p,q["V"],shift), check(t,g,w,p,q["R"],shift[donor]))
        raw = x[ds][d.fold.to_numpy()!=h]
        n = steps(ds,h)
        schedule = streams(raw, h, seed, n, train.y.nunique())
        np.testing.assert_array_equal(schedule[1][0].cpu().numpy().ravel(), ids)
        verify = not any(s[0] == panel for s in done)
        # The solver's mandatory query is a training window. No held-out signals are passed.
        states, _, seen, audit = solve(raw, train, raw[:1].cuda(), h, seed, n, q, verify, presentations=schedule)
        replay = {}
        for arm, state in saved.pop(key).items():
            assert state.keys() == states[arm].keys()
            error = max((z - states[arm][name]).abs().max().item() for name,z in state.items())
            assert error == 0, (key, arm, error)
            replay[arm + "_state_error"] = error
        if verify:
            assert audit["matches_eager"]
        v, r = contrast(t.y.to_numpy(), g,w,q,seen,"P")
        for arm, item in [("V",v),("R",r)]:
            item.update(batch_stats(train,ids,g,p,q[arm],seen[arm].astype(float)-seen["P"]))
        for metric in ["net_B","net_W","net_C","batch_B","free_B","entropy","kl","norm2"]:
            np.testing.assert_allclose(v[metric], ref.loc[h,seed,"V"][metric], atol=1e-10, rtol=0)
        np.testing.assert_allclose([r["entropy"]-v["entropy"],v["kl"]-r["kl"],r["norm2"]-v["norm2"]],
                                   [cell.reverse_H,cell.reverse_K,cell.reverse_L], atol=1e-11, rtol=0)
        assert abs(v["b2"] - r["b2"]) < 1e-7
        summary = dict(panel=panel,h=h,seed=seed,moved=cell.moved,distance=distance,**replay,**audit,
                       column_error=errors[0],odds_error=errors[1],V_B=v["net_B"],R_B=r["net_B"],
                       V_free_B=v["free_B"],R_free_B=r["free_B"],
                       V_B_error=abs(v["net_B"]-ref.loc[h,seed,"V"].net_B),
                       original_gap=ref.loc[h,seed,"V"].net_B -
                       ref.loc[h,seed].loc[lambda z:z.index.str.startswith("R")].net_B.mean())
        for metric in ["net_B","free_B","batch_B","net_response","net_gain","batch_entropy","batch_kl",
                       "batch_norm2","free_response","b2","entropy","kl","norm2"]:
            summary[metric] = v[metric] - r[metric]
        rows.append(summary)
        done.add(key)
        if len(done) % 6 == 0:
            print(panel, h, len(done), "pairs", round(perf_counter()-started,1), "seconds", flush=True)
    assert done == set(selected.index) and len(done) == len(rows)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        train_all()
    torch.cuda.synchronize()
