"""Negative controls for interpretation of a change in training loss."""
from allocation import (PANELS, SEEDS, FOLDS, VIEWS, OUT, ROOT, np, pd, ce, total,
                        tables, appearances)
from design import assign, source
from scipy.special import log_softmax

LEGACY = ROOT / "reviewer_20261222/assignment/results"
AICOS = ROOT / "independent_20261222/results"


def prob(a):
    return a / a.sum(1, dtype=float, keepdims=True)


def free(q, y):
    """Independent optimum at every presentation of .5 CE_1 + 2 CE_2."""
    tau = q.copy()
    tau[np.arange(len(y)), y] += .5
    s = np.full((len(y), 1), 1 / q.shape[1])
    for _ in range(12):
        root = np.sqrt(s*s + 2*s*tau)
        x = 2*s*tau / (root + s)
        err = 1 - x.sum(1, keepdims=True)
        if abs(err).max() < 2e-13:
            break
        s += err / ((tau - x) / root).sum(1, keepdims=True)
    else:
        raise ArithmeticError("free logit solution")
    assert x.min() > 0 and abs(s - (x*x).sum(1, keepdims=True)).max() < 2e-11
    assert abs(x + .5*x*x/s - tau).max() < 2e-11
    return 2*np.log(x)


def loss(z, q, y, w):
    # Direct scalar evaluation, independent of the response decomposition.
    return -w @ (.5*log_softmax(z, 1)[np.arange(len(y)), y] + 2*(q*log_softmax(z/2, 1)).sum(1))


def contrast(y, g, w0, q, z, base, **tag):
    """One line per arm. Reuse the common reference for the free and trained logits."""
    w = w0 / w0.sum()
    count = np.bincount(g, weights=w)[:, None]

    def per(x):
        return total(x, g, w) / count

    def dot(x, y):
        return w @ (x*y).sum(1)

    p = prob(q[base])
    zp = z[base].astype(float)
    fp = free(p, y)
    acc = {mode: loss(v, p, y, w) for mode, v in (("net", zp), ("free", fp))}
    shuffled = [a for a in q if a.startswith("R")]
    if shuffled:
        center = np.mean([z[a] for a in shuffled], axis=0, dtype=float)
        vscore = prob(q["V"])
        jv = loss(z["V"].astype(float), vscore, y, w)
    for name, a in q.items():
        if name == base:
            continue
        f = prob(a)
        d = f - p
        b = per(d)[g]
        r = d - b
        actual = z[name].astype(float)
        l = np.log(f/p)
        row = dict(**tag, arm=name, norm2=dot(d,d), b2=dot(b,b),
                   bad=w @ ((f-b < 0).any(1)), kl=dot(f, l),
                   entropy=-dot(f, np.log(f)), pure_W=dot(r, 2*l))
        if shuffled:
            row.update(centered=dot(b, actual-center), under_V=loss(actual, vscore, y, w)-jv)
        for mode, u, ref in (("net", actual, zp), ("free", free(f,y), fp)):
            db = dot(b, u-ref)
            dw = dot(r, u-ref)
            c = loss(u, p, y, w) - acc[mode]
            gain = loss(ref, f, y, w) - loss(u, f, y, w)
            assert abs(gain - (db + dw - c)) < 1e-10
            vals = dict(B=db, W=dw, C=c, response=db+dw, gain=gain,
                        flip=int(gain > 0 and dw-c < 0))
            row.update({mode + "_" + k: v for k,v in vals.items()})
        yield row


def old_tables():
    rows = []
    for panel in [*PANELS, "AICOS"]:
        data, test = tables(panel)
        aicos = panel == "AICOS"
        for h in FOLDS:
            train = data[data.fold != h].reset_index(drop=True)
            assert set(train.person).isdisjoint(test[test.fold == h].person)
            if not aicos:
                raw = source(panel, train, h)
            for s in SEEDS:
                key = f"fold{h}_{s}.npz"
                tag = dict(panel=panel, h=h, seed=s)
                origin = AICOS / "paired" if aicos else VIEWS / panel
                prefix = "" if aicos else "sync"
                with np.load(origin / key) as f:
                    t,g,w = appearances(train, f["ids"])
                    q = {a: f["q_"+prefix+b] for a,b in [("P","PG"), ("E","E")]}
                    z = {a: f["train_"+prefix+b] for a,b in [("P","PG"), ("E","E")]}
                    row, = contrast(t.y.to_numpy(), g, w, q, z, "P", **tag, design="sync")
                    assert abs(row["pure_W"]) < 1e-7
                    rows.append(row)
                if aicos:
                    continue
                q, _, _ = assign(train, raw, h, s)
                del q["U"]
                with np.load(LEGACY / panel / key) as f:
                    z = {a: f[a+"_train"] for a in q}
                y = train.y.to_numpy()
                w = ce.weights(train.person.to_numpy(), y, len(set(y)))
                g = train.groupby(["person","y"]).ngroup().to_numpy()
                rows.extend(contrast(y,g,w,q,z,"G",**tag,design="original"))
        print(panel, len(rows), flush=True)
    df = pd.DataFrame(rows)
    # Verify the CNN part against the original, separate scoring implementation.
    for panel in df.panel.unique():
        f = df[df.panel == panel]
        sync = f[f.design == "sync"].sort_values(["h","seed"])
        if panel == "AICOS":
            ref = pd.read_csv(AICOS / "response.csv")
        else:
            ref = pd.read_csv(VIEWS / panel / "objectives.csv").query("view == 'sync'")
            match = pd.read_csv(LEGACY / panel / "objectives.csv")
            match = match[match.name.isin(f.arm)].sort_values(["h","seed","name"])
            raw = f[f.design == "original"].sort_values(["h","seed","arm"])
            np.testing.assert_allclose(raw.net_B, match.B, atol=1e-11, rtol=0)
        ref = ref.sort_values(["h","seed"])
        np.testing.assert_allclose(sync.net_B, ref.B, atol=1e-11, rtol=0)
        np.testing.assert_array_equal(sync.net_flip, ref.flip)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "controls.csv", index=False)
    return df


def paired(df):
    frame = df.set_index(["panel","h","seed","arm"]).select_dtypes("number").sort_index()
    v = frame.xs("V", level="arm")
    r = frame[frame.index.get_level_values("arm").str.startswith("R")].groupby(["panel","h","seed"]).mean()
    return v, r, v-r


if __name__ == "__main__":
    d = old_tables()
    print(d[d.design=="sync"].groupby("panel")[["bad","net_flip","free_flip","net_B","free_B"]].mean())
    v,r,diff = paired(d[d.design=="original"])
    print(diff.groupby("panel")[["norm2","net_B","free_B","centered","under_V"]].mean())
