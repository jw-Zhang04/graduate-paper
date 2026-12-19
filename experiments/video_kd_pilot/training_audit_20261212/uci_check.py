"""Six-class UCI HAR audit on the 21 official training participants only."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from sklearn.metrics import f1_score

from source_audit import P, LOCAL, RESULTS

UCI = P.parent / "uci_kd_thesis"
sys.path.insert(0, str(UCI))
from run import ConvHAR, load_model, loss_terms, metrics, normalized, predict, read_split, seed_all

OUT = RESULTS / "uci"
CACHE = LOCAL / "uci"
CHECKS = (20, 40, 80, 120, 160)


def measure(z, y):
    stats = metrics(z, y)
    truth, pred = y.numpy(), z.argmax(1).numpy()
    assert set(truth) == set(range(6))
    assert abs(stats["macro_f1"] - f1_score(truth, pred, average="macro")) < 1e-12
    a = z.double().numpy()
    nll = logsumexp(a,axis=1)-a[np.arange(len(a)),truth]
    assert np.isfinite(nll).all() and abs(stats["nll"]-nll.mean()) < 2e-6, (stats["nll"],nll.mean())
    if nll.max()>34:
        print("high individual NLL",len(nll),nll.max(),"mean",nll.mean(),flush=True)
    return dict(f1=stats["macro_f1"], acc=stats["accuracy"], nll=stats["nll"])


def split(x, people, ids):
    va = np.flatnonzero(np.isin(people, ids))
    tr = np.flatnonzero(~np.isin(people, ids))
    assert set(people[tr]).isdisjoint(people[va]) and len(tr)+len(va) == 7352
    scaler = dict(mean=x[tr].mean((0, 2), dtype=np.float64, keepdims=True),
                  scale=x[tr].std((0, 2), dtype=np.float64, keepdims=True))
    assert (scaler["scale"] > 0).all()
    return tr, va, normalized(x[tr], scaler), normalized(x[va], scaler), scaler


def historical(x, y, people):
    source = UCI / "results"
    frozen = json.loads((source/"freeze.json").read_text(encoding="utf-8"))
    tr, va, tx, vx, scale = split(x, people, frozen["val_people"])
    assert set(people[tr]) == set(frozen["train_people"])
    prev = np.load(source/"scaler.npz")
    for k in scale:
        assert np.array_equal(scale[k], prev[k])
    rows = []
    for item in frozen["models"]:
        curve = pd.read_csv(source/item["run"]/"curves.csv")
        order = curve.sort_values(["val_macro_f1","val_nll","epoch"], ascending=[False, True, True])
        assert order.iloc[0].epoch == item["selected_epoch"]
        model = load_model(source, item)
        rec = dict(run=item["run"], method=item["method"], seed=item["seed"], width=item["width"],
                   selected_epoch=item["selected_epoch"], last_epoch=item["epochs"],
                   last_f1=curve.iloc[-1].val_macro_f1, last_nll=curve.iloc[-1].val_nll)
        for name, ids, xx in (("train", tr, tx), ("val", va, vx)):
            measured = measure(predict(model, xx), y[ids])
            rec.update({name+"_"+k:v for k,v in measured.items()})
        np.testing.assert_allclose([rec["val_f1"], rec["val_nll"]],
                                   order.iloc[0][["val_macro_f1","val_nll"]].to_numpy(), atol=1e-6, rtol=0)
        rows.append(rec)
    hist = pd.DataFrame(rows)
    hist.to_csv(OUT/"historical.csv", index=False)
    print("old selected weights verified", len(rows), flush=True)


def fit(base, width, method, seed, tx, ty, vx, vy, vp, soft=None, *, cache=CACHE, augment=None):
    name = f"{base}_{method}_{seed}"
    folder = cache / name
    folder.mkdir(exist_ok=True, parents=True)
    record = folder/"scores.csv"
    if not record.exists():
        seed_all(seed)
        model = ConvHAR(width)
        opt = torch.optim.Adam(model.parameters(), lr=.001)
        rng = np.random.default_rng(seed+10000)
        last = 80 if width == 32 else 160
        results, subjects, pred, states = [], [], {}, {}
        start = time.monotonic()
        for e in range(1, last+1):
            model.train()
            idx = torch.from_numpy(rng.permutation(len(tx)))
            epoch_x = tx if augment is None else augment()
            for batch in idx.split(128):
                opt.zero_grad(set_to_none=True)
                q = None if soft is None else soft[batch]
                loss = loss_terms(model(epoch_x[batch]), ty[batch], "kd_ce" if q is not None else "ce", q)[0]
                loss.backward()
                opt.step()
            if e not in CHECKS:
                continue
            scores = predict(model, vx)
            pred[str(e)] = scores.numpy()
            states[e] = {k:t.detach().clone() for k,t in model.state_dict().items()}
            info = dict(fold=base, method=method, width=width, seed=seed, epoch=e)
            for part, logits, labels in (("train",predict(model, tx),ty), ("val",scores,vy)):
                results.append(dict(**info, part=part, n=len(labels), **measure(logits, labels)))
            for pid in np.unique(vp):
                mask = vp == pid
                subjects.append(dict(**info, person=pid, n=int(mask.sum()),
                                     **measure(scores[mask], vy[mask])))
        torch.save(states, folder/"states.pt")
        np.savez_compressed(folder/"predictions.npz", people=vp, y=vy.numpy(), **pred)
        pd.DataFrame(subjects).to_csv(folder/"subjects.csv", index=False)
        pd.DataFrame(results).to_csv(folder/"pending.csv", index=False)
        (folder/"pending.csv").replace(record)
        print(name, round(time.monotonic()-start, 1), time.ctime(), flush=True)
    teacher = None
    if width == 32:
        loaded = ConvHAR(width)
        loaded.load_state_dict(torch.load(folder/"states.pt", weights_only=True)[80])
        teacher = predict(loaded, tx)
    return teacher, pd.read_csv(record), pd.read_csv(folder/"subjects.csv")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    x, y, people = read_split("train")
    historical(x, y, people)
    ids = np.unique(people)
    assert len(ids) == 21
    parts = np.array_split(np.random.default_rng(1121212).permutation(ids), 5)
    folds = pd.DataFrame([dict(fold=f, person=p, n=int((people==p).sum()))
                          for f, part in enumerate(parts) for p in part])
    assert folds.person.is_unique and set(folds.person) == set(ids)
    folds.to_csv(OUT/"people.csv", index=False)
    totals, subjects = [], []
    for f, part in enumerate(parts):
        tr, va, tx, vx, _ = split(x, people, part)
        args = tx, y[tr], vx, y[va], people[va]
        soft, a, b = fit(f, 32, "teacher", 20261120, *args)
        totals.append(a)
        subjects.append(b)
        for seed in range(12001, 12007):
            for method in ("ce", "kd"):
                _, a, b = fit(f, 8, method, seed, *args, soft if method == "kd" else None)
                totals.append(a)
                subjects.append(b)
    scores = pd.concat(totals)
    each = pd.concat(subjects)
    assert len(scores) == 5*(3 + 2*6*5)*2
    assert len(each) == 21*(3 + 2*6*5)
    scores.to_csv(OUT/"scores.csv", index=False)
    each.to_csv(OUT/"by_person.csv", index=False)
    scores.groupby(["method","epoch","part"])[["f1","acc","nll"]].mean().to_csv(OUT/"means.csv")
    print("finished UCI", flush=True)


if __name__ == "__main__":
    main()
