"""Original six-class streams, paired OOF teachers and fixed-budget GPU students."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from copy import deepcopy
from itertools import combinations
from pathlib import Path
import argparse
import sys
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.ensemble import ExtraTreesClassifier

HERE = Path(__file__).resolve().parent
K = HERE.parents[1]
ROOT = K.parents[1]
DATA = ROOT / "data"
CACHE = ROOT / "archives/HAR_20261226/matched_cnn"
sys.path[:0] = [str(K / x) for x in ("mechanism_20261222/projection", "base_ce", "phase1")]
from model import Student, augment
from inputs import teacher_features
import targets as pr

S, B = 600, 96
SEEDS = (9101, 9102, 9103, 9201, 9202, 9203)
FOLDS = range(4)
PAIRS = list(combinations(FOLDS, 2))


def dataset(ds, view):
    if ds == "UCI":
        train = DATA / "UCI HAR Dataset/train"
        groups = ((7, 23, 8, 14, 1), (6, 22, 27, 21), (11, 16, 17, 15), (19, 25, 26, 5))
        folds = {p: i for i, group in enumerate(groups) for p in group}
        person = np.loadtxt(train / "subject_train.txt", dtype=int)
        keep = np.isin(person, list(folds))

        def selected(name, dtype):
            with (train / name).open() as f:
                return np.loadtxt((s for i, s in enumerate(f) if keep[i]), dtype=dtype)

        y = selected("y_train.txt", int) - 1
        d = pd.DataFrame(dict(person=person[keep], y=y, fold=[folds[p] for p in person[keep]]))
        x = np.stack([selected(f"Inertial Signals/{sensor}_{c}_train.txt", "f")
                      for sensor in (view + "_acc", "body_gyro") for c in "xyz"], 2)
        assert x.shape == (5902, 128, 6) and d.person.nunique() == 17
        d["row"] = np.flatnonzero(keep)
        ev = np.arange(len(d))
    else:
        src = K / "selection/results/MOT"
        d = pd.read_csv(src / "train.csv.gz")
        test = pd.read_csv(src / "evaluation.csv.gz")
        ev = test.paired_row.to_numpy()
        cols = ["person", "fold", "y", "trial", "start"]
        pd.testing.assert_frame_equal(d.iloc[ev][cols].reset_index(drop=True), test[cols])
        d["row"] = np.arange(len(d))
        x = np.empty((len(d), 100, 6), "f")
        with ZipFile(DATA / "MotionSense_A_DeviceMotion.zip") as z:
            for (p, y, trial), ix in d.groupby(["person", "y", "trial"]).indices.items():
                act = ("dws", "ups", "wlk", "jog", "std", "sit")[y]
                with z.open(f"A_DeviceMotion_data/{act}_{trial}/sub_{p}.csv") as f:
                    q = pd.read_csv(f)
                g, a, w = [q[[s + "." + c for c in "xyz"]].to_numpy()
                           for s in ("gravity", "userAcceleration", "rotationRate")]
                x[ix] = np.c_[a if view == "body" else g + a, w][d.start.values[ix, None] + np.arange(100)]
        assert (len(d), len(ev), d.person.nunique()) == (13952, 10709, 24)
    assert np.isfinite(x).all() and d.groupby("person").fold.nunique().max() == 1
    assert d.iloc[ev].groupby("person").y.nunique().min() == 6
    return d, x, ev


def weights(t):
    group = t.groupby(["person", "y"]).ngroup().values
    return 1. / np.bincount(group)[group]


def rms(x):
    return np.sqrt((x * x).mean((1, 2)))


def expanded(x):
    delta = F.pad(x.diff(dim=2).norm(dim=1, keepdim=True), (1, 0))
    return torch.cat((x, x.norm(dim=1, keepdim=True), delta), 1)


class Net(Student):
    def __init__(self, axes):
        super().__init__("motion", 6)
        self.za = nn.Parameter(torch.zeros(6))
        if axes == 6:
            self.extra = deepcopy(self.conv[0])
            nn.init.zeros_(self.extra.weight)
            self.zg = nn.Parameter(torch.zeros(6))

    def forward(self, x, z, mask=None):
        h = self.conv[0](x[:, :5])
        if hasattr(self, "extra"):
            h = h + self.extra(x[:, 5:])
        for i in range(1, len(self.conv)):
            h = self.conv[i](h)
        h = torch.cat((h.mean(2), h.amax(2)), 1)
        logits = self.head(h if mask is None else h * mask) + z[:, :1] * self.za
        if hasattr(self, "extra"):
            logits = logits + z[:, 1:] * self.zg
        return logits


def signals(x):
    parts = (x[:, :, :3], x[:, :, 3:])
    mag = np.column_stack([rms(p) for p in parts])
    assert mag.min() > 0
    norm = [torch.from_numpy((p / mag[:, i, None, None]).transpose(0, 2, 1).copy())
            for i, p in enumerate(parts)]
    return norm, mag


def inputs(norm):
    return torch.cat([expanded(u.cuda()) for u in norm], dim=1)


class Stream:
    def __init__(self, t, x, h, seed, *, trees=False):
        self.init = {}
        for axes in (3, 6):
            torch.manual_seed(101 * seed + h)
            self.init[axes] = Net(axes).state_dict()
        rng = np.random.default_rng([239, seed, h])
        ids = np.concatenate([rng.permutation(len(t)) for _ in range((S*B-1)//len(t)+1)])[:S*B]
        assert len(np.unique(ids)) == len(t)
        self.frame = t.iloc[ids].reset_index(drop=True)
        self.y = self.frame.y.values
        self.one = np.eye(6)[self.y]
        self.ls = (.9*self.one + .1/6).astype("f")
        w = weights(t)
        self.bw = w[ids].reshape(S, B)
        self.w = (self.bw/self.bw.sum(1, keepdims=True)).ravel()
        norm, mag = signals(x)
        l = np.log(mag).astype(float)
        self.mu = np.average(l, axis=0, weights=w)
        self.sd = np.sqrt(np.average((l-self.mu)**2, axis=0, weights=w))
        self.log_mag = np.log(mag)[ids]
        self.mask = torch.empty(S, B, 64)
        ones = torch.ones(B, 64)
        wave = [torch.empty(S, B, 3, x.shape[1]) for _ in norm]
        raw = torch.from_numpy(x.transpose(0, 2, 1).copy()) if trees else None
        self.feat = np.empty((S, B, 65), "f") if trees else None
        for j, ix in enumerate(ids.reshape(S, B)):
            state = torch.get_rng_state()
            for out, u in zip(wave, norm):
                torch.set_rng_state(state)
                out[j] = augment(u[ix])
            if trees:
                pair = []
                for offset in (0, 3):
                    torch.set_rng_state(state)
                    pair.append(augment(raw[ix, offset:offset+3]))
                self.feat[j] = tree_features(torch.cat(pair, 1).transpose(1, 2).contiguous().numpy())
            self.mask[j] = F.dropout(ones, .15)
        self.x = inputs([u.flatten(0, 1) for u in wave])
        self.z = self.scale(self.log_mag)
        self.buffers = (self.x.view(S, B, 10, -1), self.z.view(S, B, 2), self.mask.cuda(),
                        torch.as_tensor(self.bw, device="cuda", dtype=torch.float32))

    def scale(self, log_mag):
        return torch.as_tensor((log_mag-self.mu)/self.sd, dtype=torch.float32, device="cuda")

    def evaluation(self, x):
        norm, mag = signals(x)
        return inputs(norm), self.scale(np.log(mag))


@torch.no_grad()
def predict(net, x, z):
    net.eval()
    result = torch.cat([net(a, b) for a, b in zip(x.split(512), z.split(512))])
    net.train()
    return result.cpu().numpy()


def score(t, logits):
    y = t.y.values
    est = logits.argmax(1)
    nll = np.logaddexp.reduce(logits.astype(float), 1) - logits[np.arange(len(y)), y]
    result = []
    for ix in t.groupby("person").indices.values():
        m = np.bincount(6*y[ix]+est[ix], minlength=36).reshape(6, 6)
        result.append([(200*m.diagonal()/(m.sum(0)+m.sum(1))).mean(), nll[ix].mean()])
    return np.mean(result, 0)


class Runner:
    """One graph per input length and sensor set. Reset weights, BN and Adam for every arm."""
    def __init__(self, axes, length):
        self.axes = axes
        self.net = Net(axes).cuda()
        self.lr = torch.tensor(.003, device="cuda")
        self.rate = torch.tensor(.0003+.00135*(1+np.cos(np.arange(S)*np.pi/S)),
                                 device="cuda", dtype=torch.float32)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=.01,
                                     capturable=True, fused=True)
        self.buf = [torch.ones(shape, device="cuda") for shape in
                    [(B, 10, length), (B, 2), (B, 64), (B,), (B, 6)]]
        for _ in range(3):
            self.update()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.loss = self.update()
        self.tested = False

    def update(self):
        x, z, mask, weight, q = self.buf
        self.opt.zero_grad(set_to_none=True)
        logits = self.net(x, z, mask)
        loss = -((q*F.log_softmax(logits, 1)).sum(1)*weight).sum()/weight.sum()
        loss.backward()
        self.opt.step()
        return loss

    def reset(self, stream):
        self.net.load_state_dict(stream.init[self.axes])
        self.net.train()
        for state in self.opt.state.values():
            for v in state.values():
                v.zero_()

    def fit(self, stream, q, train, ev, monitor, name):
        data = (*stream.buffers, torch.as_tensor(q, dtype=torch.float32, device="cuda").view(S, B, 6))

        def feed(i):
            for target, values in zip(self.buf, data):
                target.copy_(values[i])
            self.lr.copy_(self.rate[i])

        if not self.tested:
            self.reset(stream)
            for i in range(4):
                feed(i)
                self.update()
            check = {k: v.clone() for k, v in self.net.state_dict().items()}
        self.reset(stream)
        for i in range(S):
            feed(i)
            self.graph.replay()
            if not self.tested and i == 3:
                assert all(torch.equal(check[k], v) for k, v in self.net.state_dict().items())
                self.tested = True
            if i+1 in (300, 450, S):
                tr = score(train[0], predict(self.net, *train[1:]))
                logits = predict(self.net, *ev[1:])
                monitor.append(dict(arm=name, step=i+1, train_f1=tr[0], train_nll=tr[1],
                                    **dict(zip(("held_f1", "held_nll"), score(ev[0], logits)))))
        assert torch.isfinite(self.loss) and self.net.conv[1].num_batches_tracked.item() == S
        assert all(a["step"].item() == S for a in self.opt.state.values())
        return logits


def tree_features(x):
    f = teacher_features(x)
    return np.column_stack((f[:, :32], np.log(rms(x[:, :, :3])), f[:, 32:])).astype("f")


def teacher_pairs(d, x, ev, seed, runners, dest):
    teachers, monitoring = {}, []
    for n, pair in enumerate(PAIRS):
        mask = ~d.fold.isin(pair).values
        t = d[mask].reset_index(drop=True)
        ix = ev[~mask[ev]]
        assert set(t.person).isdisjoint(d.person.iloc[ix])
        stream = Stream(t, x[mask], n, seed-1000)
        train = (t, *stream.evaluation(x[mask]))
        test = (d.iloc[ix], *stream.evaluation(x[ix]))
        for axis in (3, 6):
            runner = runners[axis]
            tag = f"cnn{axis}_{pair[0]}{pair[1]}"
            runner.fit(stream, stream.ls, train, test, monitoring, tag)
            net = deepcopy(runner.net).eval()
            teachers[pair, axis] = (net, stream.mu, stream.sd)
        print("  teacher", pair, time.strftime("%H:%M:%S"), flush=True)
    pd.DataFrame(monitoring).to_csv(dest / f"teacher_{seed}.csv", index=False)
    return teachers


def forests(d, x):
    f = tree_features(x)
    models = {}
    for pair in PAIRS:
        mask = ~d.fold.isin(pair).values
        for axis, width in [(3, 33), (6, 65)]:
            clf = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=5, criterion="entropy",
                                       max_features=8, class_weight="balanced", random_state=7201, n_jobs=1)
            models[pair, axis] = clf.fit(f[mask, :width], d.y.values[mask])
    return models


def soften(prob):
    q = np.sqrt(prob.astype(float).clip(1e-9))
    return q / q.sum(1, keepdims=True)


def supervision(st, ev, raw, h, teachers, trees):
    """Do not use held labels. Each training presentation only sees its OOF teacher."""
    if trees is not None:
        sx = st.feat.reshape(S*B, -1)
        ex = tree_features(raw)
    mag = np.column_stack([np.log(rms(raw[:, :, i:i+3])) for i in (0, 3)])
    pred, targets, diag = {}, {"ls": st.ls, "direct": st.ls}, []
    for family in (("tree", "cnn") if trees is not None else ("cnn",)):
        for axis in (3, 6):
            name = family + str(axis)
            oof = np.zeros_like(st.one)
            test = []
            for j in sorted(st.frame.fold.unique()):
                pair = tuple(sorted((h, j)))
                take = np.flatnonzero(st.frame.fold.values == j)
                if family == "tree":
                    width = 33 if axis == 3 else 65
                    model = trees[pair, axis]
                    p = model.predict_proba(sx[take, :width]).astype("f")
                    pe = model.predict_proba(ex[:, :width]).astype("f")
                else:
                    net, mu, sd = teachers[pair, axis]
                    z = torch.as_tensor((st.log_mag[take]-mu)/sd, dtype=torch.float32, device="cuda")
                    ze = torch.as_tensor((mag-mu)/sd, dtype=torch.float32, device="cuda")
                    p = torch.from_numpy(predict(net, st.x[take], z)).softmax(1).numpy()
                    pe = torch.from_numpy(predict(net, ev[1], ze)).softmax(1).numpy()
                oof[take] = soften(p)
                test.append(soften(pe))
            assert len(test) == 3
            pred["T"+name] = np.mean(test, 0).astype("f")
            parts = pr.teacher_parts(oof, st.frame)
            q, _, _, error = pr.projected(parts, st.frame, st.w)
            targets[name] = q.astype("f")
            diag.append(dict(arm=name, oof_f1=score(st.frame, np.log(oof))[0],
                             held_member_f1=np.mean([score(ev[0], np.log(p))[0] for p in test]),
                             mean_error=error))
            if family == "cnn":
                one, rivals, odds = parts
                mass = pr.balance_mass(odds, np.zeros(len(odds), dtype=int), st.w,
                                       pr.SMOOTH*(1-1/6)/pr.SOFT)[:, None]
                g = one + pr.SOFT * mass * (rivals-one)
                np.testing.assert_allclose(np.average((g*one).sum(1), weights=st.w), 1-.1*5/6)
                assert np.all(g > 0) and np.max(np.abs(g.sum(1)-1)) < 1e-7
                targets["global"+str(axis)] = g.astype("f")
            pred["oof"+name] = oof
    return targets, pred, diag


def training_effects(st, pred, q, train_z):
    rows = []
    truth = st.y
    for arm in ("tree", "cnn", "global"):
        family = "tree" if arm == "tree" else "cnn"
        a, b = [pred["oof"+family+axis] for axis in "36"]
        q3, q6 = [q[arm+axis] for axis in "36"]
        z3, z6 = [train_z[arm+axis] for axis in "36"]
        wrong = a.argmax(1) != truth
        correct = b.argmax(1) == truth
        competitor = (a - 2*st.one).argmax(1)
        ids = np.arange(len(truth))

        def margin_change(delta):
            return delta[ids, truth] - delta[ids, competitor]

        for group, use in [("all", np.ones(len(a), bool)), ("rescue", wrong & correct)]:
            w = st.w[use]
            def avg(x):
                return np.average(x[use], weights=w)
            dq = margin_change(q6-q3)
            dz = margin_change(z6-z3)
            rows.append(dict(arm=arm, group=group, weight=w.sum()/st.w.sum(),
                             soft_margin=avg(margin_change(b-a)), target_margin=avg(dq),
                             target_positive=avg(dq > 0), learned_margin=avg(dz),
                             learned_positive=avg(dz > 0), rms_diff=np.sqrt(avg(((q6-q3)**2).sum(1))),
                             rms3=np.sqrt(avg(((q3-st.ls)**2).sum(1))),
                             rms6=np.sqrt(avg(((q6-st.ls)**2).sum(1))),
                             correct3=avg(z3.argmax(1)==truth), correct6=avg(z6.argmax(1)==truth)))
    return rows


def cell(d, x, ev, seed, h, runners, teachers, trees, dest):
    start = time.perf_counter()
    tr = d.fold.values != h
    t = d[tr].reset_index(drop=True)
    ix = ev[~tr[ev]]
    test = d.iloc[ix].reset_index(drop=True)
    assert set(t.person).isdisjoint(test.person)
    st = Stream(t, x[tr], h, seed, trees=True)
    train = (t, *st.evaluation(x[tr]))
    held = (test, *st.evaluation(x[ix]))
    q, pred, info = supervision(st, held, x[ix], h, teachers, trees)
    curves, train_z = [], {}
    for arm, target in q.items():
        runner = runners[6 if arm == "direct" else 3]
        pred[arm] = runner.fit(st, target, train, held, curves, arm)
        if arm not in ("ls", "direct"):
            train_z[arm] = predict(runner.net, st.x, st.z)
        assert np.isfinite(pred[arm]).all()
    effects = training_effects(st, pred, q, train_z)
    tag = f"{seed}_{h}"
    pd.DataFrame(effects).to_csv(dest/f"effects_{tag}.csv", index=False)
    pd.DataFrame(curves).to_csv(dest/f"curves_{tag}.csv", index=False)
    pd.DataFrame(info).to_csv(dest/f"members_{tag}.csv", index=False)
    output = {k: v for k, v in pred.items() if not k.startswith("oof")}
    assert len(output) == 12 and all(v.shape == (len(ix), 6) for v in output.values())
    path = dest / f"test_{tag}.npz"
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **output, y=test.y, person=test.person, row=test.row)
    tmp.replace(path)
    print("finished", dest.name, seed, h, round(time.perf_counter()-start, 2), "seconds", flush=True)


def mimic_cell(d, x, ev, seed, h, runners, teachers, dest, capacity):
    tr = d.fold.values != h
    ix = ev[~tr[ev]]
    t, test = (d.iloc[u].reset_index(drop=True) for u in (np.flatnonzero(tr), ix))
    assert set(t.person).isdisjoint(test.person)
    st = Stream(t, x[tr], h, seed)
    train, held = (t, *st.evaluation(x[tr])), (test, *st.evaluation(x[ix]))
    q, pred, _ = supervision(st, held, x[ix], h, teachers, None)
    output = {m: pred[m] for m in ("Tcnn3", "Tcnn6")}
    curves, audit = [], []
    p3, p6 = pred["oofcnn3"], pred["oofcnn6"]
    wrong = p3.argmax(1)
    rescue = (wrong != st.y) & (p6.argmax(1) == st.y)
    idx = np.flatnonzero(rescue)
    w = st.w[idx]
    for arm in ("ls", "cnn3", "cnn6", "global3", "global6"):
        m = q[arm][idx, st.y[idx]] - q[arm][idx, wrong[idx]]
        audit.append(dict(arm=arm, target_margin=np.average(m, weights=w),
                          above_ls=np.average(m > .900001, weights=w)))
    # The control uses the exact same net as six-axis, without exposing angular velocity.
    if capacity:
        acc = x[:, :, :3]
        diff = np.diff(acc, axis=1, prepend=acc[:, :1])
        alt = np.concatenate([acc, diff], 2)
        other = Stream(t, alt[tr], h, seed)
        assert torch.equal(st.x[:, :5], other.x[:, :5]) and torch.equal(st.mask, other.mask)
        assert st.frame.equals(other.frame) and torch.equal(st.z[:, 0], other.z[:, 0])
        st = other
        train, held = (t, *st.evaluation(alt[tr])), (test, *st.evaluation(alt[ix]))
        output["sdls"] = runners[6].fit(st, st.ls, train, held, curves, "sdls")
    for axis in ((6,) if capacity else (3, 6)):
        for tax in (3, 6):
            name = f"s{'d' if capacity else axis}t{tax}"
            target = pred[f"oofcnn{tax}"].astype("f")
            output[name] = runners[axis].fit(st, target, train, held, curves, name)
            assert np.isfinite(output[name]).all()
    tag = f"{seed}_{h}"
    pd.DataFrame(audit).to_csv(dest/f"margins_{tag}.csv", index=False)
    pd.DataFrame(curves).to_csv(dest/f"curves_{tag}.csv", index=False)
    path = dest / f"test_{tag}.npz"
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **output, y=test.y, person=test.person, row=test.row)
    tmp.replace(path)
    print("finished", dest.name, seed, h, flush=True)


def run(ds, view, seeds, diagnostic):
    dest = CACHE / f"{ds}_{diagnostic or view}"
    dest.mkdir(exist_ok=True, parents=True)
    d, x, ev = dataset(ds, view)
    print(ds, view, x.shape, len(ev), flush=True)
    trees = None if diagnostic else forests(d, x)
    runners = {a: Runner(a, x.shape[1]) for a in (3, 6)}
    for seed in seeds:
        need = [h for h in FOLDS if not (dest / f"test_{seed}_{h}.npz").exists()]
        if not need:
            continue
        print("teachers", ds, view, seed, flush=True)
        teachers = teacher_pairs(d, x, ev, seed, runners, dest)
        for h in need:
            if diagnostic:
                mimic_cell(d, x, ev, seed, h, runners, teachers, dest, diagnostic == "capacity")
            else:
                cell(d, x, ev, seed, h, runners, teachers, trees, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    for label in ("mimic", "capacity"):
        mode.add_argument("--"+label, action="store_const", const=label, dest="diagnostic")
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, type=int, default=SEEDS)
    parser.add_argument("--views", nargs="+", choices=["body", "total"], default=["body", "total"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(torch.__version__, torch.cuda.get_device_name(), np.__version__, pd.__version__, flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for view in (["body"] if args.diagnostic else args.views):
            for ds in ("UCI", "MOT"):
                run(ds, view, args.seeds, args.diagnostic)
