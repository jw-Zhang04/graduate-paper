"""Run extra nested validation and the joint locked outer evaluation through the original solver."""
import sys
from itertools import combinations

import reference as baseline
from reference import ref, HERE, base, DS, STEPS, FOLDS, torch, pd
from common import tc, rows, order, teacher_parts, np
from candidates import CONFIG, GRID, shared, cone, p2_at_budget, edge_data, pair_loss, kd_loss
from methods import fit_cell as original_fit
from methods import CONFIG as ORIGINAL

VALIDATION = HERE / "validation"
LOCKS = HERE / "locks"
OUT = HERE / "outer"
PROJECTED = {"Shared", "Cone", "ReP2"}


def extra_fit(train, t, test, key, seed, owner, sched, e, requests, save, check=False):
    """Reuse prefixes only for lengths sharing the same objective."""
    audit = []
    k = e.shape[1]
    assert e.min() > 0
    for n in STEPS:

        def wanted(c):
            ns = requests[c]
            if c.split("_")[0] in PROJECTED:
                return n in ns and not (n == 600 and 1200 in ns)
            return n == max(ns)

        jobs = [c for c in requests if wanted(c)]
        if not jobs:
            continue
        m = min(n, 600)
        schedule = (sched[0], [v[:m] for v in sched[1]], sched[2])
        ids = schedule[1][0].cpu().numpy()
        teacher = e[: ids.size]
        frame, w, one, beta = rows(t, ids, teacher)
        schedule, ix = tc.extend(schedule, n, key, seed)
        targets, err, budget = {}, 0.0, np.nan
        parts = teacher_parts(teacher, frame)
        if "Cone_0" in jobs or "ReP2" in jobs:
            target, budget, dev = cone(teacher, frame, w)
            err = max(err, dev)
            if "Cone_0" in jobs:
                targets["Cone_0"] = target
            if "ReP2" in jobs:
                targets["ReP2"] = p2_at_budget(parts, frame, w, budget)
        for c in jobs:
            if c in targets:
                continue
            a, val = CONFIG[c]
            if a == "LS10":
                targets[c] = (0.9 * one + 0.1 / k).astype("float32")
            elif a == "Shared":
                targets[c], dev = shared(parts, frame, w, val)
                err = max(err, dev)
            elif a == "Temp1":
                restored = teacher.astype(float) ** 2
                restored /= restored.sum(1, keepdims=True)
                targets[c] = ((1 - val) * one + val * restored).astype("float32")

        def run(q, loss, verify=False, **stats):
            def observe(c, net, step):
                if step not in requests[c]:
                    return
                if c.split("_")[0] not in PROJECTED or (n == 1200 and step == 600):
                    save(c, step, base.predict(net, test))

            obs = {
                s: (lambda c, net, s=s: observe(c, net, s))
                for s in STEPS
                if s < n and any(s in requests[c] for c in q)
            }
            _, logits, _, tests = tc.solve(
                train,
                t,
                test,
                key,
                seed,
                n,
                q,
                criterion=loss,
                presentations=schedule,
                observers=obs,
                verify=verify,
            )
            for c, z in logits.items():
                save(c, n, z)
            audit.append(
                dict(
                    n=n,
                    configs=" ".join(q),
                    fits=len(q),
                    beta=beta,
                    err=err,
                    cone_budget=budget,
                    verify=tests.get("matches_eager", False),
                    **stats,
                )
            )

        if targets:
            for x in targets.values():
                assert x.min() >= 0 and abs(x.sum(1, dtype=float) - 1).max() < 2e-7
            run({c: order(v, ix, m) for c, v in targets.items()}, base.soft_ce)
        low = [c for c in jobs if c.startswith("Low_")]
        pair = [c for c in jobs if c.startswith(("Pair_", "Zero_"))]
        assert set(jobs) == set(targets) | set(low) | set(pair)
        if low or pair:
            te = order(teacher, ix, m)
        for c in low:
            run({c: te}, kd_loss(CONFIG[c][1]))
        if pair:
            g = frame.groupby(["person", "y"]).ngroup().to_numpy()
            frame_ids = g.reshape(ids.shape)[ix].ravel()
            weights = w.reshape(ids.shape)[ix].ravel()
            # A single group index represents exactly the original (person, action) combination.
            groups = pd.DataFrame({"person": frame_ids, "y": 0})
            edges, (coverage, trace) = edge_data(groups, weights, k)
            logs = np.log(te)
            for lam in sorted({CONFIG[c][1] for c in pair}):
                bank = {
                    c: logs if c.startswith("Pair") else np.zeros_like(logs)
                    for c in pair
                    if CONFIG[c][1] == lam
                }
                run(bank, pair_loss(edges, lam), check and lam == 0.25, coverage=coverage, trace=trace)
    return audit


def combined_fit(train, t, test, key, seed, owner, sched, e, requests, save, check=False):
    values = []
    for fn, req in [
        (original_fit, {c: v for c, v in requests.items() if c in ORIGINAL}),
        (extra_fit, {c: v for c, v in requests.items() if c not in ORIGINAL}),
    ]:
        values.extend(fn(train, t, test, key, seed, owner, sched, e, req, save, check))
    return values


def verify_replay(ds):
    # Low's first strength must reproduce the original KD 10% for every inner person and prefix.
    for a, b in combinations(FOLDS, 2):
        path = f"{ds}_{a}{b}.csv.gz"
        orig = pd.read_csv(baseline.VAL / path)
        new = pd.read_csv(VALIDATION / path)

        def pick(data, c):
            return data[data.config == c].set_index(ref.INDEX)[["F1", "train_F1"]].sort_index()

        pd.testing.assert_frame_equal(pick(orig, "KD_1"), pick(new, "Low_0"), check_exact=True)
        pd.testing.assert_frame_equal(pick(orig, "LS10_0"), pick(new, "LS10_0"), check_exact=True)
    print("Exact inner replay passed", ds, flush=True)


def locked(ds):
    orig = pd.read_csv(baseline.VAL / f"{ds}_locked.csv")
    extra = pd.read_csv(VALIDATION / f"{ds}_locked.csv")
    plan = pd.concat([orig, extra[extra.arm != "LS10"]], ignore_index=True)
    cols = ["ds", "h", "mode", "arm", "config", "steps", "value"]
    full = plan[cols].copy()
    match = []
    for row in plan[plan.arm.isin(["Pair", "Cone", "Shared"])].itertuples():
        name, config = {
            "Pair": ("ZeroMatch", row.config.replace("Pair", "Zero")),
            "Shared": ("P2Match", row.config.replace("Shared", "P2")),
            "Cone": ("ReP2", "ReP2"),
        }[row.arm]
        match.append(
            [ds, row.h, row.mode, name, config, row.steps, np.nan if name == "ReP2" else row.value]
        )
    for h in FOLDS:
        for name, config in [
            ("Pair50", "Pair_2"),
            ("Zero50", "Zero_2"),
            ("KD25", "KD_0"),
            ("P2", "P2_0"),
            ("Shared", "Shared_0"),
        ]:
            v = (CONFIG | ORIGINAL)[config][1]
            match.append([ds, h, "fixed600", name, config, 600, v])
    full = pd.concat([full, pd.DataFrame(match, columns=cols)], ignore_index=True)
    assert not full.duplicated(["h", "mode", "arm"]).any()
    assert len(full) == 4 * (2 * (11 + 6 + 3) + 5)
    full.to_csv(LOCKS / f"{ds}_locked.csv", index=False)
    print("Locked", ds, len(full), "rows before any outer scoring", flush=True)


def run(mode, datasets):
    for p in (VALIDATION, LOCKS, OUT):
        p.mkdir(exist_ok=True)
    if mode == "inner":
        ref.GRID, ref.CONFIG, ref.fit_cell, ref.VAL = GRID, CONFIG, extra_fit, VALIDATION
        for ds in datasets:
            ref.inner(ds)
            ref.choose(ds)
    elif mode == "lock":
        for ds in datasets:
            verify_replay(ds)
            locked(ds)
    elif mode == "outer":
        assert all((LOCKS / f"{ds}_locked.csv").exists() for ds in DS)
        ref.fit_cell, ref.VAL, ref.OUT = combined_fit, LOCKS, OUT
        for ds in datasets:
            ref.outer(ds)
    else:
        raise ValueError("inner, lock or outer")


if __name__ == "__main__":
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(sys.argv[1], sys.argv[2:] or DS)
    torch.cuda.synchronize()
