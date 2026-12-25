"""Score completed seeds on identical held-out windows and verify replay of sampled indices."""
import argparse
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from mix_score import ACTIONS, KEYS, METRICS, SEEDS, PAIRS, np, pd, read
from sample_fit import ARMS, CONDITIONS, PLAN, draws
from signals import Student, base, inputs, torch


def evaluate(seeds, verify_weights):
    if verify_weights:
        torch.set_num_threads(1)
        cache = OUT.parent/"_local_windows.npz"
        train, _, evaluation, query = inputs(cache if cache.exists() else None)
        net = Student("motion", 5)
        max_error, changed = 0, 0
    else:
        train, evaluation = read("train"), read("evaluation")
    rows, audit = [], []
    for h, seed in PAIRS:
        if seed not in seeds:
            continue
        path = OUT/"runs"/f"f{h}_{seed}.npz"
        index = np.flatnonzero(evaluation.h == h)
        t = evaluation.iloc[index].reset_index(drop=True)
        with np.load(OUT.parent/"sampling"/path.name) as old:
            np.testing.assert_array_equal(old["index"], index)
            preds = {(c, a): old[c+"_"+a] for c in CONDITIONS for a in ARMS}
        weights = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
        assert set(weights) == {case+"_P3" for case in CONDITIONS}
        with np.load(path) as data:
            np.testing.assert_array_equal(data["index"], index)
            log = pd.DataFrame({k[6:]: data[k] for k in data.files if k.startswith("audit_")})
            assert log.h.eq(h).all() and log.seed.eq(seed).all() and list(log.case) == CONDITIONS
            audit.append(log)
            source = train[train.h != h].reset_index(drop=True)
            for row in log.itertuples():
                sampled, stats = draws(source, PLAN[row.case], h, seed, row.epochs)
                np.testing.assert_array_equal(data[row.case+"_ids"], sampled)
                for key, value in stats.items():
                    np.testing.assert_equal(value, getattr(row, key))
                logits = data[row.case+"_P3"]
                assert logits.shape == (len(t), 5) and np.isfinite(logits).all()
                if verify_weights:
                    net.load_state_dict(weights[row.case+"_P3"])
                    cpu = base.predict(net, query[data["index"]])
                    np.testing.assert_allclose(cpu, logits, rtol=0, atol=1e-4)
                    max_error = max(max_error, abs(cpu-logits).max())
                    changed += (cpu.argmax(1) != logits.argmax(1)).sum()
                preds[row.case, "P3"] = logits

        y = t.action.to_numpy()
        top = {k: z.argmax(1) for k, z in preds.items()}
        candidate = {k: z[:, 1:].argmax(1)+1 for k, z in preds.items()}
        for (ds, person), ix in t.groupby(["ds", "person"]).indices.items():
            target = y[ix]
            counts = np.bincount(target, minlength=5)
            for (case, arm), pred in top.items():
                cm = np.bincount(5*target + pred[ix], minlength=25).reshape(5, 5)
                rates = 100*cm / cm.sum(1)[:, None]
                recall = rates.diagonal()
                ref = top[case, "LS10"][ix] == target
                correct = pred[ix] == target
                hit = candidate[case, arm][ix] == target
                candidate_rate = 100*(np.bincount(target, hit)[1:]/counts[1:]).mean()
                overridden = 100*(np.bincount(target, hit & (pred[ix] == 0))[1:]/counts[1:]).mean()
                assert abs(candidate_rate-overridden-recall[1:].mean()) < 1e-10
                rows.append(dict(ds=ds, person=person, h=h, seed=seed, case=case, arm=arm, n=len(ix),
                                 candidate=candidate_rate, overridden=overridden,
                                 F1=(200*cm.diagonal()/(cm.sum(1)+cm.sum(0))).mean(),
                                 acc=100*correct.mean(), minor=recall[1:].mean(),
                                 false_walk=rates[1:, 0].mean(), corrected=100*(correct & ~ref).mean(),
                                 broken=100*(ref & ~correct).mean(), **dict(zip(ACTIONS, recall))))
    if verify_weights:
        print("CPU max abs logit error", max_error, "changed decisions", changed)
    d = pd.DataFrame(rows)
    assert len(d) == 112*len(seeds)*8 and not d.duplicated(KEYS).any()
    old = pd.read_csv(OUT.parent/"sample_people.csv.gz")
    cols = ["n", *METRICS, "stairs"]
    pd.testing.assert_frame_equal(d[d.arm != "P3"].set_index(KEYS)[cols].sort_index(),
                                  old[old.seed.isin(seeds)].set_index(KEYS)[cols].sort_index(),
                                  check_exact=False, atol=1e-8, rtol=0)
    return d, pd.concat(audit, ignore_index=True)


def contrasts(d):
    for case in CONDITIONS:
        for metric in ["F1", "minor", "stairs", "acc", "walk", "candidate", "overridden"]:
            table = d[d.case == case].pivot(index=KEYS[:4], columns="arm", values=metric)
            diff = pd.DataFrame({a+"-"+b: table[a]-table[b] for a, b in
                                 [("P6", "P3"), ("P3", "LS10"), ("P6", "LS10"), ("P3", "CE")]})
            by_person = diff.groupby(level=["ds", "person"]).mean()
            ds = by_person.groupby(level="ds").mean()
            folds = diff.groupby(level=["h", "ds"]).mean().groupby(level="h").mean()
            seeds = diff.groupby(level=["seed", "ds"]).mean().groupby(level="seed").mean()
            rng = np.random.default_rng(241225)
            boot = np.mean([g.values[rng.integers(0, len(g), size=(10000, len(g)))].mean(1)
                            for _, g in by_person.groupby(level="ds")], axis=0)
            for j, label in enumerate(diff):
                lo, hi = np.quantile(boot[:, j], [.025, .975])
                yield dict(case=case, metric=metric, contrast=label, mean=ds[label].mean(), lo=lo, hi=hi,
                           n=len(by_person), better=(by_person[label]>1e-10).sum(),
                           worse=(by_person[label]<-1e-10).sum(), positive_ds=(ds[label]>0).sum(),
                           positive_folds=(folds[label]>0).sum(), first=seeds[label].loc[:9103].mean(),
                           second=seeds[label].loc[9201:].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--verify-weights", action="store_true")
    args = parser.parse_args()
    d, audit = evaluate(args.seeds, args.verify_weights)
    assert audit.gap.max() < 1e-7 and audit.epochs.eq(6).all()
    columns = METRICS + ACTIONS[1:] + ["candidate", "overridden"]
    domains = d.groupby(["ds", "case", "arm"])[columns].mean().reset_index()
    summary = domains.groupby(["case", "arm"]).mean(numeric_only=True).reset_index()
    report = pd.DataFrame(contrasts(d))
    print(summary.round(4).to_string(index=False))
    print(report[report.metric.isin(["F1", "minor", "stairs"])].round(4).to_string(index=False))
    if set(args.seeds) == set(SEEDS):
        assert len(audit) == 48 and audit.steps.sum() == 139968 and audit.replay_ls.sum() == 2
        for name, table in [("people.csv.gz", d), ("audit.csv", audit), ("domains.csv", domains),
                            ("summary.csv", summary), ("contrasts.csv", report)]:
            table.to_csv(OUT/name, index=False, float_format="%.12g")
