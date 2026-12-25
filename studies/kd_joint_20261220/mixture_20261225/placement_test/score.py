"""Compare paired per-person macro F1 on the synchronized PAMAP2 series."""
from pamap import HERE, MIX, SITES, PAIRS, ARMS, pd, np, sys

sys.path.insert(0, str(MIX/"harth"))
from audit import scores


def measure(table, votes, arms):
    person, ids = pd.factorize(table.person, sort=True)
    y = table.action.to_numpy()
    assert set(y) == set(range(5))
    rows = []
    for h, seed in PAIRS:
        for arm in arms:
            preds = votes[f"f{h}_{seed}_equal_{arm}"]
            assert preds.shape == (3, len(table)) and np.isin(preds, range(5)).all()
            for site, p in zip(SITES, preds):
                cm = np.bincount(25*person + 5*y + p, minlength=25*len(ids)).reshape(-1,5,5)
                assert (cm.sum(2)>0).all() and cm.sum() == len(y)
                f, u = scores(cm)[:, :2].T
                rows.extend((h, seed, arm, who, site, a, b) for who, a, b in zip(ids, f, u))
    df = pd.DataFrame(rows, columns="h seed arm person site F1 uniform".split())
    by = df.groupby(["h", "seed", "arm", "person"])[["F1", "uniform"]]
    return pd.concat([df, by.mean().reset_index().assign(site="mean"),
                      by.min().reset_index().assign(site="worst")], ignore_index=True)


def summarize(df):
    rows, people = [], []
    for metric in ("F1", "uniform"):
        for site, group in df.groupby("site"):
            wide = group.pivot(index=["person", "h", "seed"], columns="arm", values=metric)
            assert not wide.isna().any().any()
            avg = wide.groupby(level="person").mean()
            people.append(avg.assign(metric=metric, site=site).reset_index())
            for ref in wide.columns.drop("P6"):
                diff = avg.P6 - avg[ref]
                folds = (wide.P6-wide[ref]).groupby(level="h").mean()
                rows.append([metric, site, ref, avg.P6.mean(), avg[ref].mean(), diff.mean(),
                             (diff > 1e-9).sum(), len(diff), *folds])
    columns = "metric site ref P6 reference delta positive n fold0 fold1 fold2 fold3".split()
    return pd.DataFrame(rows, columns=columns), pd.concat(people, ignore_index=True)


if __name__ == "__main__":
    with np.load(HERE/"classes.npz") as votes:
        assert len(votes.files) == len(ARMS)*len(PAIRS)
        data = measure(pd.read_csv(HERE/"index.csv.gz"), votes, ARMS)
    summary, people = summarize(data)
    print(summary[summary.ref=="LS10"].round(3).to_string(index=False))
    data.to_csv(HERE/"replicas.csv.gz", index=False)
    people.to_csv(HERE/"people.csv", index=False)
    summary.to_csv(HERE/"summary.csv", index=False)
