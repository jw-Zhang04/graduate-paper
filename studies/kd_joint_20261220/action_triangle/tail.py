"""Post-hoc location of the new errors, ranked by held-out CE from the other five seeds."""
from common import np, pd, original, frames, RESULT, DS, SEEDS, FOLDS, classes
from decisions import describe, INDEX


def margin(z, mapping):
    s = z[:, mapping == 1].ravel() - z[:, mapping != 1].max(1)
    assert np.all(s != 0)
    np.testing.assert_array_equal(s > 0, mapping[z.argmax(1)] == 1)
    return s


def main():
    data = []
    for ds in DS:
        _, test = frames(ds)
        m = classes(ds)
        for h in FOLDS:
            t = test[test.fold == h].reset_index(drop=True)
            base = [original(ds, h, s) for s in SEEDS]
            scores = np.stack([margin(v["CE"], m) for v in base])
            for teacher in ["tree", "deep"] if ds == "WISDM" else ["tree"]:
                for j, s in enumerate(SEEDS):
                    hardness = np.delete(scores, j, axis=0).mean(0)
                    z = base[j] if teacher == "tree" else original(ds, h, s, teacher)
                    with np.load(RESULT / "fit" / ds / f"fold{h}_{s}.npz") as path:
                        z["S"] = path[teacher + "_S"]
                        z["N"] = path[teacher + "_N"]
                    score = {k: margin(v, m) for k, v in z.items()}
                    for u, g in t[m[t.y] == 2].groupby("person"):
                        i = g.index.to_numpy()
                        ordered = i[np.argsort(-hardness[i], kind="stable")]
                        # Fractional boundary makes this exactly a fifth even with different window counts.
                        w = np.clip(len(i) / 5 - np.arange(len(i)), 0, 1)
                        assert abs(w.sum() / len(i) - 0.2) < 1e-12
                        for tag, r in [("near", w), ("rest", 1 - w), ("all", np.ones(len(i)))]:
                            avg = lambda a: np.average(a[ordered], weights=r)
                            row = {k: 100 * avg(v > 0) for k, v in score.items()}
                            a, b = score["E"], score["PG"]
                            row.update(
                                added=100 * avg((a > 0) & (b < 0)),
                                removed=100 * avg((a < 0) & (b > 0)),
                                margin=avg(a - b),
                                base_score=avg(hardness),
                            )
                            row["change"] = row["E"] - row["PG"]
                            row["stair_source"] = (row["S"] - row["PG"] + row["E"] - row["N"]) / 2
                            row["other_source"] = row["change"] - row["stair_source"]
                            assert abs(row["added"] - row["removed"] - row["change"]) < 1e-10
                            data.append(
                                dict(ds=ds, h=h, person=u, seed=s, teacher=teacher, group=tag, **row)
                            )
    a = pd.DataFrame(data)
    a.to_csv(RESULT / "tail_people.csv.gz", index=False)
    rows = []
    ref = (
        pd.read_csv(RESULT / "contrasts.csv")
        .query("metric=='SR' and pair=='E-PG'")
        .set_index(["ds", "teacher"])
    )
    for (ds, teacher), d in a.groupby(["ds", "teacher"]):
        blocks = {g: s.set_index(INDEX).sort_index().select_dtypes("number") for g, s in d.groupby("group")}
        np.testing.assert_allclose(0.2 * blocks["near"] + 0.8 * blocks["rest"], blocks["all"], atol=1e-6)
        assert abs(blocks["all"].change.mean() - ref.loc[(ds, teacher), "mean"]) < 1e-9
        blocks["near-rest"] = blocks["near"] - blocks["rest"]
        for name, block in blocks.items():
            for col in block:
                rows.append(describe(block[col], ds=ds, teacher=teacher, group=name, metric=col))
    t = pd.DataFrame(rows)
    t.to_csv(RESULT / "tail.csv", index=False)
    print(
        t.pivot(index=["ds", "teacher", "group"], columns="metric", values="mean")[
            ["CE", "PG", "E", "change", "stair_source", "other_source", "added", "removed", "margin"]
        ]
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
