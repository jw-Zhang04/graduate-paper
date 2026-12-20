"""Post-hoc counts by test teacher correctness and the separate H_u comparison."""
from evaluate import OUT, measure, np, pd


def main():
    with np.load(OUT/"predictions.npz") as a, np.load(OUT/"hu.npz") as b:
        seeds,people,y,ref = a["seeds"],a["person"],a["labels"],a["teacher_logits"].astype(float)
        np.testing.assert_array_equal(seeds,b["seeds"])
        z = np.concatenate([a["logits"],b["logits"][:,None]],axis=1).astype(float)
        labels = [*a["methods"],"Hu"]
    strata,paired = [],[]
    for person in np.unique(people):
        ix = people==person
        truth,teacher,pred = y[ix],ref[ix].argmax(1),z[:,:,ix].argmax(-1)
        scores = measure(z[:,:,ix],ref[ix],truth,1)
        for i,seed in enumerate(seeds):
            for A,B in [("E","CE"),("E","H"),("Hu","H"),("E","Hu")]:
                j,k = labels.index(A),labels.index(B)
                new,old = pred[i,j]==truth,pred[i,k]==truth
                header = dict(person=person,seed=seed,contrast=A+"-"+B)
                for correct in (True,False):
                    take = (teacher==truth)==correct
                    lost = old&~new&take
                    strata.append(dict(**header,teacher_correct=correct,n=take.sum(),
                                       fixed=(new&~old&take).sum(),lost=lost.sum(),
                                       lost_same_as_teacher=(lost&(pred[i,j]==teacher)).sum()))
                paired.append(dict(**header,**{field:v[i,j]-v[i,k] for field,v in scores.items()}))
    pairs = pd.DataFrame(paired)
    cols = ["F1","accuracy","matched_conditional_cos","rival_hit","NLL"]
    tab = pairs.set_index(["person","seed","contrast"])[cols]
    np.testing.assert_allclose(tab.xs("E-H",level=2),tab.xs("Hu-H",level=2)+tab.xs("E-Hu",level=2),
                               atol=1e-12,rtol=0)
    counts = pd.DataFrame(strata)
    net = counts.groupby(["person","seed","contrast"])[["fixed","lost"]].sum()
    np.testing.assert_array_equal((net.lost-net.fixed).to_numpy(),pairs.set_index(
        ["person","seed","contrast"]).loc[net.index,"errors"].to_numpy())
    pairs.to_csv(OUT/"mechanism.csv",index=False)
    counts.to_csv(OUT/"teacher_groups.csv",index=False)
    print(pairs.groupby("contrast")[cols].mean().round(5))
    print(counts.groupby(["contrast","teacher_correct"])[["n","fixed","lost","lost_same_as_teacher"]].sum())


if __name__=="__main__":
    main()
