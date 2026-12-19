"""Use a different CE seed to define opportunities for the paired comparison."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from source_audit import cached_features
from partitions import SEEDS, GRID, head, split_indices, summary
from regroup import OUT, SCHEMES, read_corrected
from collect import predictions


def main():
    d,table=read_corrected()
    x,y=cached_features(d),d.label.to_numpy()
    hints=pd.read_csv(OUT/"hints.csv.gz",float_precision="round_trip")
    teacher_scores=pd.read_csv(OUT/"teachers.csv")
    scores=predictions(OUT,"primary")
    rows,checks=[],[]
    for s in SCHEMES:
        for f in range(4):
            tr,va=split_indices(d,table,s,f)
            sub=hints[(hints.scheme==s)&(hints.fold==f)&~hints.inner]
            assert np.array_equal(sub.row,tr)
            with threadpool_limits(limits=20,user_api="blas"):
                z=head(x,y,tr,np.r_[tr,va])
            targets=sub[["raw","flip"]].to_numpy()
            np.testing.assert_array_equal(z[:len(tr)].astype("f4"),targets.astype("f4"))
            validation=z[len(tr):]
            t=validation[:,0]
            teacher=(t>0)==y[va]
            old=teacher_scores.query("scheme==@s and fold==@f and not inner and subset=='val'").iloc[0]
            info=summary(y[va],validation)
            for name,value in info.items():
                np.testing.assert_allclose(old[name],value,rtol=0,atol=1e-12)
            checks.append(pd.DataFrame(dict(scheme=s,fold=f,row=va,teacher_margin=t,
                                            teacher_correct=teacher)))
            for i,seed in enumerate(SEEDS):
                other=SEEDS[(i+1)%len(SEEDS)]
                def match(k,arm):
                    ids,m=scores[s,f,k,k,arm]
                    assert np.array_equal(ids,va)
                    return (m>0)==y[va]
                ce=match(seed,"ce")
                kd=match(seed,"kd")
                ref=match(other,"ce")
                for j,epoch in enumerate(GRID):
                    for rule,base in (("same_seed",ce[j]),("other_seed",ref[j])):
                        for teach in (False,True):
                            for correct in (False,True):
                                use=(teacher==teach)&(base==correct)
                                rows.append(dict(scheme=s,fold=f,seed=seed,epoch=epoch,
                                    reference=rule,teacher_correct=teach,reference_correct=correct,
                                    n=int(use.sum()),ce_correct=int((ce[j]&use).sum()),
                                    kd_correct=int((kd[j]&use).sum()),
                                    rescued=int((~ce[j]&kd[j]&use).sum()),lost=int((ce[j]&~kd[j]&use).sum())))
    df=pd.DataFrame(rows)
    assert (df.rescued-df.lost==df.kd_correct-df.ce_correct).all()
    assert df.groupby(["epoch","reference"]).n.sum().eq(924*5*len(SEEDS)).all()
    df.to_csv(OUT/"teacher_decisions.csv.gz",index=False)
    pd.concat(checks).to_csv(OUT/"teacher_validation.csv.gz",index=False)
    z=df.groupby(["epoch","reference","teacher_correct","reference_correct"])[
        ["n","ce_correct","kd_correct","rescued","lost"]].sum()
    z["net_delta"]=(z.kd_correct-z.ce_correct)/z.n
    z.to_csv(OUT/"teacher_opportunities.csv")
    print(z.loc[30].round(5).to_string())


if __name__=="__main__":
    main()
