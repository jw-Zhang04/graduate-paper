"""Sensitivity diagnostics for dependent inner scores. No null tests."""
import pandas as pd
import numpy as np
from summarize import HERE, KEY, read


def audit(ds):
    d,old = read(ds)
    end = d[d.quarter==4].pivot(index=KEY+["width","arm"],columns=["epochs","lr","dropout"],values="F1")
    assert end.shape[0]==d.person.nunique()*6*3*3
    ref = end[24,.003,.15]
    q3 = d.query("quarter==3 and epochs==24 and lr==.003 and dropout==.15").set_index(KEY+["width","arm"]).F1
    diffs = {"24-8":ref-end[8,.003,.15],"lr003-001":ref-end[24,.001,.15],
             "end-q3":ref-q3,"drop0-15":(end[24,.003,0]-ref).loc[lambda x:x.index.get_level_values("width")==.5]}
    prev = old[old.steps==1200].set_index(KEY+["arm"]).F1
    diffs["new-old1200"] = ref.xs(1,level="width",drop_level=False)-prev.reindex(
        ref.xs(1,level="width").index).values
    for term,x in diffs.items():
        assert np.isfinite(x).all()
        for (width,arm),z in x.groupby(level=["width","arm"]):
            v = z.reset_index(name="delta")
            per = v.groupby("person").delta.mean()
            assert v.groupby("person").size().eq(6).all()
            assert abs(per.mean()-v.delta.mean())<1e-10
            # After omitting training fold i, exposure varies from two to six rows per person.
            removed = []
            for i in range(4):
                kept = v[(v.h==i)|(v.v==i)].groupby("person").delta
                assert set(kept.size()) == {2,6} and kept.ngroups == len(per)
                removed.append(kept.mean().mean())
            seeds = v.groupby("seed").delta.mean()
            yield ds,width,arm,term,per.mean(),*seeds,min(removed),max(removed),(per>0).sum(),len(per)


if __name__=="__main__":
    out=pd.DataFrame([r for ds in ["KU","MOT","WISDM","AICOS"] for r in audit(ds)],
        columns="ds width arm contrast mean seed1 seed2 omit_fit_fold_min omit_fit_fold_max up n".split())
    out.to_csv(HERE/"sensitivity.csv",index=False,float_format="%.6f")
    print(out.groupby(["contrast","ds"])["mean"].mean().unstack().round(3))
    print(out.assign(pos=out["mean"]>0,both=(out.seed1>0)&(out.seed2>0),
                     omit=out.omit_fit_fold_min>0).groupby("contrast")[["pos","both","omit"]].sum())
