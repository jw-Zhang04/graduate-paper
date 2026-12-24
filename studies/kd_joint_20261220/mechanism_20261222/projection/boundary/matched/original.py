"""Sensitivity check at the previous original budgets. No new student models."""
import numpy as np
import pandas as pd
from reference import reference
from matched_score import DATA, HERE, score, manifest, METRICS, effects
from score_boundary import reference as previous_rivals


def replay(ds,refs):
    ref,raw = reference(ds,None)
    frame = manifest(ds)
    ok,r = previous_rivals(ds, frame,refresh=True)
    refs[ds+"_direct"] = raw
    if ds=="AICOS":
        refs["AICOS_rivals"] = r
    np.testing.assert_array_equal(ok,np.isfinite(ref[:,0]))
    y = frame.y.values[ok]
    k = ref.shape[1]
    true = ref[ok][np.arange(len(y)),y]
    rivals = ref[ok] - true[:,None]*(k*np.eye(k)[y]-1)/(k-1)
    np.testing.assert_allclose(rivals,r[ok],rtol=0,atol=1e-7)
    return score(ds,None,ref,raw)[0]


if __name__=="__main__":
    refs = {}
    scores = pd.concat([replay(ds,refs) for ds in DATA],ignore_index=True)
    assert len(scores)==112*6*3 and scores.paired.sum()==38091*18
    summary = effects(scores)
    f = summary.query("ds=='mean' and metric=='F1'").set_index("pair").delta
    np.testing.assert_allclose([f["P2-LS10"],f["P2-Fold"]],[-.233,.226],atol=.0006)
    np.savez_compressed(HERE/"old_offline.npz",**refs)
    scores.groupby(["ds","arm"])[METRICS].mean().to_csv(HERE/"original_levels.csv")
    summary.to_csv(HERE/"original_effects.csv",index=False)
    print(summary[summary.ds=="mean"].round(5).to_string(index=False))
