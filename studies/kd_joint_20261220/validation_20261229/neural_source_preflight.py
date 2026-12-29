"""Real KU/MOT source-only eligibility check; never fits a model or reads query predictions."""
import json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from validation_20261229 import neural_oof as nf,teachers as vt

def check():
    out={}
    for ds in ("KU","MOT"):
        d,raw,x,ev,query=vt.load(ds)
        assert ev.person.to_numpy().dtype.kind in "iu"
        assert set(d.y)==set(range(6))
        table=[]
        for h in vt.FOLDS:
            keep=d.fold.ne(h).to_numpy(); v=ev[ev.fold.eq(h)]
            t=d[keep].reset_index(drop=True); xx=raw[keep]
            sub=vt.partition(ds,t); m=nf.check_mags(nf.source_mags(xx))
            ident=nf.identity(ds,t,xx,sub,"cpu")
            assert set(v.person).isdisjoint(t.person)
            minsd=float("inf"); minclass=None
            for ex in nf.EXCLUDE:
                fit=~np.isin(sub,ex); train=t[fit]
                assert set(train.y)==set(range(6)) and set(train.person).isdisjoint(t.person[~fit])
                w=nf.hist.weights(train); l=np.log(m[fit]).astype("f8")
                mu=np.average(l,axis=0,weights=w); sd=np.sqrt(np.average((l-mu)**2,axis=0,weights=w))
                assert (sd>1e-12).all() and np.isfinite(sd).all()
                minsd=min(minsd,float(sd.min()))
                n=int(train.groupby("y").size().min()); minclass=n if minclass is None else min(minclass,n)
            table.append(dict(outer=h,source_people=t.person.nunique(),held_people=v.person.nunique(),
              source_windows=len(t),held_eval_windows=len(v),subfold_people=[int(t.person[sub==j].nunique()) for j in vt.FOLDS],
              source_subjects_disjoint=True,min_fitclass_windows=minclass,min_fit_sensor_logRMS_sd=minsd,
              source_cpu_fingerprint=ident["fingerprint"]))
        out[ds]=table
        print(ds,"4 held-person pools checked; no model fitted",flush=True)
    dest=HERE/"runs"/"neural"/"source_preflight.json"
    nf.json_write(dest,{"protocol":"frozen stage4: source eligibility, not results","libraries":out,
                        "outer_pools":8,"paired_templates":80,"student_predictions":0})
    print(str(dest))
if __name__=="__main__": check()
