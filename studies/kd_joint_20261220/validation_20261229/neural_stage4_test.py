"""CPU-only synthetic tripwires; never reads real held-person outcomes or writes production caches."""
import argparse, json, sys, tempfile
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE.parent))
from validation_20261229 import neural_oof as nf, neural_stage4 as run
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax

def check():
    run.configure("cpu")
    rng=np.random.default_rng(750011)
    p=np.repeat(np.arange(101,113),6); y=np.tile(np.arange(6),12)
    t=pd.DataFrame(dict(person=p,y=y,fold=(p-101)%3))
    raw=rng.normal(0,1,(len(t),100,6)).astype("float32")
    # Distinct magnitudes vary within as well as between each person's classes.
    raw*=np.exp(rng.uniform(-1.,1.,(len(t),1,6))).astype("float32")
    sub=nf.partition("KU",t)
    # Source fingerprint must be sensitive to observations and partition changes.
    ident=nf.identity("KU",t,raw,sub,"cpu")
    changed=raw.copy(); changed[0,0,0]+=.3
    assert ident["fingerprint"]!=nf.identity("KU",t,changed,sub,"cpu")["fingerprint"]
    # Two independent runs with the exact same source must initialize and fit identically.
    fit=nf.pair_fit
    a=fit(t,raw,5201,steps=2); b=fit(t,raw,5201,steps=2)
    for ax in (3,6):
        for k,v in a["axis"+str(ax)].items(): assert torch.equal(v,b["axis"+str(ax)][k])
    mags=nf.check_mags(nf.source_mags(raw)); pair=nf.hydrate(a,"cpu")
    one=nf.predict(pair,raw,mags,"cpu"); two=raw.copy(); two[:,:,3:]*=-1.7
    other=nf.predict(pair,two,nf.source_mags(two),"cpu")
    np.testing.assert_array_equal(one[3],other[3])
    assert not np.array_equal(one[6],other[6])
    # A retained triple teacher and every calibration double teacher are independently fit;
    # two updates are a test-only speed bound. TemporaryDirectory is not the production cache.
    with tempfile.TemporaryDirectory(prefix="stage4-synth-") as temp, patch.object(nf,"TSTEPS",2),          patch.object(nf,"pair_fit",side_effect=lambda t,r,s,d: fit(t,r,s,d,steps=2)):
        models,T,folder=nf.prepare("KU",t,raw,sub,"cpu",Path(temp))
        assert len(list(folder.glob("exclude_*.pt")))==10
        assert len(T)==4 and all(set(x)=={3,6} for x in T.values())
        report=json.loads((folder/"temperatures.json").read_text(encoding="utf8"))
        for j in nf.FOLDS:
            v=report["subfolds"][str(j)]
            assert not set(v["scored_people"])&set(v["fit_people"])
            assert set(v["scored_people"])==set(map(str,np.unique(p[sub==j])))
            for ax in nf.AXES:
                assert v[str(ax)]["cal_nll"]<=v[str(ax)]["pre_nll"]+1e-12
                assert v[str(ax)]["n"]==np.sum(sub!=j)
            for e in folder.glob("exclude_*.pt"):
                st=torch.load(e,map_location="cpu",weights_only=True)["identity"]
                if j in st["excluded_subs"]:
                    assert set(st["fit_people"]).isdisjoint(v["scored_people"])
        # A pre-existing cache is honored; repeated calls do not rerun fits.
        with patch.object(nf,"pair_fit",side_effect=AssertionError("unexpected refit")):
            models2,T2,p2=nf.prepare("KU",t,raw,sub,"cpu",Path(temp))
            assert T2==T and p2==folder
        # Exact view reconstruction uses the original student's RNG and normalized acceleration.
        norm=nf.hist.signals(raw)[0][0]
        key,seed=40,24101
        ids,views,states=nf.replay_inputs(norm,key,seed,2,6)
        init=nf.Student("motion",6); sched=(init,(ids,views,None,None),None)
        cal,native,err=nf.stream_probabilities(raw,sub,models,T,key,seed,sched,"cpu",block=1)
        assert err<2e-5
        # Compare directly against legacy paired transformation for every scored presentation.
        from validation_20261229.teachers import transformed
        orig,waves,_=transformed(raw,key,seed,sched)
        np.testing.assert_array_equal(orig,ids.numpy().ravel())
        for j in nf.FOLDS:
            choose=sub[orig]==j
            z=nf.predict(models[j],waves[choose],mags[orig[choose]],"cpu")
            for ax in nf.AXES:
                np.testing.assert_allclose(native[ax][choose],softmax(z[ax].astype("float64")/2.,axis=1),rtol=2e-6,atol=2e-7)
                np.testing.assert_allclose(cal[ax][choose],softmax(z[ax].astype("float64")/(2*T[j][ax]),axis=1),rtol=2e-6,atol=2e-7)
                q=native[ax][choose]**2; q/=q.sum(1,keepdims=True)
                np.testing.assert_allclose(q,softmax(z[ax],axis=1),rtol=2e-6,atol=2e-7)
        assert len(run.ARMS)==len(set(run.ARMS))==12
        # Independent row-balanced NLL minimum and duplicate-window/person reweighting test.
        z=rng.normal(size=(12,6)); labels=rng.integers(0,6,size=12); people=np.repeat([1,2,3],4)
        a,_=nf.fit_temperature(z,labels,people)
        take=np.r_[np.arange(12),0,1,2,3]
        b,_=nf.fit_temperature(z[take],labels[take],people[take])
        np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-8)
        # Verify-only fixture (compressed logits, mandatory metadata, correct global row IDs).
        v=t.iloc[:6]; row=np.arange(17,23)
        evidence=dict(row=row,person=v.person.to_numpy(),y=v.y.to_numpy(),**{name:z[:6].astype("f4") for name in run.ARMS})
        fixture=Path(temp)/"fixture.npz"
        nf.npz_write(fixture,**evidence)
        nf.json_write(fixture.with_suffix(".json"),dict(ds="KU",h=0,seed=9101,steps=1200,width=1,arms=run.ARMS,
            output_digest=run.shard_digest(evidence),runner_fingerprint=run.runner_fingerprint()))
        assert run.verify_existing(fixture,"KU",0,9101,1200,1,row,v)
        try: run.verify_existing(fixture,"KU",0,9101,1200,1,row+1,v)
        except AssertionError: pass
        else: raise AssertionError("misaligned rows accepted")
    print(json.dumps(dict(test="stage4_cpu_synthetic",fitted_pairs=10,augmented_views=192,expected_arms=12,
                         max_abs_acc_replay=err,source_fingerprint=ident["fingerprint"],status="pass")))

if __name__=="__main__": check()
