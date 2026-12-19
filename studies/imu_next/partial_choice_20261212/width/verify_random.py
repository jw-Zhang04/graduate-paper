"""Audit the first two random split pairs from cached sensor blocks, independently of random_train."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from verify_width import HERE, ROOT, WIDTHS, METHODS, inputs, matrix, replay

SPLITS = (4101,4102)
MODES = ("row","record")
RULES = ("exact","unfiltered","unique","exact_or_unique","exact_or_bidir")
equal = np.testing.assert_array_equal


def singleton(x):
    _,ids,n = np.unique(x,return_inverse=True,return_counts=True)
    return n[ids]==1


def audit_pairs(ref,qry):
    # Compare every query against every training row. Row keys cover all 52 columns.
    _,code = np.unique(np.vstack([ref,qry]),axis=0,return_inverse=True)
    exact = np.equal.outer(code[len(ref):],code[:len(ref)])
    raw = np.zeros(exact.shape,np.uint8)
    fwd,rev = raw.copy(),raw.copy()
    for channel in range(13):
        def matches(j):
            match = np.equal.outer(qry[:,j],ref[:,j])
            return match,match & singleton(ref[:,j])[None,:],match & singleton(qry[:,j])[:,None]
        low,high = matches(26+channel),matches(39+channel)
        for i,s in enumerate((raw,fwd,rev)):
            s += low[i] | high[i]
    return (exact,raw>=2,fwd>=2,exact | (fwd>=2),exact | (fwd>=2) | (rev>=2))


def verify(dev,data,split):
    with np.load(HERE/"predictions"/f"random_{split}.npz") as z:
        for key,val in (("record",dev.record),("widths",WIDTHS),("methods",METHODS),("modes",MODES),
                        ("split",split),("model_seeds",[split+1000,split+2000]),("rules",RULES)):
            equal(z[key],val)
        flags,pred,train_f1,folds = (z[k] for k in ("flag","pred","train_f1","folds"))
    assert pred.shape == (2,3,2,3,1746) and 0<=pred.min()<=pred.max()<15
    assert flags.shape == (3,1746,5) and train_f1.shape == (2,3,2,3,3) and np.isfinite(train_f1).all()
    # The inverse permutation gives the rank before assigning thirds.
    for m,mode in enumerate(MODES):
        n = (1746,582)[m]
        rank = np.argsort(np.random.default_rng(split).permutation(n))
        fold = np.repeat(rank//(n//3),1746//n)
        equal(folds[m],fold)
        equal(np.bincount(fold),[582]*3)
        if mode=="record":
            equal(fold,np.repeat(fold[::3],3))
        for f in range(3):
            tr,te = (np.flatnonzero(x) for x in (fold!=f,fold==f))
            equal(np.sort(np.r_[tr,te]),np.arange(1746))
            it,st = np.divmod(tr,3)
            iq,sq = np.divmod(te,3)
            n_train = np.bincount(it,minlength=582)[iq]
            assert np.all(n_train<=2)
            if mode=="record":
                assert not n_train.any() and len(np.unique(iq))==194
            else:
                equal(n_train==0,np.all(fold.reshape(582,3)==f,axis=1)[iq])
            y = dev.class_id.to_numpy()[it]
            for h,width in enumerate(WIDTHS):
                base = dict(split=split,mode=mode,panel=f,width=width,
                            train_windows=len(tr),test_windows=len(te),train_classes=len(np.unique(y)),
                            train_records=len(np.unique(it)),test_records=len(np.unique(iq)),
                            unseen_record_windows=int((n_train==0).sum()),
                            one_sibling=int((n_train==1).sum()),two_siblings=int((n_train==2).sum()),
                            held_people=len(set(dev.person.iloc[iq])-set(dev.person.iloc[it])))
                if mode=="row":
                    audio = data[1][h]
                    pairs = audit_pairs(audio[it,st],audio[iq,sq])
                    hits = np.column_stack([p.any(axis=1) for p in pairs])
                    equal(hits,flags[h,te])
                    shared = np.equal.outer(iq,it)
                    equal(shared.sum(axis=1),n_train)
                    equal(hits[:,0],(width==257)&(n_train>0))
                    true_overlap = (width!=84)&(n_train>0)
                    base.update(flags_checked=hits.size,flag_errors=int((hits!=flags[h,te]).sum()),
                                exact=int(hits[:,0].sum()),exact_or_bidir=int(hits[:,-1].sum()),
                                positive_windows=int(true_overlap.sum()),
                                bidir_missed=int((true_overlap & ~(pairs[-1]&shared).any(axis=1)).sum()),
                                bidir_wrong_record=int((pairs[-1]&~shared).any(axis=1).sum()))
                if f==0:
                    # Sample all three treatments and both model seeds across widths and splits.
                    u,k = (h+m+split-4101)%3,(h+split-4101)%2
                    seed = split+1000*(k+1)
                    x,t = matrix(data,it,st,h,u),matrix(data,iq,sq,h,u)
                    base.update(replay(x,y,t,pred[m,h,k,u,te],train_f1[m,h,k,u,f],f,h,u,seed))
                yield base


def main(cache):
    folder = cache/ROOT.name
    dev = pd.read_csv(ROOT/"records.csv").query("part=='dev'").reset_index(drop=True)
    source = pd.read_csv(folder/"manifest.csv").query("part=='dev'")
    data = inputs(folder,"dev",dev,source)
    rows = [r for split in SPLITS for r in verify(dev,data,split)]
    table = pd.DataFrame(rows)
    fits = table.dropna(subset=["method"])
    assert len(table)==36 and len(fits)==12
    table.to_csv(HERE/"verification_random.csv",index=False,float_format="%.12g")
    print(len(fits),"fits,",fits.test_windows.sum(),"predictions,",int(fits.prediction_errors.sum()),
          "differences, max training F1 error",fits.train_f1_error.max())
    print("Flag checks",int(table.flags_checked.sum()),"differences",int(table.flag_errors.sum()))
    print(table.query("mode=='row'").groupby(["split","width"])[
        ["unseen_record_windows","exact","exact_or_bidir","bidir_missed","bidir_wrong_record"]].sum())


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("cache",type=Path)
    with threadpool_limits(limits=1):
        main(parser.parse_args().cache)
