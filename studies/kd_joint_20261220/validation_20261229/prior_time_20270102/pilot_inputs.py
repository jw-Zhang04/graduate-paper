"""Re-use the fixed student stream and the locked six-axis OOF tree recipe."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
V = HERE.parent
sys.path.insert(0,str(V))
from perf3_run import vt, mech, tc, base, torch, schedule, obj
from validation_20261229.transfer_review_20270102.wave_regression import timing, signals

OUT = vt.RUN/HERE.name
DATA = ('MOT','WISDM','AICOS')
SEEDS = (9101,9201)
EXTRA = (9102,9103,9202,9203)
N = 1200


def temporal(six):
    a,g = torch.from_numpy(six).transpose(1,2).split(3,dim=1)
    h,q = signals(a,g)
    turn = torch.nn.functional.normalize(a,dim=1,eps=1e-9).diff(dim=2).square().sum(1)
    return timing(h,q).numpy(),timing(h,turn).numpy()


def stream(t,x,h,s):
    return schedule(tc.streams(x,h,s,N,t.y.nunique()),N)


def prepare(ds,seeds=SEEDS):
    d,raw,x,ev,query = vt.load(ds)
    targets,acc = temporal(raw)
    assert np.isfinite(targets).all() and np.isfinite(acc).all()
    if seeds==SEEDS:
        np.savez(OUT/f'{ds}_data.npz',x=x.numpy(),query=query.numpy(),J=targets,A=acc)
        d.to_csv(OUT/f'{ds}_d.csv.gz',index=False)
        ev.to_csv(OUT/f'{ds}_ev.csv.gz',index=False)
    else:
        with np.load(OUT/f'{ds}_data.npz') as ref:
            np.testing.assert_array_equal(ref['x'],x.numpy())
            np.testing.assert_array_equal(ref['query'],query.numpy())
    for h in vt.FOLDS:
        keep=d.fold.ne(h).to_numpy()
        t=d[keep].reset_index(drop=True)
        assert not set(t.person)&set(ev.person[ev.fold==h])
        six,train=raw[keep],x[keep]
        sub=vt.partition(ds,t)
        ref=pd.read_csv(vt.RUN/f'pool_{ds}_{h}.csv').set_index('person')
        np.testing.assert_array_equal(sub,ref.teacher_sub.loc[t.person])
        for v in vt.FOLDS:
            assert set(t.person[sub==v]).isdisjoint(t.person[sub!=v])
        f=vt.ce.train.teacher_features(six)
        use=pd.read_csv(V/'teacher_lock.csv').set_index(['ds','h']).loc[(ds,h),'use_extra']
        extra=vt.view(six,train,t.y.nunique(),40+h,24800) if use else None
        with ThreadPoolExecutor(4) as exe:
            nets=list(exe.map(lambda v:vt.fit_tree(t,sub,f,extra,v,64),vt.FOLDS))
        for s in seeds:
            if (OUT/f'{ds}_{h}_{s}_inputs.npz').exists():continue
            batches=stream(t,train,h,s)
            ids,wave,err=vt.transformed(six,h,s,batches)
            np.testing.assert_array_equal(ids,batches[1][0].cpu().numpy().ravel())
            j,a=temporal(wave)
            feats=vt.ce.train.teacher_features(wave)
            del wave
            e=np.full((len(ids),t.y.nunique()),np.nan,'f')
            for v,net in enumerate(nets):
                take=sub[ids]==v
                e[take]=vt.ce.train.soften(net.predict_proba(feats[take]).astype('f'))
            del feats
            key=('Prior6',.1)
            q=obj.generalized_targets(t,ids.reshape(N,96),{6:e},t.person.values,[key])[key]
            y=t.y.values[ids]
            matrix=np.stack([q[np.flatnonzero(y==c)[0]] for c in range(q.shape[1])])
            np.testing.assert_array_equal(q,matrix[y])
            assert np.isfinite(j).all() and np.isfinite(a).all()
            path=OUT/f'{ds}_{h}_{s}_inputs.npz'
            temp=path.with_suffix('.pending.npz')
            np.savez(temp,ids=ids,J=j,A=a,prior=matrix,err=err)
            temp.replace(path)
            print(path.name,flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    base.setup()
    if len(sys.argv)==2:
        assert sys.argv[1] in DATA[:2]
        prepare(sys.argv[1],EXTRA)
    else:
        for ds in DATA:prepare(ds)
