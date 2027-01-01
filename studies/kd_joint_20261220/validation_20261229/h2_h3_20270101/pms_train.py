"""Only add M to the original 1200-step protocol. Never write to the original runs."""
import sys
from pathlib import Path
from time import perf_counter
D = Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from perf3_run import vt, mech, tc, base, torch, schedule, SEEDS, FOLDS, DATA, ThreadPoolExecutor
from controlled import rows
import numpy as np
import pandas as pd

OUT = vt.RUN / D.name / 'pms'
N = 1200


def goals(t, ids, e, owner, replay):
    targets, stats = {}, []
    for a in (3,6):
        z = mech.labels(t,ids,e[a],owner)
        p,s = z['Prior'].astype(float),z['SFixed'].astype(float)
        fr,w,one,_ = rows(t,ids,e[a])
        g = fr.assign(person=owner[ids.ravel()]).groupby(['person','y']).ngroup().to_numpy()
        b = (s*(1-one)).sum(1)
        rho = p*(1-one)
        rho /= rho.sum(1,keepdims=True)
        m = ((1-b[:,None])*one+b[:,None]*rho).astype('float32')
        assert m.min()>0 and b.max()<=.500001
        np.testing.assert_allclose(m.sum(1,dtype=float),1,atol=1e-7,rtol=0)
        mass_err = np.max(abs((m*(1-one)).sum(1)-b))
        mean_err = np.max(abs(tc.total(m-p,g,w)/np.bincount(g,w)[:,None]))
        assert max(mean_err,mass_err)<1e-7
        targets[f'M{a}'] = m
        if replay:
            targets[f'Prior{a}'] = z['Prior']
            targets[f'SFixed{a}'] = z['SFixed']
        # Aggregate by true class and competing class over actual augmented presentations.
        y = fr.y.to_numpy()
        for c in range(one.shape[1]):
            i = y==c
            wt = w[i]/w[i].sum()
            v = b[i]
            hi = v>=.15
            for r in range(one.shape[1]):
                if r==c: continue
                delta = s[i,r]-m[i,r]
                stats.append(dict(axis=a,y=c,rival=r,mean_err=mean_err,mass_err=mass_err,
                    b_mean=wt@v,b_sd=np.sqrt(wt@(v-wt@v)**2),b_hi=wt@hi,hi_mass=(wt@(v*hi))/(wt@v),
                    prior=wt@p[i,r],M_abs=wt@abs(m[i,r]-p[i,r]),S_abs=wt@abs(delta),
                    S_hi=wt@(delta*hi),S_lo=wt@(delta*~hi)))
    return targets,stats


def pool(ds,h,d,raw,x,ev):
    keep = d.fold.ne(h).to_numpy()
    t = d[keep].reset_index(drop=True)
    assert set(t.person).isdisjoint(ev.person[ev.fold==h])
    sub = vt.partition(ds,t)
    old = pd.read_csv(vt.RUN/f'pool_{ds}_{h}.csv').set_index('person')
    np.testing.assert_array_equal(sub,old.teacher_sub.loc[t.person])
    six,train = raw[keep],x[keep]
    f = vt.ce.train.teacher_features(six)
    owner = tc.groups(t.assign(fold=sub),f[:,:32],DATA.index(ds))['Signal']
    mixed = pd.read_csv(vt.HERE/'teacher_lock.csv').set_index(['ds','h']).loc[(ds,h),'use_extra']
    extra = vt.view(six,train,t.y.nunique(),40+h,24800) if mixed else None
    with ThreadPoolExecutor(4) as executor:
        jobs = {(j,c):executor.submit(vt.fit_tree,t,sub,f,extra,j,c) for j in FOLDS for c in (32,64)}
        models = {key:job.result() for key,job in jobs.items()}
    return t,train,six,sub,owner,models


def fit(ds,h,seed,train_pool,v,test):
    start = perf_counter()
    t,train,six,sub,owner,models = train_pool
    k = t.y.nunique()
    sched = schedule(tc.streams(train,h,seed,N,k),N)
    ids = sched[1][0].cpu().numpy()
    e = mech.score_stream(t,sub,models,six,h,seed,sched)
    q,stats = goals(t,ids,e,owner,seed==9101)
    name = f'{ds}_{h}_{seed}'
    print(name,'targets',round(perf_counter()-start,1),flush=True)
    result = dict(person=v.person.to_numpy(),y=v.y.to_numpy())
    replay = []
    for width in (1,2):
        run = sched if width==1 else schedule(tc.streams(train,h,seed,N,k,width=2),N)
        assert all(torch.equal(run[1][i],sched[1][i]) for i in (0,1,3))
        weights,z,_,_ = tc.solve(train,t,test,h,seed,N,q,presentations=run,width=width,criterion=base.soft_ce)
        with np.load(mech.path(ds,h,seed,N,width)) as old:
            for field in ('person','y'):
                np.testing.assert_array_equal(result[field],old[field])
            for arm,val in z.items():
                assert np.isfinite(val).all() and val.shape==(len(v),k)
                if arm.startswith('M'):
                    result[f'{arm}_w{width}'] = val
                else:
                    err = abs(val-old[arm]).max()
                    flips = (val.argmax(1)!=old[arm].argmax(1)).sum()
                    assert err<1e-4 and flips==0,(name,width,arm,err,flips)
                    replay.append(dict(width=width,arm=arm,max_error=err,flips=flips))
        if seed==9101:
            torch.save(weights,OUT/f'{name}_w{width}.pt')
    if replay:
        pd.DataFrame(replay).to_csv(OUT/f'{name}_replay.csv',index=False)
    pd.DataFrame(stats).to_csv(OUT/f'{name}_targets.csv',index=False)
    tmp = OUT/f'{name}.tmp.npz'
    np.savez_compressed(tmp,**result)
    tmp.replace(OUT/f'{name}.npz')
    print(name,'done',round(perf_counter()-start,1),flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    for ds in ('AICOS','MOT'):
        d,raw,x,ev,query = vt.load(ds)
        for h in FOLDS:
            missing = [s for s in SEEDS if not (OUT/f'{ds}_{h}_{s}.npz').exists()]
            if not missing: continue
            train_pool = pool(ds,h,d,raw,x,ev)
            mask = ev.fold.eq(h).to_numpy()
            for s in missing:
                fit(ds,h,s,train_pool,ev[mask],query[mask].cuda())


if __name__=='__main__':
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
    torch.cuda.synchronize()
    print('PMS complete',flush=True)
