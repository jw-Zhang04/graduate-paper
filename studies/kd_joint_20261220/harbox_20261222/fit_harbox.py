"""Synchronized HARBox fits. No held-out classifier comparison in this script."""
from itertools import combinations
from time import perf_counter
import json

from instructors import (CACHE, OUT, HERE, FOLDS, SEEDS, K, ce, np, pd, softmax, teacher,
                         cuda, dataset, models, key, torch, setup)
from allocation import allocate, appearances, streams, solve, total
from train_pairs import transformed, projection
from run_selection import scores
from fit import Student, predict
from torch.nn import functional as F
from response import contrast, prob

POINTS = (150, 300, 450, 600, 900, 1200)
INNER = (8101,8102,8103)
PANELS = ('deep','tree')
ARMS = ['CE'] + [p+a+w for p in PANELS for a in 'EP' for w in ('25','50')]
PAIRS = ['P','E','V',*[f'R{i}' for i in range(23)],'A']


def quarter(tag,z,i,y,w,q):
    hard=F.cross_entropy(z,y[i],reduction='none')
    soft=-(q[tag][i]*F.log_softmax(z/2,1)).sum(1)
    return (w[i]*(.75*hard+soft)).sum()/w[i].sum(),None


def targets(t, raw, tag, seed, order, nets, trees):
    ids, six, error = transformed(raw, tag, seed, order)
    fold = t.fold.to_numpy()[ids]
    values = {p:np.full((len(ids),K),np.nan,dtype='float32') for p in PANELS}
    with torch.backends.cudnn.flags(enabled=True,deterministic=True,allow_tf32=True):
        for v in nets:
            idx = np.flatnonzero(fold==v)
            for start in range(0,len(idx),4096):
                j = idx[start:start+4096]
                x = six[j]
                gpu = cuda(x)
                preds = [softmax(teacher.predict(net,gpu).astype(float),1) for net in nets[v]]
                values['deep'][j] = ce.train.soften(np.mean(preds,axis=0).astype('float32'))
                values['tree'][j] = ce.train.soften(trees[v].predict_proba(ce.train.teacher_features(x)).astype('float32'))
    assert not torch.backends.cudnn.allow_tf32
    for a in values.values():
        assert np.isfinite(a).all() and a.min()>0 and abs(a.sum(1,dtype=float)-1).max()<2e-7
    return ids,values,error


def train_response(t,g,w,labels,z,training,ids,panel,h,s):
    rows = list(contrast(t.y.to_numpy(),g,w,labels,z,'P',panel=panel,h=h,seed=s))
    batch=ce.weights(training.person.to_numpy(), training.y.to_numpy(),K)[ids].reshape(-1,96)
    wb=(batch/batch.sum(1,keepdims=True)).ravel()/len(batch)
    p=prob(labels['P'])
    for r in rows:
        arm=r['arm']
        q=prob(labels[arm])
        u = z[arm].astype(float)-z['P']
        b=total(q-p,g,wb)/np.bincount(g,wb)[:,None]
        r.update(batch_B=wb@((u*b[g]).sum(1)), batch_H=-wb@(q*np.log(q)).sum(1),
                 batch_K=wb@(q*np.log(q/p)).sum(1), batch_L=wb@((q-p)**2).sum(1))
    return rows


def fit_cell(path,t,ref,held_x,raw,nets,trees,h,seed,outer,verify):
    order=streams(ref,h,seed,max(POINTS),K)
    init,items,rng=order
    items[-1][600:]=.0003
    ids,values,error=targets(t,raw,h,seed,order,nets,trees)
    # Keep the exact training stream for the separately locked DKD comparison.
    stored={'deep':values['deep']}
    if outer:
        stored['tree']=values['tree'][:600*96]
    np.savez_compressed(path.with_suffix('.input.npz'),ids=ids,**stored)
    audit=dict(h=h,seed=seed,outer=outer,view_error=error,gpu=torch.cuda.get_device_name(),
               torch=torch.__version__,cuda=torch.version.cuda,fit_people=sorted(map(int,t.person.unique())),
               windows=len(t),test_windows=len(held_x),min_count=int(np.bincount(ids[:150*96],minlength=len(t)).min()))
    assert audit['min_count']>0
    predictions,diagnostics,responses,scales,opponents,snapshots={},{},[],[],[],{}
    checker=Student('motion',K).cuda()
    def capture(n,name,state,z):
        predictions[f'{name}_{n}']=z
        assert state['conv.1.num_batches_tracked'].item()==n
        if outer and n in (300,600,1200) and name in ARMS:
            checker.load_state_dict(state)
            predictions[f'fit_{name}_{n}']=predict(checker,ref.cuda())
    for n in POINTS:
        ix=ids[:n*96]
        sub=init,[x[:n] for x in items],rng
        p,g,w=appearances(t,ix)
        verify_now=verify and n==600
        def fit(q,name,adjust=False):
            kwargs = dict(criterion=quarter) if adjust else {}
            state,z,seen,check=solve(ref,t,held_x,h,seed,n,q,verify_now,presentations=sub,**kwargs)
            if verify_now:
                assert check['matches_eager']
                audit[name]=check
            return state,z,seen
        state,z,_=fit({'CE':None},'hard')
        capture(n,'CE',state['CE'],z['CE'])
        both={}
        for panel in PANELS:
            e=values[panel][:len(ix)]
            projected,gap=projection(p,e,w)
            diagnostics[f'{panel}_proj_{n}']=float(gap)
            both[panel+'E']=e
            both[panel+'P']=projected
        for suffix in ('25','50'):
            if outer and n==600 and suffix=='50':
                continue
            q={a+suffix:v for a,v in both.items()}
            state,z,_=fit(q,'soft'+suffix,suffix=='25')
            for arm in q:
                capture(n,arm,state[arm],z[arm])
        if not outer or n!=600:
            continue
        from strength.adversary import contrast_target
        for panel in PANELS:
            q,scale,gap=allocate(p,g,w,both[panel+'E'],both[panel+'P'],h,seed)
            assert list(q)==PAIRS
            diagnostics[panel+'_allocation']=float(gap)
            scales.append(scale.assign(panel=panel,h=h,seed=seed))
            x,rec=contrast_target(p,g,w,q,h,seed)
            opponents.append(dict(panel=panel,h=h,seed=seed,**rec))
            if x is not None:
                q['X']=x
            state,z,seen=fit(q,'mechanism_'+panel)
            for arm in q:
                name=panel+arm+('50' if arm in ('P','E') else '')
                capture(n,name,state[arm],z[arm])
                snapshots[name]=state[arm]
            responses.extend(train_response(p,g,w,q,seen,t,ix,panel,h,seed))
    if outer:
        pd.DataFrame(responses).to_csv(path.with_suffix('.response.csv'),index=False)
        pd.concat(scales).to_csv(path.with_suffix('.scales.csv'),index=False)
        pd.DataFrame(opponents).to_csv(path.with_suffix('.opponents.csv'),index=False)
        torch.save(snapshots,path.with_suffix('.pt'))
    assert all(f'{a}_{n}' in predictions for a in ARMS for n in POINTS)
    np.savez_compressed(path.with_suffix('.npz'),**predictions)
    audit.update(diagnostics)
    path.with_suffix('.json').write_text(json.dumps(audit,indent=2)+'\n')


def cell(part, held, seed):
    return CACHE/part/f'fold{key(held)}_{seed}'


def lock(data):
    rows=[]
    for held in combinations(FOLDS,2):
        test=data[data.fold.isin(held)]
        for s in INNER:
            path=cell('inner',held,s)
            info=json.loads(path.with_suffix('.json').read_text())
            assert not info['outer'] and set(info['fit_people']).isdisjoint(test.person)
            with np.load(path.with_suffix('.npz')) as f:
                for arm in ARMS:
                    for n in POINTS:
                        z=f[f'{arm}_{n}']
                        for h in held:
                            v=next(v for v in held if v!=h)
                            m=test.fold==v
                            for rr in scores(z[m],test.y[m].to_numpy(),test.person[m].to_numpy()):
                                rows.append([h,v,s,arm,n,*rr])
    val=pd.DataFrame(rows,columns='h v seed arm step person n F1 NLL acc'.split())
    idx=['h','arm','step']
    assert (val.h!=val.v).all() and not val.duplicated(idx+['person','seed']).any()
    assert val.groupby(idx).size().eq(69*len(INNER)).all()
    av=val.groupby(idx,as_index=False)[['F1','NLL']].mean()
    best=av.sort_values(['F1','NLL','step'],ascending=[False,True,True]).drop_duplicates(['h','arm'])
    best=best.sort_values(['h','arm']).reset_index(drop=True)
    assert len(best)==36
    file=OUT/'selected.csv'
    if file.exists():
        pd.testing.assert_frame_equal(pd.read_csv(file),best,rtol=0,atol=1e-10)
    else:
        val.to_csv(OUT/'inner.csv.gz',index=False)
        av.to_csv(OUT/'validation.csv',index=False)
        best.to_csv(file,index=False)
    print('locked inner choices',best.groupby('step').size().to_dict(),flush=True)


def run(part,d,six):
    outer=part=='outer'
    signals=torch.from_numpy(ce.worker_args(d.assign(**{'eval':False}),six,{} )[0])
    start=perf_counter()
    (CACHE/part).mkdir(exist_ok=True)
    seeds=SEEDS if outer else INNER
    for held in combinations(FOLDS,1 if outer else 2):
        mask=d.fold.isin(held).to_numpy()
        test=d[mask].reset_index(drop=True)
        training=d[~mask].reset_index(drop=True)
        assert set(test.person).isdisjoint(training.person)
        tag=held[0] if outer else 10+int(key(held))
        nets,trees=models(d,six,held)
        for s in seeds:
            path=cell(part,held,s)
            if path.with_suffix('.json').exists():
                assert path.with_suffix('.npz').exists()
                continue
            print('start',part,held,s,flush=True)
            fit_cell(path,training,signals[~mask],signals[mask].cuda(),six[~mask],nets,trees,
                     tag,s,outer,held==tuple(range(len(held))) and s==seeds[0])
            print('done',part,held,s,round(perf_counter()-start,1),flush=True)


if __name__=='__main__':
    setup()
    DATA,SIX=dataset()
    with torch.cuda.stream(torch.cuda.Stream()):
        run('inner',DATA,SIX)
        lock(DATA)
        run('outer',DATA,SIX)
    torch.cuda.synchronize()
