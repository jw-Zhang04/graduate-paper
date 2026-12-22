"""Fit both scales for the same legal permutations. Do not inspect any new test contrast here."""
from functools import lru_cache
from time import perf_counter
import sys
from legal import HERE, CACHE, PANELS, PANEL, HB, REPS, cohorts, np, pd
from strength.support import targets, STRONG, OUT
from allocation import ce, torch, streams, solve, steps
from fit_allocation import setup, batches
from response import contrast
from run_selection import scores
sys.path.insert(0,str(HERE.parent/'strength'))
from strength.train import check

DEST=CACHE/'legal'


@lru_cache(None)
def inputs(ds):
    if ds!='HB':
        return {h:(t,ev,x,z) for h,t,ev,x,z in batches(ds)}
    table=pd.read_csv(HB/'windows.csv.gz')
    six=np.load(CACHE/'six.npy')
    x=torch.from_numpy(ce.worker_args(table.assign(**{'eval':False}),six,{})[0])
    result={}
    for h in range(4):
        m=table.fold==h
        result[h]=(table[~m].reset_index(drop=True),table[m].reset_index(drop=True),
                   x[~m.to_numpy()],x[m.to_numpy()].cuda())
    return result


@lru_cache(None)
def reference(panel):
    if panel.startswith('HB'):
        name=panel[3:]
        s=pd.read_csv(HB/'scores.csv.gz').query("step==600 and split=='test'").copy()
        s=s[s.arm.isin([name+'E50',name+'P50',name+'V'])].copy()
        s['arm']=s.arm.str.removeprefix(name).str.removesuffix('50')
        r=pd.read_csv(HB/'response.csv').query('panel==@name')
    else:
        folder=STRONG if panel=='strong' else OUT
        name='MOT' if panel=='strong' else panel
        s=pd.read_csv(folder/name/'scores.csv.gz')
        r=pd.read_csv(folder/'response.csv').query('panel==@name')
    return s.set_index(['h','seed','arm','person']).sort_index(),r.set_index(['h','seed','arm']).sort_index()


def fit(cell,plans,verify):
    panel,h,seed,train,ids,t,g,w,e,p,scale=cell
    ds=PANEL.get(panel,'HB')
    base,test,x,query=inputs(ds)[h]
    pd.testing.assert_frame_equal(train,base)
    assert set(train.person).isdisjoint(test.person)
    n=steps(ds,h)
    schedule=streams(x,h,seed,n,e.shape[1])
    np.testing.assert_array_equal(schedule[1][0].flatten().cpu().numpy(),ids)
    full,who,b=targets(t,g,w,e,p,None)
    small,_,c=targets(t,g,w,e,p,scale)
    np.testing.assert_array_equal(who.index,np.fromstring(plans.people.iloc[0],sep=' ',dtype=int))
    own=np.arange(len(who))
    q={'P':p,'E':e,'V':small(own)}
    errors=np.maximum(check(t,g,w,p,e,b),check(t,g,w,p,q['V'],c))
    which=np.searchsorted(who.index,t.person)
    saved={tuple(own):('E','V')}
    labels=[]
    for row in plans.sort_values('draw').itertuples():
        people=np.fromstring(row.donor,sep=' ',dtype=int)
        donor=np.searchsorted(who.index,people)
        np.testing.assert_array_equal(who.index[donor],people)
        key=tuple(donor)
        if key not in saved:
            f,a='F'+str(row.draw),'S'+str(row.draw)
            fixed=(own==donor)[which]
            for name,target,original,shift,distance in [(f,full,e,b,row.distance),(a,small,q['V'],c,row.scaled_distance)]:
                generated=target(donor)
                generated[fixed]=original[fixed]
                errors=np.maximum(errors,check(t,g,w,p,generated,shift[donor]))
                actual=((shift-shift[donor])**2).sum()/(2*(shift*shift).sum())
                assert abs(actual-distance)<1e-10
                q[name]=generated
            saved[key]=f,a
        labels.append(saved[key])
    assert len(labels)==REPS
    states,z,seen,audit=solve(x,train,query,h,seed,n,q,verify,presentations=schedule)
    if verify:
        assert audit['matches_eager']
    ref,previous=reference(panel)
    ref=ref.loc[h,seed]
    for name in ('P','E','V'):
        actual=np.array(list(scores(z[name],test.y.to_numpy(),test.person.to_numpy())))
        expected=ref.loc[name].reset_index()[['person','n','F1','NLL']].to_numpy()
        np.testing.assert_allclose(actual[:,:4],expected,rtol=0,atol=1e-9)
    rows=pd.DataFrame(contrast(t.y.to_numpy(),g,w,q,seen,'P',panel=panel,h=h,seed=seed)).set_index('arm')
    fields=['net_B','free_B','net_gain']
    mismatch=abs(rows.loc[['E','V'],fields]-previous.loc[h,seed].loc[['E','V'],fields]).to_numpy().max()
    assert mismatch<1e-9
    stem=DEST/f'{panel}_{h}_{seed}'
    rows.assign(column_error=errors[0],odds_error=errors[1],previous_error=mismatch,
                steps=n,models=len(q),eager=verify).to_csv(stem.with_suffix('.csv'))
    np.savez_compressed(stem.with_suffix('.npz'),labels=np.array(labels),
                        **{name:out.argmax(1).astype('uint8') for name,out in z.items()})
    return len(q)

def run():
    design=pd.read_csv(HERE/'assignments.csv').groupby(['panel','h','seed'])
    assert len(design)==len(PANELS)*24 and design.size().eq(REPS).all()
    DEST.mkdir(exist_ok=True)
    todo={key for key in design.groups if not (DEST/('{}_{}_{}.npz'.format(*key))).exists()}
    if not todo:
        return
    start=perf_counter()
    print(torch.cuda.get_device_name(),'remaining',len(todo),flush=True)
    for cell in cohorts(todo.copy()):
        key=cell[:3]
        assert key in todo
        count=fit(cell,design.get_group(key),key[1:]==(0,9101))
        todo.remove(key)
        print(*key,count,'models, remaining',len(todo),'elapsed',round(perf_counter()-start,1),flush=True)
    assert not todo


if __name__=='__main__':
    setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
    torch.cuda.synchronize()
