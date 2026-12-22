"""Exact uniform sampling of whole-person reassignments feasible without shrinking any offset."""
from functools import lru_cache
from itertools import permutations
from math import prod
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from strength.support import PANEL, ROOT, cells, references, margins, np, pd, appearances
from allocation import SEEDS, FOLDS
from train_pairs import projection

HB=ROOT/'harbox_20261222'/'results'
CACHE=ROOT.parents[1]/'data/harbox_20261222'
PANELS=(*PANEL,'HB_deep','HB_tree')
REPS=12


def sample(ok, rng, draws):
    """Unrank a uniform matching. Columns with the same eligible rows share one count."""
    n=len(ok)
    def cost(a):
        return prod(map(int,np.unique(a,axis=1,return_counts=True)[1]+1))
    flip=cost(ok.T)<cost(ok)
    a=ok.T if flip else ok
    order=np.argsort(a.sum(1),kind='stable')
    types,group,sizes=np.unique(a[order],axis=1,return_inverse=True,return_counts=True)
    options=[np.flatnonzero(row).tolist() for row in types]
    initial=tuple(map(int,sizes))

    def successors(c):
        for j in options[n-sum(c)]:
            if c[j]:
                yield j,c[:j]+(c[j]-1,)+c[j+1:]

    @lru_cache(None)
    def count(c):
        if not any(c):
            return 1
        return sum(c[j]*count(after) for j,after in successors(c))

    number=count(initial)
    out=np.empty((draws,n),int)
    for row in out:
        rank=rng.randrange(number)
        pools=[np.flatnonzero(group==j).tolist() for j in range(len(initial))]
        c=initial
        for i in order:
            for j,after in successors(c):
                ways=count(after)
                if rank>=c[j]*ways:
                    rank-=c[j]*ways
                else:
                    which,rank=divmod(rank,ways)
                    row[i]=pools[j].pop(which)
                    c=after
                    break
            else:
                raise AssertionError('no matching for this rank')
        assert not any(c) and rank==0
    count.cache_clear()
    if flip:
        out=np.argsort(out,axis=1)
    assert (np.sort(out,axis=1)==np.arange(n)).all() and ok[np.arange(n),out].all()
    return out,number


def check():
    rng=np.random.default_rng(20261223)
    class Sequence:
        def __init__(self):
            self.i=0
        def randrange(self,n):
            self.i+=1
            return self.i-1
    for n in range(2,8):
        for _ in range(5):
            ok=(rng.random((n,n))<.53)|np.eye(n,dtype=bool)
            truth={p for p in permutations(range(n)) if ok[np.arange(n),p].all()}
            draws,num=sample(ok,Sequence(),len(truth))
            assert num==len(truth) and set(map(tuple,draws))==truth
            allowed=ok & np.linalg.matrix_power(ok,n).T
            assert set(zip(*np.nonzero(allowed)))=={(i,j) for p in truth for i,j in enumerate(p)}
    a,num=sample(np.ones((23,23),bool),random.Random(23),REPS)
    assert num==prod(range(1,24)) and len(np.unique(a,axis=0))==REPS
    print('exact matching count, support and unranking verified',flush=True)


def tables(panel):
    if not panel.startswith('HB'):
        d,_,sc=references(panel)
        return d,sc
    scales=pd.read_csv(HB/'scales.csv',float_precision='round_trip')
    sc=scales[scales.panel==panel[3:]].set_index(['h','seed','v','y']).scale
    return pd.read_csv(HB/'windows.csv.gz'),sc


def cohorts(keep=None):
    refs={p:tables(p) for p in PANELS}
    def block(panel,h,s,ids,e,p):
        d,scale=refs[panel]
        train=d[d.fold!=h].reset_index(drop=True)
        t,g,w=appearances(train,ids)
        if p is None:
            p,_=projection(t,e,w)
        return panel,h,s,train,ids,t,g,w,e,p,scale.loc[h,s]
    for h in FOLDS:
        for s in SEEDS:
            for label in ('deep','tree'):
                panel='HB_'+label
                if keep is None or (panel,h,s) in keep:
                    with np.load(CACHE/'outer'/f'fold{h}_{s}.input.npz') as f:
                        yield block(panel,h,s,f['ids'][:57600],f[label][:57600],None)
    for args in cells(keep):
        yield block(*args)

def assignments(panel,h,s,train,ids,t,g,w,e,p,scale):
    who,base,b=margins(t,g,w,e,p,None)
    _,_,small=margins(t,g,w,e,p,scale)
    n,k=len(who),e.shape[1]
    base,b,small=[a.reshape(n,k,k) for a in (base,b,small)]
    draws=np.empty((REPS,n),int)
    fixed=np.zeros(n,bool)
    legal=usable=edges=0
    ways=1
    for v,part in who.groupby(who).indices.items():
        # Non-target columns must be strictly positive under every action.
        ok=((base[part,None,:,:]+b[None,part,:,:]>0)|np.eye(k,dtype=bool)).all((2,3))
        assert ok.diagonal().all() and v!=h
        # A non-diagonal matching edge must belong to a directed cycle.
        allowed=ok & np.linalg.matrix_power(ok,len(part)).T
        fixed[part]=allowed.sum(1)==1
        legal+=ok.sum()
        usable+=allowed.sum()
        edges+=ok.size
        rng=random.Random(int(f'20261223{PANELS.index(panel)}{h}{v}{s}'))
        maps,count=sample(allowed,rng,REPS)
        draws[:,part]=part[maps]
        ways*=count
    assert (np.sort(draws,axis=1)==np.arange(n)).all()
    assert (who.values[draws]==who.values).all()
    def dist(a):
        return ((a[draws]-a)**2).sum((1,2,3))/(2*(a*a).sum())
    line=dict(panel=panel,h=h,seed=s,n=n,legal=legal,usable=usable,edges=edges,ways=str(ways),
              forced=fixed.sum(),locked=(b[fixed]**2).sum()/(b*b).sum(),kept=(small*small).sum()/(b*b).sum(),
              unique=len(np.unique(draws,axis=0)),people=' '.join(map(str,who.index)))
    mean=np.mean(b[draws],axis=0)
    line['centroid_energy']=(mean*mean).sum()/(b*b).sum()
    return pd.DataFrame(dict(**line,draw=np.arange(REPS),distance=dist(b),scaled_distance=dist(small),
        moved=(draws!=np.arange(n)).sum(1),donor=[' '.join(map(str,who.index[indices])) for indices in draws]))


if __name__=='__main__':
    check()
    tables_out=[]
    for cell in cohorts():
        tables_out.append(assignments(*cell))
        if len(tables_out)%24==0:
            print('sampled',len(tables_out),flush=True)
    a=pd.concat(tables_out,ignore_index=True)
    assert a.groupby('panel').size().eq(24*REPS).all() and len(a)==len(PANELS)*24*REPS
    assert not a.duplicated(['panel','h','seed','draw']).any()
    path=HERE/'assignments.csv'
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path,dtype={'ways':str}),a,rtol=0,atol=1e-12)
    else:
        a.to_csv(path,index=False)
    print(a.groupby('panel')[['forced','locked','kept','unique','distance','scaled_distance','moved']].mean().round(4))
