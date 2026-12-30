"""Independent numerical audit of the cloud swap/entropy adapter and source-only schedule.
Run: project venv Python -B source_audit.py. Requires the adjacent imported cloud folder.
No fitting, data writes, raw signal reads or trained-model scoring. Every weight is derived
from scheduled source presentation IDs and frozen subject mappings. 5/6-class synthetic
inputs and stored MOT source confusion designs are distinct from new classifier evidence.
"""
import sys, types, zipfile, io, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import root, brentq, least_squares
from scipy.special import logsumexp
stage=Path(__file__).resolve().parents[2];base=stage.parent
cloud=stage/'cloud_20261230'
class ReadImported:
    def __init__(self, key):self.path=key
    def read(self, name):return (self.path/name).read_bytes()
    def namelist(self):return [x.relative_to(self.path).as_posix() for x in (self.path/'results/design').glob('MOT_*.npz')]
    def __enter__(self):return self
    def __exit__(self,*exc):return False
expected={'factors':'16f4b840c0675c21cc346d615d8c4ff22d19684484e4e0e7be6e79d64258f1dc','entropy_math':'c5d9204bd740f22b45c85070de80d8efda9d0ea90403f9dd5121de18ca78e769','transfer':'582226d5077d3c9f6023e1d38c43d91a399424427bff7ce289818523f060ad59'}
def source_csv(path,mapping):
    people=pd.read_csv(path,usecols=['person']).person
    excluded=(~people.isin(mapping.index)).to_numpy()
    t=pd.read_csv(path,skiprows=(np.flatnonzero(excluded)+1).tolist(),usecols=['person','fold','y'])
    assert np.array_equal(t.person,people[~excluded]) and np.array_equal(t.fold,t.person.map(mapping.old))
    t['fold']=t.person.map(mapping.fold)
    assert not t.fold.isin([0]).any()
    return t
def dual(A,pi,c,g=1):
    k=len(pi); good=~np.eye(k,dtype=bool); logA=np.full((k,k),-np.inf); logA[good]=g*np.log(A[good])
    def get(l):
        t=logA+np.r_[l,0.];return np.exp(t-logsumexp(t,axis=1)[:,None])
    def fun(l):return (pi@get(l)-c)[:-1]
    def jac(l):
        p=get(l);return (np.diag(pi@p)-p.T@(pi[:,None]*p))[:-1,:-1]
    sol=root(fun, np.zeros(k-1),jac=jac,tol=1e-12)
    p=get(sol.x)
    if np.max(abs(pi@p-c))>=1e-10:
        sol=least_squares(fun,np.zeros(k-1),jac=jac,gtol=1e-15,ftol=1e-15,xtol=1e-15,max_nfev=1000,x_scale='jac');p=get(sol.x)
    assert np.max(abs(pi@p-c))<1e-10,(g,sol.message,np.max(abs(pi@p-c)))
    return p
def ent(A,pi):
    s=~np.eye(len(pi),dtype=bool)
    return -np.sum((pi[:,None]*A)[s]*np.log(A[s]))
def alt_entropy(A,T,pi,gmax=11.390625):
    c=pi@T; H=ent(T,pi)
    def f(g): return ent(dual(A,pi,c,g),pi)-H
    if f(gmax)>1e-10: return None
    if abs(f(0.))<1e-10:r=0.
    else:r=brentq(f,0,gmax,xtol=1e-11)
    return dual(A,pi,c,r)
def batches(n,seed,key,steps):
    r=np.random.default_rng([239,seed,key]);parts=[]
    while sum(len(x) for x in parts)<steps*96:parts.append(r.permutation(n))
    return np.concatenate(parts)[:steps*96].reshape(steps,96)
def u(x):
    return float(np.max(np.abs(x)))
with ReadImported(cloud) as z:
    for name in ['factors','entropy_math','transfer']:
        mod=types.ModuleType(name);sys.modules[name]=mod
        src=z.read('code/'+name+'.py');assert hashlib.sha256(src).hexdigest()==expected[name], 'Imported source changed; review before testing.'
        exec(compile(src,name,'exec'),mod.__dict__)
    transfer=sys.modules['transfer']; random=np.random.default_rng(987)
    dmax=0.;hdmax=0.;ar=0.; passed=0; ein=0; eout=0
    for ds in ['AICOS','KU','MOT','WISDM']:
        tab=base/'selection/results'/ds if ds!='AICOS' else base/'independent_20261222/results'
        ext='.csv.gz' if ds!='AICOS' else '.csv'
        parts=pd.read_csv(base/'mechanism_20261222/projection/boundary/matched/folds.csv').query('ds==@ds and fold!=0').set_index('person')
        inp=source_csv(tab/('train'+ext),parts);ev=source_csv(tab/('evaluation'+ext),parts)
        for v in [1,2,3]:
            pair=sorted({1,2,3}-{v});t=inp[inp.fold.isin(pair)].reset_index(drop=True);vs=ev[ev.fold==v].reset_index(drop=True)
            assert set(t.person).isdisjoint(vs.person)
            key=20+10*pair[0]+pair[1]
            n=1200;seed=24101;k=t.y.nunique();ids=batches(len(t),seed,key,n)
            iy=t.y.to_numpy();counts=np.unique(t.person*k+t.y,return_inverse=True,return_counts=True)
            q=1/counts[2][counts[1]];w=q[ids];w=(w/w.sum(1,keepdims=True)).ravel();yy=iy[ids.ravel()]
            pi=np.bincount(yy,w)/sum(w); p0=np.bincount(yy)/len(yy)
            name=f"T{pair[0]}{pair[1]}_V{v}_m1_s{seed}_w1_n{n}_Prior6v0100.npz"
            with np.load(stage/'runs/performance/inner'/ds/name,allow_pickle=False) as p:
                assert np.array_equal(p['person'],vs.person) and np.array_equal(p['y'],vs.y) 
                assert np.array_equal(p['meta'],[*pair,v,1,seed,1,n]) and str(p['case'].item())=='Prior6v0100'
            print(ds,v,f'train {len(t)}/{t.person.nunique()} val {len(vs)}/{vs.person.nunique()} pi='+','.join(f'{a:.6f}' for a in pi),f'rawPiErr={u(pi-p0):.4f}')
            def rnd():
                A=np.exp(random.normal(0,.5,size=(k,k)));np.fill_diagonal(A,0);return A/A.sum(1)[:,None]
            A,B=rnd(),rnd();delta=.1*(1-1/k)
            pp=lambda M:((1-delta)*np.eye(k)+delta*M).astype(np.float32)[yy]
            Q3,Q6=pp(A),pp(B)
            out,log=transfer.cross_prior(yy,w,Q3,Q6)
            for origin,baseq,dest in [('3',Q3,'3'),('6',Q6,'6')]:
                ar=max(ar,u(baseq-out['R'+origin+dest]))
            ids0=np.array([np.flatnonzero(yy==i)[0] for i in range(k)])
            def R(k):
                p=out[k][ids0].astype(float);np.fill_diagonal(p,0);return p/p.sum(1,keepdims=True)
            A=R('R33');B=R('R66')
            for dest in ['3','6']:
                D=A if dest=='3' else B
                for a,orig in [('3',A),('6',B)]:
                    nn='R'+a+dest; independent=dual(orig,pi,pi@D)
                    dmax=max(dmax,u(independent-R(nn)));passed+=1
                ppcomp=alt_entropy(R('R3'+dest),R('R6'+dest),pi)
                ee='E3'+dest in out
                assert ee==(ppcomp is not None)
                if ee:
                    hdmax=max(hdmax,u(ppcomp-R('E3'+dest)));ein+=1
                else:eout+=1
    print(f'synthetic-from-actual-pi: {passed} R checks max float32-derived row-cell err {dmax:.2g}; E {ein}/{ein+eout} feasible, max err {hdmax:.2g}; original-anchor expander max abs {ar:.2g}')
    mmax=0.;emax=0.;files=0
    for p in z.namelist():
        if not p.startswith('results/design/MOT_') or not p.endswith('.npz') or '_eval' in p:continue
        with np.load(io.BytesIO(z.read(p)),allow_pickle=False) as f, np.load(io.BytesIO(z.read(p.replace('/design/','/entropy/'))),allow_pickle=False) as g:
            pi=f['pi']
            for dest in ['3','6']:
                for a in ['3','6']:
                    nn='R'+a+dest;mmax=max(mmax,u(dual(f['R'+a+a],pi,pi@f['R'+dest+dest])-f[nn]))
                P=alt_entropy(f['R3'+dest],f['R6'+dest],pi)
                emax=max(emax,u(P-g['E3'+dest]));files+=1
    print('archived MOT actual',files,'E tables: R abs',mmax,'E abs',emax)
    k=5;y=np.arange(k);pi=np.ones(k)/k;w=np.ones(k)
    C=(1-np.eye(k))/(k-1);D=(1-np.eye(k))*.04;D[y,(y+1)%k]=1-.04*(k-2)
    q=lambda M:.92*np.eye(k)+.08*M
    o,di=transfer.cross_prior(y,w,q(C),q(D))
    print('K5 uniform three-axis zero-slope vs concentrated target:',[x for x in di if x['loss'].startswith('E')])
    assert 'E33' not in o and 'E36' not in o
    invalid=q(C);mask=~np.eye(k,dtype=bool);invalid[mask]*=.5
    o,di=transfer.cross_prior(y,w,invalid,q(D))
    print('Original adapter input-validation limit: deliberately invalid expanded q yields sum:',invalid[0].sum(),'but original adapter returns R33; add finite/simplex guards.')
