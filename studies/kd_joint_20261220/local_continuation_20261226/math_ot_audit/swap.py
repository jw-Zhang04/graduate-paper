"""Quota swaps on locked, paired development predictions, never reads official test labels."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import argparse, hashlib, itertools, json, time
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax,log_softmax
HERE=Path(__file__).resolve().parent
K=HERE.parents[1]; ROOT=K.parents[1]; CACHE=ROOT/'archives/HAR_20261226/matched_cnn'
OUT=HERE/'outputs'; OLD=HERE.parent/'outputs'
SEEDS=(9101,9102,9103,9201,9202,9203)
DSET={'UCI':(17,5902),'MOT':(24,10709)}
# (dataset view, sourceA, arm A, sourceB, arm B, comparison id)
MAIN=[(v,v,a,v,b,n) for v in ('body','total') for a,b,n in
      [('ls','cnn6','P2_6_vs_LS10'),('cnn3','cnn6','P2_6_vs_P2_3')]]
MIMIC=[('body',folder,a+'t3',folder,a+'t6','mimic_'+a+'_t6_vs_t3') for folder,a in [('mimic','s3'),('capacity','sd'),('mimic','s6')]]
PAIRS=MAIN+MIMIC
MODES=('logit','prob')
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_csv(df,name):
    p=OUT/name
    if p.exists():raise FileExistsError(p)
    df.to_csv(p,index=False,float_format='%.12g')
def quota(a,k):return np.bincount(a,minlength=k)
def f1(a,y,k):
    n,q=quota(y,k),quota(a,k);tp=quota(y[a==y],k); assert (n>0).all()
    f=200*np.mean(tp/(q+n))
    ceil=200*np.mean(np.minimum(n,q)/(q+n));assert f<=ceil+1e-10
    return f,ceil
def cert(z,lab,q):
    """Class-price dual of exact-capacity assignment. No y/true counts."""
    n,k=z.shape
    assert len(lab)==n and np.array_equal(quota(lab,k),q)
    ids=np.arange(n); active=np.flatnonzero(q)
    # For max score primal: alpha_i + price_c >= z_ic.
    # Let beta=-price, then beta_b-beta_a <= z_ia-z_ib.
    gap = z[ids,lab,None]-z
    arc=np.zeros((len(active),len(active)))
    for j,c in enumerate(active):arc[j]=gap[lab==c][:,active].min(axis=0)
    beta=np.zeros(len(active))
    for _ in range(len(active)-1):beta=np.minimum(beta,(beta[:,None]+arc).min(axis=0))
    beta_all=np.zeros(k);beta_all[active]=beta
    slack=gap+beta_all[lab,None]-beta_all[None,:]
    # Zero-capacity columns can be dual-feasible by giving unbounded positive price.
    # They never participate in feasible cycle/reassignment, so omit.
    sl=slack[:,active]; lim=5e-11*max(1,float(np.abs(z).max()))
    worst=max(0.,-float(sl.min()))
    assert worst<=lim,(worst,lim)
    primal=z[ids,lab].sum()
    dual=(np.max(z[:,active]+beta[None,:],axis=1).sum()-(q[active]*beta).sum())
    gapobj=float(dual-primal);assert abs(gapobj)<=max(1e-8,n*lim),(gapobj,lim)
    # Reduced-cost class graph: nontrivial simple cycle iff there is an
    # alternative class assignment on tight edges. Slot-only permutations irrelevant.
    tight=np.zeros((n,k),bool);tight[:,active]=sl<=lim
    node=np.zeros((len(active),len(active)),bool)
    for i,c in enumerate(active):node[i]=tight[lab==c][:,active].any(axis=0)
    np.fill_diagonal(node,False)
    reach=node.copy()
    for i in range(len(active)):reach|=reach[:,i,None]&reach[i,None,:]
    return dict(primal=float(primal),dual=float(dual),dual_gap=abs(gapobj),max_violation=worst,ambiguous=bool(reach.diagonal().any())),tight
def solve(z,q,native=False):
    k=z.shape[1];slots=np.repeat(np.arange(k),q)
    if native:
        lab=z.argmax(axis=1); assert np.array_equal(quota(lab,k),q)
    else:
        ii,jj=linear_sum_assignment(z[:,slots],maximize=True); assert np.array_equal(ii,np.arange(len(z)))
        lab=slots[jj]
    co,tight=cert(z,lab,q)
    return lab,co,tight
def tied_range(y,z,q,tight,co,lab):
    """F1 min/max on certified tight graph, labels diagnostic only, not primary solution."""
    k=z.shape[1];f=f1(lab,y,k)[0]
    if not co['ambiguous']:return f,f
    slots=np.repeat(np.arange(k),q);truth=quota(y,k)
    reward=(200/k)*(y[:,None]==np.arange(k)[None,:])/(truth+q)
    out=[]
    for sign in (-1,1):
        costs=np.where(tight[:,slots],-sign*reward[:,slots],np.inf)
        i,j=linear_sum_assignment(costs);b=slots[j]
        ids=np.arange(len(z))
        assert tight[ids,b].all()
        alt=z[ids,b].sum()
        assert abs(alt-co['primal'])<=max(1e-8,len(y)*5e-11*max(1,np.abs(z).max()))
        out.append(f1(b,y,k)[0])
    assert out[0]<=f+1e-8 and out[1]>=f-1e-8,(out,f)
    return out
def test():
    rng=np.random.default_rng(903)
    for i in range(18):
        k=3;n=7; q=np.array([3,1,3] if i%2 else [4,0,3])
        z=rng.normal(size=(n,k)) if i%3 else rng.integers(-1,2,(n,k)).astype(float)
        y=np.array([0,1,2,2,1,0,0])
        options=np.array([a for a in itertools.product(range(k),repeat=n) if np.array_equal(quota(a,k),q)])
        vals=z[np.arange(n),options].sum(1);maxv=vals.max()
        opt=options[np.isclose(vals,maxv,rtol=0,atol=1e-10)]
        lab,co,tight=solve(z,q); assert abs(co['primal']-maxv)<1e-10
        assert co['ambiguous']==(len(opt)>1)
        lo,hi=tied_range(y,z,q,tight,co,lab)
        tru=[f1(a,y,k)[0] for a in opt]; np.testing.assert_allclose([lo,hi],[min(tru),max(tru)],atol=1e-10)
        moved,cc,_=solve(3.2*z+rng.normal(size=(n,1))+rng.normal(size=(1,k)),q)
        if len(opt)==1:np.testing.assert_array_equal(moved,lab)
        np.testing.assert_allclose(z[np.arange(n),moved].sum(),maxv,atol=1e-10)
        # Independent log probability transform test (row shift).
        b,_,_=solve(log_softmax(z,axis=1),q)
        if len(opt)==1:np.testing.assert_array_equal(b,lab)
    print('18 exhaustive synthetic quota trials incl ties, zero quota, F1 extrema, and invariances PASS',flush=True)
def read_case(ds,s,h,hashes,locked):
    modes=('body','total','mimic','capacity'); inputs={}
    for mode in modes:
        p=CACHE/f'{ds}_{mode}'/f'test_{s}_{h}.npz';rel=str(p.relative_to(ROOT));sha=hashfile(p)
        assert locked[rel]==sha,(rel,'changed from previous audit')
        hashes[rel]=sha
        with np.load(p,allow_pickle=False) as f:inputs[mode]={k:f[k] for k in f.files}
    base=inputs['body']
    for mode in modes[1:]:
        alt=inputs[mode]
        for field in ('person','row','y'):
            np.testing.assert_array_equal(base[field],alt[field])
        if mode in ('mimic','capacity'):
            for field in ('Tcnn3','Tcnn6'):
                np.testing.assert_array_equal(base[field],alt[field])
    return inputs
def calc_pair(zA,zB,y,seed_id,person_id):
    """Compute complete cross-table including each independent certificate."""
    k=zA.shape[1]; n=len(y)
    zraw=(zA,zB); assert zA.shape==zB.shape==(n,6) and np.isfinite(zraw).all()
    q=[quota(z.argmax(axis=1),k) for z in zraw]
    for mode in MODES:
        z=zraw if mode=='logit' else tuple(softmax(a,axis=1) for a in zraw)
        for a,b in zip(z,zraw):np.testing.assert_array_equal(a.argmax(axis=1),b.argmax(axis=1))
        F=np.zeros((2,2)); U=np.zeros((2,2)); low=np.zeros((2,2));high=np.zeros((2,2)); details={}; assignments={}
        for i,j in itertools.product((0,1),repeat=2):
            lab,co,tight=solve(z[i],q[j],native=i==j)
            if mode=='logit' and i!=j and seed_id==SEEDS[0] and person_id % 5 == 0:
                rng=np.random.default_rng(person_id*101+i*11+j); moved,_,_=solve(1.7*z[i]+rng.normal(size=(n,1))+rng.normal(size=(1,k)),q[j])
                np.testing.assert_allclose(z[i][np.arange(n),moved].sum(),co['primal'],atol=1e-8)
                if not co['ambiguous']:np.testing.assert_array_equal(moved,lab)
                a,_,_=solve(log_softmax(z[i],axis=1),q[j]);np.testing.assert_allclose(z[i][np.arange(n),a].sum(),co['primal'],atol=1e-8)
                if not co['ambiguous']:np.testing.assert_array_equal(a,lab)
            F[i,j],U[i,j]=f1(lab,y,k);low[i,j],high[i,j]=tied_range(y,z[i],q[j],tight,co,lab)
            if i==j:np.testing.assert_array_equal(lab,zraw[i].argmax(1))
            details[str(i)+str(j)]=co
            assignments[str(i)+str(j)]=hashlib.sha256(lab.astype('uint8').tobytes()).hexdigest()
        assert U[0,0]==U[1,0] and U[0,1]==U[1,1]
        D=F[1,1]-F[0,0]; score=.5*(F[1,0]-F[0,0]+F[1,1]-F[0,1]);count=.5*(F[0,1]-F[0,0]+F[1,1]-F[1,0])
        R=U-F;dn=U[1,1]-U[0,0];dr=R[1,1]-R[0,0]
        np.testing.assert_allclose([score+count,dn-dr],[D,D],atol=1e-10)
        np.testing.assert_allclose(score,-.5*(R[1,0]-R[0,0]+R[1,1]-R[0,1]),atol=1e-10)
        np.testing.assert_allclose(count,dn-.5*(R[0,1]-R[0,0]+R[1,1]-R[1,0]),atol=1e-10)
        # Diagonal tied values from original predictions are fixed by convention.
        smin=.5*(low[1,0]-F[0,0]+F[1,1]-high[0,1]);smax=.5*(high[1,0]-F[0,0]+F[1,1]-low[0,1])
        rec=dict(mode=mode,total=D,score=score,count=count,score_at_old=F[1,0]-F[0,0],score_at_new=F[1,1]-F[0,1],count_at_old=F[0,1]-F[0,0],count_at_new=F[1,1]-F[1,0],
                 interaction=F[1,1]-F[0,1]-F[1,0]+F[0,0],delta_U=dn,delta_R=dr,quota_L1_fraction=np.abs(q[1]-q[0]).sum()/(2*n),score_tie_min=smin,score_tie_max=smax)
        for i,j in itertools.product((0,1),repeat=2):
            t=str(i)+str(j);rec['F'+t]=F[i,j];rec['U'+t]=U[i,j];rec['R'+t]=R[i,j]
            for key,val in details[t].items():rec[t+'_'+key]=val
            rec[t+'_assignment_sha256']=assignments[t]
        yield rec
def summarize(frame):
    metrics='F00 F01 F10 F11 total score count score_at_old score_at_new count_at_old count_at_new interaction delta_U delta_R quota_L1_fraction score_tie_min score_tie_max'.split()
    rows=[]
    for idx,t in frame.groupby(['dataset','view','comparison','mode']):
        persons=t.groupby('person')[metrics].mean()
        a=persons.to_numpy();n=len(a);b=a[np.random.default_rng(12262026).integers(n,size=(10000,n))].mean(1)
        qt=np.quantile(b,[.025,.975],axis=0);mean=a.mean(0)
        folds=t.groupby('fold')[metrics].mean().to_numpy();seeds=t.groupby('seed')[metrics].mean().to_numpy()
        for j,k in enumerate(metrics):
            rows.append(dict(zip(['dataset','view','comparison','mode'],idx),metric=k,mean=mean[j],lo=qt[0,j],hi=qt[1,j],people=n,people_pos=(a[:,j]>0).sum(),folds_pos=(folds[:,j]>0).sum(),seeds_pos=(seeds[:,j]>0).sum(),min_seed=seeds[:,j].min(),max_seed=seeds[:,j].max()))
    return pd.DataFrame(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--test',action='store_true');args=p.parse_args()
    test()
    if args.test:return
    OUT.mkdir(exist_ok=True)
    locked=pd.read_csv(OLD/'all_inputs_manifest.csv').set_index('relative_path').sha256
    locked=dict(locked)
    base=pd.read_csv(OLD/'matched_people.csv').set_index(['dataset','view','person','fold','seed','arm']).f1
    aux=pd.read_csv(OLD/'matched_access_people.csv').set_index(['dataset','person','fold','seed'])
    hashes={}; rows=[]; checks={};t0=time.perf_counter()
    for ds in DSET:
        print('starting',ds,flush=True)
        for s in SEEDS:
            for h in range(4):
                data=read_case(ds,s,h,hashes,locked)
                d=data['body']
                for person in np.unique(d['person']):
                    person=int(person);mask=d['person']==person;y=d['y'][mask]; row=d['row'][mask]
                    key=(ds,person);v=np.c_[row,y,np.full(len(y),h)];np.testing.assert_array_equal(checks.setdefault(key,v),v)
                    assert set(y)==set(range(6)) and len(np.unique(row))==len(row)
                    for view,srcA,a,srcB,b,name in PAIRS:
                        zA,zB=[data[src][arm][mask].astype(float) for src,arm in [(srcA,a),(srcB,b)]]
                        for rec in calc_pair(zA,zB,y,s,person):
                            refA,refB=[base.loc[(ds,view,person,h,s,arm)] if src in ('body','total') else aux.loc[(ds,person,h,s),arm] for src,arm in [(srcA,a),(srcB,b)]]
                            np.testing.assert_allclose([rec['F00'],rec['F11']],[refA,refB],atol=1e-7,rtol=0)
                            rows.append(dict(dataset=ds,view=view,comparison=name,person=person,fold=h,seed=s,n=len(y),**rec))
            print(ds,s,'seconds',round(time.perf_counter()-t0,1),flush=True)
        vv=[v for (d,p),v in checks.items() if d==ds]
        assert (len(vv),sum(len(v) for v in vv))==DSET[ds]
    frame=pd.DataFrame(rows)
    assert len(frame)==sum(p for p,n in DSET.values())*len(SEEDS)*len(PAIRS)*2
    # Both score encodings have exactly the same native predictions and total.
    a,b=[frame.query('mode==@m').sort_values(['dataset','view','comparison','person','seed']) for m in MODES]
    np.testing.assert_array_equal(a[['total','F00','F11']].values,b[['total','F00','F11']].values)
    summary=summarize(frame)
    write_csv(frame,'person_seed_swaps.csv');write_csv(summary,'summary.csv')
    write_csv(pd.DataFrame(sorted(hashes.items()),columns=['relative_path','sha256']),'prediction_manifest.csv')
    check=dict(solutions=4*len(frame),cross_solutions=2*len(frame),n_pred_files=len(hashes),max_dual_gap=float(frame[[str(i)+str(j)+'_dual_gap' for i,j in itertools.product((0,1),repeat=2)]].max().max()),max_dual_violation=float(frame[[str(i)+str(j)+'_max_violation' for i,j in itertools.product((0,1),repeat=2)]].max().max()),tied_off_diagonal=int(frame[['01_ambiguous','10_ambiguous']].sum().sum()),max_score_tie_width=float((frame.score_tie_max-frame.score_tie_min).max()),matched_diagonals=2*len(frame),seconds=round(time.perf_counter()-t0,2))
    f=OUT/'checks.json'
    if f.exists():raise FileExistsError(f)
    f.write_text(json.dumps(check,indent=2),'utf-8')
    print(check,flush=True)
    print(summary.query("view=='body' and mode=='logit' and metric in ['total','score','count','delta_U','delta_R']").pivot(index=['dataset','comparison'],columns='metric',values='mean').round(4).to_string(),flush=True)
if __name__=='__main__':main()
