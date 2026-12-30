"""Post-hoc magnitude control at fixed destination totals. No validation or outer input."""
from run_ipf import *
from factors import scale
from scipy.optimize import brentq
(OUT/'entropy').mkdir(exist_ok=True)
from entropy_math import entropy_matched,he
def run_entropy(job):
    ds,h,seed=job
    tag=f'{ds}_{h}_{seed}'
    t,e,ix,wt,a,z=stream(ds,h,seed)
    x=normalized(a[:,:3]); del a
    y=t.y.values[ix]; w=torch.from_numpy(wt).float()
    one=F.one_hot(torch.from_numpy(y),6).float()
    x0=np.load(OUT/'design'/(tag+'.npz'))
    pi=x0['pi']
    table=[];matrices={}
    for b in ('3','6'):
        A,T=x0['R3'+b],x0['R6'+b]
        c=pi@T
        r,B=entropy_matched(A,T,pi,c)
        assert abs(he(B,pi)-he(T,pi))<1.e-8 and np.max(abs(pi@B-c))<1.e-10
        label='E3'+b
        matrices[label]=B
        table.append(dict(ds=ds,h=h,seed=seed,loss=label,gamma=r,entropy3=he(A,pi),entropy6=he(T,pi),err=abs(he(B,pi)-he(T,pi)),dsterr=abs(pi@B-c).max(),tv_vs6=.5*pi@abs(B-T).sum(1)))
    pd.DataFrame(table).to_csv(OUT/'entropy'/(tag+'.csv'),index=False)
    np.savez_compressed(OUT/'entropy'/(tag+'.npz'),**matrices)
    for arch in ['base','wide']:
        for name,R in matrices.items():fit(ds,h,seed,arch,name,x,z,e,w,one,torch.from_numpy(target(R,y)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    parallel(run_entropy,[(d,h,s) for s,h,d in product(SEEDS,range(4),SETS)],args.workers)

