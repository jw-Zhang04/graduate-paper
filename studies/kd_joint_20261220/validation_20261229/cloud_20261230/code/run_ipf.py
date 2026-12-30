from train import *
from factors import design,target
from itertools import product
for d in ('design','trace'):(OUT/d).mkdir(exist_ok=True)
def centers(ds,h,seed):
    f=pd.read_csv(ROOT/'ref/priors.csv',float_precision="round_trip")
    f=f[(f.ds==ds)&(f.h==h)&(f.seed==seed)]
    return {j:f[f.teacher=='T'+j].sort_values('y').iloc[:,5:].values for j in ('3','6')}
def run_f(job):
    ds,h,seed,arches=job
    t,e,ix,wt,a,z=stream(ds,h,seed)
    x=normalized(a[:,:3]); del a
    y=t.y.values[ix]
    rhos=centers(ds,h,seed)
    pi=np.bincount(y,weights=wt);pi/=pi.sum()
    cells,details=design(rhos,pi)
    tag=f'{ds}_{h}_{seed}'
    pd.DataFrame(details).assign(ds=ds,h=h,seed=seed).to_csv(OUT/'design'/(tag+'.csv'),index=False)
    np.savez_compressed(OUT/'design'/(tag+'.npz'),pi=pi,**cells)
    np.savez_compressed(OUT/'design'/(tag+'_eval.npz'),person=e.person.values,y=e.y.values)
    w=torch.from_numpy(wt).float()
    one=F.one_hot(torch.from_numpy(y),6).float()
    # R00 (LS10) is exact, use prior anchor. Regenerate both teacher controls from the same exported centers.
    for arch in arches:
        for arm in ('R66','R06','R60','R33','R36','R63','R03','R30'):
            fit(ds,h,seed,arch,arm,x,z,e,w,one,torch.from_numpy(target(cells[arm],y)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--arches',nargs='+',default=['base','wide'])
    args=p.parse_args()
    parallel(run_f,[(d,h,s,args.arches) for s,h,d in product(SEEDS,range(4),SETS)],args.workers)

