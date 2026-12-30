"""Follow-up factorial. Fit a constant acceleration normalization from training persons only."""
from run_ipf import *
from no_g import stream_g, dataset as body
(OUT/'scale').mkdir(exist_ok=True)
def run_scale(job):
    ds,h,seed=job
    records=[]
    for token,get in [('Global',dataset),('BodyGlobal',body)]:
        d,raw,ev=get(ds)
        tmask=d.fold.values!=h
        rms=np.sqrt(np.mean(raw[tmask,:,:3]**2,dtype=np.float64))
        dev=ev[d.fold.values[ev]==h]
        z=(torch.from_numpy(raw[dev,:,:3].transpose(0,2,1).copy())/float(rms)).contiguous()
        t,e,ix,wt,a,_=(stream if token=='Global' else stream_g)(ds,h,seed)
        x=(a[:,:3]/float(rms)).contiguous()
        assert np.array_equal(e.person.values,d.person.values[dev])
        del a,raw
        y=t.y.values[ix]
        w=torch.tensor(wt,dtype=torch.float32)
        one=F.one_hot(torch.from_numpy(y),6).float()
        R=centers(ds,h,seed)
        for n in ['6','3']:
            q=torch.from_numpy(target(R[n],y))
            fit(ds,h,seed,'base',token+'R'+2*n,x,z,e,w,one,q)
        records.append(dict(ds=ds,h=h,seed=seed,arm=token,train_rms=rms))
    pd.DataFrame(records).to_csv(OUT/'scale'/f'{ds}_{h}_{seed}.csv',index=False)
if __name__=='__main__':
    parallel(run_scale,[(d,h,s) for s,h,d in product(SEEDS,range(4),SETS)],int(sys.argv[1]))

