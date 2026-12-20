from pathlib import Path
import pandas as pd,numpy as np
from concurrent.futures import ProcessPoolExecutor
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import Nystroem
from threadpoolctl import threadpool_limits
import multiprocessing as mp
from students import fit,M
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
P=Path(__file__).parent
def job(arg):
    h,m,arch=arg
    tr=u//2!=h
    it=np.repeat(tr,2)
    X=feats[m].reshape(-1,32).astype(float)
    std=StandardScaler().fit(X[it]);x=std.transform(X[it]);z=std.transform(X[~it])
    if arch=='rbf':
        ker=Nystroem(kernel='rbf',gamma=1/32,n_components=128,random_state=23)
        x=ker.fit_transform(x);z=ker.transform(z)
    x,z=[np.column_stack([j,np.ones(len(j))]) for j in (x,z)]
    hard=np.eye(12)[y[tr].repeat(2)]
    vals=[]
    for g,source in enumerate(['acc','wide']):
        for t in (1,2):
            for i in (0,1):
                p=target[h,i,g,tr].reshape(-1,12).astype('float64')
                p/=p.sum(1,keepdims=True)
                raw=fit(x,z,hard,p,t)
                logits=np.log(np.maximum(raw,1e-100))
                gold=y[~tr].repeat(2)
                for subject in [h*2,h*2+1]:
                    test=u[~tr].repeat(2)==subject
                    assert np.all(u[~tr].repeat(2)[~test]==(subject^1))
                    def loss(b,keep):
                        return -log_softmax(b*logits[keep],axis=1)[np.arange(keep.sum()),gold[keep]].mean()
                    opt=minimize_scalar(loss,args=(~test,),method='bounded',bounds=(.1,5))
                    assert opt.success
                    vals.append([arch,M[m],source,t,M[i],subject+1,(subject^1)+1,loss(1.,test),loss(opt.x,test),opt.x])
    return vals
if __name__=='__main__':
    dd=np.load(P/'natural_pairs.npz')
    feats,u,y,target=(dd[k] for k in ['features','u','y','p'])
    records=[]
    with threadpool_limits(limits=1),ProcessPoolExecutor(max_workers=7,mp_context=mp.get_context('fork')) as pool:
        for v in pool.map(job,[(h,m,k) for h in range(7) for m in range(2) for k in ('linear','rbf')]):
            records+=v
    ix='student pre source temp teacher'.split()
    df=pd.DataFrame(records,columns=ix+['test','calibration','nll','scaled','beta'])
    df.to_csv(P/'natural_calibration_folds.csv',index=False)
    d=df.groupby(ix)[['nll','scaled','beta']].mean()
    out=d.xs('rms',level=-1)-d.xs('center',level=-1)
    out.to_csv(P/'natural_calibration_delta.csv')
    print(out.round(4).to_string());print(out.mean())

