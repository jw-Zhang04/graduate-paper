"""Post hoc independent-person temperature diagnostic. Each calibration participant is disjoint from both training and test."""
from pathlib import Path
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax,softmax
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import Nystroem
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np,pandas as pd
from scores import metrics
from students import fit,M,routes
P=Path(__file__).parent
def splice(confidence,others,hard):
    py=(confidence*hard).sum(1,keepdims=True)
    rest=others*(1-hard)
    rest=rest/rest.sum(1,keepdims=True)
    return py*hard+(1-py)*rest
def job(arg):
    h,m,arch=arg
    tr=u//2!=h
    it=np.repeat(tr,2)
    rr=u.repeat(2)
    assert not props[h][:,:,~tr].any()
    X=feats[m].reshape(-1,32).astype(float)
    std=StandardScaler().fit(X[it])
    x,z=std.transform(X[it]),std.transform(X[~it])
    if arch=='rbf':
        ker=Nystroem(kernel='rbf',gamma=1/32,n_components=128,random_state=23)
        x=ker.fit_transform(x);z=ker.transform(z)
    x,z=[np.column_stack([j,np.ones(len(j))]) for j in (x,z)]
    yh=y[tr].repeat(2);uh=u[tr].repeat(2)
    truth=y[~tr].repeat(2)
    hard=np.eye(12)[yh]
    rows=[]
    prows=[]
    def evaluate(tag,version,t,q):
        assert np.allclose(q.sum(1),1) and q.min()>=0
        output=fit(x,z,hard,q,1)
        logits=np.log(np.maximum(output,1e-100))
        for i in (2*h,2*h+1):
            test=rr[~it]==i
            cal=~test
            assert np.all(rr[~it][cal]==(i^1)) and not np.isin(uh,[i,i^1]).any()
            def objective(b):
                return -log_softmax(b*logits[cal],axis=1)[np.arange(cal.sum()),truth[cal]].mean()
            opt=minimize_scalar(objective,bounds=(.1,5.),method='bounded')
            assert opt.success
            adj=softmax(opt.x*logits[test],axis=1)
            assert np.array_equal(adj.argmax(1),output[test].argmax(1))
            raw=metrics(truth[test],output[test])
            corrected=metrics(truth[test],adj)
            rows.append([arch,M[m],i+1,(i^1)+1,t,tag,version,raw[0],raw[3],corrected[3],opt.x])
            prows.extend([[arch,M[m],i+1,t,tag,version,j,int(truth[test][j]),*pr] for j,pr in enumerate(output[test])])
    for vi,t in enumerate(names):
        if t=='acc':continue
        p=props[h,m,vi,tr].reshape(-1,12).astype('float64')
        p/=p.sum(1,keepdims=True)
        evaluate('exact',0,t,p)
        for rn,q in routes(p,uh,yh):
            if rn.startswith('donor'):
                v=int(rn[-1])
                assert np.allclose(splice(q,q,hard),q)
                evaluate('exchange',v,t,q)
                evaluate('true_exact',v,t,splice(p,q,hard))
                evaluate('rest_exact',v,t,splice(q,p,hard))
    return rows,prows
if __name__=='__main__':
    dd=np.load(P/'teach_pairs.npz')
    feats,u,y,names,props=(dd[k] for k in ['features','u','y','names','p'])
    results=[];prows=[]
    with threadpool_limits(limits=1),ProcessPoolExecutor(max_workers=7,mp_context=mp.get_context('fork')) as pool:
        args=[(h,m,k) for h in range(7) for m in range(2) for k in ['linear','rbf']]
        for rows,pre in pool.map(job,args):
            results+=rows;prows+=pre
    ix=['student','pre','test','calibration','target','route']
    met=['f1','raw_nll','scaled_nll','beta']
    a=pd.DataFrame(results,columns=ix+['version']+met)
    a.to_csv(P/'paired_calibration_folds.csv',index=False)
    pd.DataFrame(prows,columns=['student','pre','test','target','route','version','endpoint','label']+['p'+str(j) for j in range(12)]).to_csv(P/'paired_outputs.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    b=a.groupby(ix)[met].mean().reset_index()
    table=b.groupby(['student','pre','target','route'])[met].mean()
    table.to_csv(P/'paired_calibration.csv')
    e=table.xs('exact',level='route')-table.xs('exchange',level='route')
    print(e.round(5).to_string())
    print(table.groupby(level='route').mean().round(5).to_string())

