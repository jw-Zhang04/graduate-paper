"""Independent read-only source replay. Writes only compact summaries beside this script."""
import io,json,hashlib,numpy as np,pandas as pd
from zipfile import ZipFile
from pathlib import Path
from functools import lru_cache
from itertools import permutations,combinations
B=Path(r'D:\Work\毕业论文');root=B/'studies/kd_joint_20261220'
source=Path(r'C:\Users\ASUS\Downloads\HAR_Intervention_1f00449d.zip')
out=Path(__file__).resolve().parent
foldpath=root/'mechanism_20261222/projection/boundary/matched/folds.csv'
f=pd.read_csv(foldpath);z=ZipFile(source)
P=pd.read_csv(z.open('investigation/results/pair_index.csv.gz'),compression='gzip')
cache={};inputs=[source,foldpath,B/'data/WISDM_507.zip']
def read(n):
    if n not in cache: cache[n]=np.load(io.BytesIO(z.read('investigation/results/runs/'+n)),allow_pickle=False)
    return cache[n]
def manifest(ds):
    p=root/'independent_20261222/results/train.csv' if ds=='AICOS' else root/'selection/results'/ds/'train.csv.gz'
    if p not in inputs:inputs.append(p)
    t=pd.read_csv(p);t['row']=np.arange(len(t));t['h']=t.person.map(f[f.ds==ds].set_index('person').fold)
    return t[t.h>0].reset_index(drop=True)
def flow():
    parts=[];m=['pair','full','third','netDC','netOC','netDO'];n_all=0;ties=0;sizes={}
    for ds in P.ds.unique():
        t=manifest(ds);sizes[ds]=[len(t),t.person.nunique()]
        for h in [1,2,3]:
            q=P[(P.ds==ds)&(P.h==h)];idx=t.index[t.h==h];n=f'{ds}_{h}';p=read(n+'.npz')
            assert np.array_equal(t.loc[idx,'row'],p['eval_idx']) and np.array_equal(t.loc[idx,'person'],p['subject']) and np.array_equal(t.loc[idx,'y'],p['y'])
            i=np.r_[idx.get_indexer(q.left),idx.get_indexer(q.right)];a=np.r_[q.i,q.j];b=np.r_[q.j,q.i]
            assert min(i)>=0 and np.array_equal(t.loc[q.left,'person'],q.person) and np.array_equal(t.loc[q.right,'person'],q.person) and np.array_equal(t.loc[q.left,'y'],q.i) and np.array_equal(t.loc[q.right,'y'],q.j)
            for seed in [36101,36102]:
                st={}
                for arm in ['P3','P6','M3','M6','Plus','Minus']:
                    l=read(f'{n}_{seed}_{arm}.npz')['logits'];margin=l[i,a]-l[i,b];ties+=int(sum(margin==0));n_all+=len(a)
                    st[arm]=np.where(l[i].argmax(1)==a,0,np.where(margin<0,1,2))
                def c(new,old):
                    nn,oo=st[new],st[old];avg=lambda v:v.astype(float).reshape(2,-1).mean(0)*100
                    net=lambda i,j:avg((oo==i)&(nn==j))-avg((oo==j)&(nn==i))
                    dc,oc,do=net(1,0),net(2,0),net(1,2)
                    return np.column_stack([dc+do,dc+oc,do-oc,dc,oc,do])
                for label,arr in [('M6-M3',c('M6','M3')),('I',c('M6','P6')-c('M3','P3'))]:
                    d=q[['ds','person','action','close','high']].copy();d['seed']=seed;d['contrast']=label;d[m]=arr;parts.append(d)
    assert ties==0
    a=pd.concat(parts);r=[]
    for scope in ['close','near_minus_far','high_minus_low_close']:
        t=a if scope!='high_minus_low_close' else a[a.close]
        k='high' if scope=='high_minus_low_close' else 'close';g=t.groupby(['ds','contrast','person','action','seed',k])[m].mean()
        if scope=='close':g=g.xs(True,level=k)
        elif k=='high':g=(g.xs(1.,level=k)-g.xs(0.,level=k)).dropna()
        else:g=(g.xs(True,level=k)-g.xs(False,level=k)).dropna()
        r.append(g.reset_index().assign(scope=scope))
    r=pd.concat(r).groupby(['scope','contrast','ds','person','seed'])[m].mean()
    o=pd.read_csv(z.open('investigation/results/flow_people.csv')).set_index(r.index.names)
    err=float(abs(r-o.loc[r.index,m]).max().max());assert err<1e-12
    rng=np.random.default_rng(812777);rows=[];seeds=[]
    for (sc,c),t in r.groupby(level=['scope','contrast']):
        if sc=='close' or c=='I':
            arr=[];ct=[];nmain=0
            for ds,v in t.groupby(level='ds'):
                x=v.groupby(level='person').mean().values;vv=x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
                for i,k in enumerate(m): rows.append([sc,c,ds,len(x),k,x[:,i].mean(),*np.quantile(vv[:,i],[.025,.975])])
                for seed,s in v.groupby(level='seed'):
                    for k in m:seeds.append([sc,c,ds,seed,k,s[k].mean()])
                if ds!='KU':arr.append(vv);ct.append(x.mean(0));nmain+=len(x)
            for i,k in enumerate(m):rows.append([sc,c,'main_equal',nmain,k,np.mean(ct,0)[i],*np.quantile(np.mean(arr,0)[:,i],[.025,.975])])
    pd.DataFrame(rows,columns='scope contrast ds people metric mean lo95 hi95'.split()).to_csv(out/'flow_joint_ci_pp.csv',index=False)
    pd.DataFrame(seeds,columns='scope contrast ds seed metric mean'.split()).to_csv(out/'flow_seed_pp.csv',index=False)
    return dict(raw_endpoints=n_all,ties=ties,replay_rows=len(r),max_abs_error=err,physical_windows_people={k:list(map(int,v)) for k,v in sizes.items()},bootstrap_seed=812777,bootstrap_draws=10000)
def wisdm():
    t=manifest('WISDM');p=P.query('ds=="WISDM"')
    gy=np.empty(len(t));ac=np.empty((len(t),300));verified=0;maxgap=0;mind=10000
    with ZipFile(B/'data/WISDM_507.zip') as src:
        for pid,g0 in t.groupby('person'):
            frames=[]
            for s in ('accel','gyro'):
                df=pd.read_csv(io.BytesIO(src.read(f'wisdm-dataset/raw/phone/{s}/data_{pid}_{s}_phone.txt').replace(b';',b'')),header=None);assert df[0].eq(pid).all();frames.append(df)
            for k,g in g0.groupby('y'):
                a=[v.loc[v[1]=='ABCDE'[k],2:].drop_duplicates().to_numpy() for v in frames]
                starts=max(v[0,0] for v in a)+g.window.to_numpy()*2000000000
                for si,v in enumerate(a):
                    tt=np.rint(v[:,0]).astype('int64');order=np.argsort(tt,kind='stable');tt=tt[order];vv=v[order,1:4];ts,ind,n=np.unique(tt,return_index=True,return_counts=True);xyz=np.add.reduceat(vv,ind,axis=0)/n[:,None]
                    for row,start in zip(g.index,starts):
                        i,j=np.searchsorted(ts,[start,start+2000000000]);ticks=ts[i:j]-start
                        mg=np.diff(ticks,prepend=0,append=2000000000).max();assert j-i>=32 and mg<=150000000;maxgap=max(maxgap,mg);mind=min(mind,j-i)
                        xx=np.stack([np.interp(np.arange(100)*20000000,ticks,c) for c in xyz[i:j].T],1).astype('float32').astype(float)
                        if si==1:gy[row]=np.sqrt(np.mean(xx**2));verified+=1
                        else:ac[row]=xx.ravel()/np.sqrt(np.mean(xx**2))
    g=abs(np.log(gy[p.left])-np.log(gy[p.right]));ad=np.sqrt(np.mean((ac[p.left]-ac[p.right])**2,axis=1))
    return dict(verified_windows=verified,people=int(t.person.nunique()),pairs=len(p),max_gap_ns=int(maxgap),min_observations=int(mind),gyro_proxy_error=float(abs(g-p.gyro_gap).max()),high_agreement=int(np.sum((g>p.gyro_gap_th)==p.high.astype(bool))),acc_distance_error=float(abs(ad-p.distance).max()),close_agreement=int(np.sum((ad<=p.distance_th)==p.close)))
@lru_cache(None)
def order(k):return np.array([np.argsort(p) for p in permutations(range(k))])
def cert(zz,w,y):
    k=zz.shape[1];pred=zz.argmax(1);pred2=w.argmax(1);ok=(np.sum(zz==zz.max(1,keepdims=True),1)==1)&(np.sum(w==w.max(1,keepdims=True),1)==1)
    rr=cc=th=wh=den=0
    for c in range(k):
        g=(y==c)&ok;M=np.zeros((k,k),int);np.add.at(M,(pred[g],pred2[g]),1)
        rr+=sum(min(M[i,j],M[j,i])for i,j in combinations(range(k),2));oo=order(k);cc+=np.min(np.sum((oo[:,:,None]>oo[:,None,:])*M,axis=(1,2)))
        for i,j in combinations([x for x in range(k) if x!=c],2):
            p=zz[y==c,i]-zz[y==c,j];q=w[y==c,i]-w[y==c,j];den+=len(p)
            u=np.sign(q[np.argsort(p,kind='stable')]);th+=min(np.sum(u<0)+min(0,np.cumsum(u).min(initial=0)),np.sum(u>0));wh+=np.sum((p*q)<0)
    return 100*rr/len(y),100*cc/len(y),100*th/den,100*wh/den
def certificates():
    t=pd.read_csv(z.open('investigation/results/certificates.csv'));rows=[]
    for (ds,h),q in t.groupby(['ds','h']):
        a=read(f'{ds}_{h}.npz');y=a['y'];s=a['subject']
        for r in q.itertuples():
            if r.contrast.startswith('seeds_'):src=dst=r.contrast[6:];u,v=36101,36102
            else:src,dst=r.contrast.split('_to_');u=v=r.seed
            ix=s==r.person;rr=cert(read(f'{ds}_{h}_{u}_{src}.npz')['logits'][ix].astype(float),read(f'{ds}_{h}_{v}_{dst}.npz')['logits'][ix].astype(float),y[ix])
            rows.append([r.ds,r.person,r.contrast,r.seed,*rr,r.reversal,r.cycle,r.wrong_pair_threshold,r.wrong_pair_changed])
    a=pd.DataFrame(rows,columns=['ds','person','contrast','seed','r','c','t','w','r0','c0','t0','w0'])
    errors={x:float(abs(a[x]-a[x+'0']).max())for x in ['r','c','t','w']};assert max(errors.values())<1e-12
    strength=a.query('contrast=="Minus_to_Plus"').assign(add=lambda d:d.c-d.r).groupby('ds').agg(n=('add',lambda x:sum(x>1e-9)),max=('add','max'));strength.to_csv(out/'cycle_strengthening.csv')
    q=a[a.ds!='KU'].groupby(['ds','person','contrast'])[['c','t']].mean().unstack('contrast');delta=q.xs('Minus_to_Plus',axis=1,level=1)-q.xs('seeds_P6',axis=1,level=1)
    rng=np.random.default_rng(661);b=[v.values[rng.integers(len(v),size=(20000,len(v)))].mean(1)for _,v in delta.groupby(level=0)]
    mean=delta.groupby(level=0).mean().mean();ci=np.quantile(np.mean(b,axis=0),[.025,.975],axis=0)
    pd.DataFrame(dict(metric=['cycle','wrong_pair_threshold'],mean=mean.values,lo95=ci[0],hi95=ci[1],people_positive=(delta>0).sum().values)).to_csv(out/'certificate_seed_control_pp.csv',index=False)
    return dict(records=len(a),max_abs_errors=errors,bootstrap_draws=20000,bootstrap_seed=661)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
if __name__=='__main__':
    receipt=dict(flow=flow(),wisdm=wisdm(),certificates=certificates(),input_sha256={str(p):sha(p) for p in inputs})
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False),encoding='utf8')
    print(receipt)
