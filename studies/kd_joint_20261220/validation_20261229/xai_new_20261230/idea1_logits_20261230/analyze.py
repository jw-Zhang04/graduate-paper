from pathlib import Path
import numpy as np,pandas as pd,zipfile,io,hashlib,json,re,itertools
R=Path(__file__).resolve().parent
BASE=R.parent
EPS=1e-4; SEEDS=(24101,24102); ARMS="LS10 P3 M3 S3 P6 M6 S6".split()
LIBS=('MOT','AICOS','WISDM','KU')
EXPECTED={'MOT':(18,8072),'AICOS':(16,1807),'WISDM':(36,16054),'KU':(13,2698)}
HASH={'HAR07_full.zip':'806de52410e5c9e053049ef1b9915ded9b8c142415e2ca4b65d5b5bccc41d551','HAR17_full.zip':'8ad3ea589db140b1b53b84d3b78d911161d86d916967aac6b85ed929cdfa1abc'}
bounds=[]; witnesses=[]; stable=[]; blind=[]; manifests=[]
def sign(x):
    return np.where(x>EPS,1,np.where(x< -EPS,-1,0)).astype(np.int16)
def center(x): return x-x.mean(1,keepdims=True)
def rank(z):
    ij=np.array(list(itertools.combinations(range(z.shape[1]),2)))
    return sign(z[:,ij[:,0]]-z[:,ij[:,1]]),ij
def winners(z):
    p=z.argmax(1); m=np.sort(z,axis=1)[:,-1]-np.sort(z,axis=1)[:,-2]
    return p,m
def paircert(a,b,m,seed,name,validate=False):
    u,mu=winners(a);v,mv=winners(b)
    ok=(u!=v)&(mu>EPS)&(mv>EPS)
    for person,ind in m.groupby('person').groups.items():
        ind=np.array(list(ind));count=0;nchanged=int(ok[ind].sum())
        for y in np.unique(m.y.iloc[ind]):
            ii=ind[(m.y.iloc[ind].to_numpy()==y)&ok[ind]]
            for c,d in itertools.combinations(range(a.shape[1]),2):
                i=ii[(u[ii]==c)&(v[ii]==d)];j=ii[(u[ii]==d)&(v[ii]==c)]
                i=i[np.argsort(m.native_eval_row.iloc[i].to_numpy())];j=j[np.argsort(m.native_eval_row.iloc[j].to_numpy())]
                k=min(len(i),len(j));count+=k
                if not validate:
                    for x,w in zip(i[:k],j[:k]):
                        rec=dict(library=m.library.iloc[x],fold=int(m.source_fold.iloc[x]),person=person,y=int(y),seed=seed,contrast=name,c=int(c),d=int(d))
                        for prefix,q in [('ab',x),('ba',w)]:
                            rec.update({prefix+'_'+key:m[key].iloc[q] for key in ['native_eval_row','paired_row','record','start']})
                            rec.update({prefix+'_old_pair_margin':float(a[q,u[q]]-a[q,v[q]]),prefix+'_new_pair_margin':float(b[q,v[q]]-b[q,u[q]]),prefix+'_old_top_margin':float(mu[q]),prefix+'_new_top_margin':float(mv[q])})
                        witnesses.append(rec)
        if validate: assert count==0
        else: bounds.append(dict(library=m.library.iloc[ind[0]],fold=int(m.source_fold.iloc[ind[0]]),person=person,seed=seed,contrast=name,n=len(ind),nchanged=nchanged,n_bound=count,bound_pct=100*count/len(ind)))
def load_np(z,n):
    return np.load(io.BytesIO(z.read(n)),allow_pickle=False)
def calc_blind(m,seed,z,pred,other):
    obs,pairs=rank(z['S6']); base,_=rank(z['M6']); est,_=rank(pred); sid,_=rank(other['S6'])
    valid=(pairs[:,0][None,:]!=m.y.to_numpy()[:,None])&(pairs[:,1][None,:]!=m.y.to_numpy()[:,None])&(obs!=0)
    for person,ind in m.groupby('person').groups.items():
        ii=np.array(list(ind));v=valid[ii];t=obs[ii][v];n=len(t);assert n>0
        score=lambda pred:float(np.mean((pred[ii][v]==t)+.5*(pred[ii][v]==0))*100)
        p,b,s=score(est),score(base),score(sid)
        blind.append(dict(library=m.library.iloc[ii[0]],fold=int(m.source_fold.iloc[ii[0]]),person=person,seed=seed,n_windows=len(ii),n_valid_pairs=n,estimate_accuracy=p,M6_accuracy=b,S6_other_seed_accuracy=s,improvement_pp=p-b,benchmark_gap_pp=p-s,centered_residual_RMS=float(np.sqrt(np.mean((pred[ii]-center(z['S6'][ii]))**2))),M6_RMS=float(np.sqrt(np.mean((center(z['M6'][ii])-center(z['S6'][ii]))**2)))))
def calc_stability(m,z):
    rank1,pairs=rank(z[0]['P3']); valid=(pairs[:,0][None,:]!=m.y.to_numpy()[:,None])&(pairs[:,1][None,:]!=m.y.to_numpy()[:,None])
    ra=[{key:rank(s[key])[0] for key in ARMS} for s in z]
    ds=[{'C_P':r['P6']-r['P3'], 'C_M':(r['M6']-r['P6'])-(r['M3']-r['P3']), 'C_S':(r['S6']-r['M6'])-(r['S3']-r['M3']), 'SM3':r['S3']-r['M3'],'SM6':r['S6']-r['M6']} for r in ra]
    for person,ind in m.groupby('person').groups.items():
        ii=np.array(list(ind));v=valid[ii]
        for name in ds[0]:
            a,b=ds[0][name][ii],ds[1][name][ii]; raw=np.mean((a*b)[v]);null_sum=0;den=0
            for y in np.unique(m.y.iloc[ii]):
                jj=(m.y.iloc[ii].to_numpy()==y)
                use=v[jj][0]
                n=jj.sum()
                null_sum+=n*np.sum(a[jj][:,use].mean(0)*b[jj][:,use].mean(0));den+=n*use.sum()
            null=null_sum/den; energy=np.mean(((a*a+b*b)*.5)[v]); both=(a!=0)&(b!=0)&v
            stable.append(dict(library=m.library.iloc[ii[0]],fold=int(m.source_fold.iloc[ii[0]]),person=person,contrast=name,n_windows=len(ii),n_pairs=int(v.sum()),raw_dot=float(raw),null_dot=float(null),centered_dot=float(raw-null),energy=float(energy),nonzero_fraction=float(((a!=0)|(b!=0))[v].mean()),both_nonzero=int(both.sum()),opposite_if_both=float((a[both]*b[both]<0).mean()) if both.any() else np.nan,cosine=float(raw/np.sqrt(np.mean((a*a)[v])*np.mean((b*b)[v]))) if np.any(a[v]) and np.any(b[v]) else np.nan))
# Unit test: opposite swap; every observation qualifies and requires one error.
m_test=pd.DataFrame({'library':['test']*2,'person':[1]*2,'y':[0]*2,'source_fold':[1]*2,'native_eval_row':[11,12],'paired_row':[11,12],'record':['x','x'],'start':[0,1]})
paircert(np.array([[2.,1.],[1.,2.]]),np.array([[1.,2.],[2.,1.]]),m_test,0,'TEST')
assert bounds.pop()['n_bound']==1; assert len(witnesses)==1;witnesses.clear()
# Fixed source zip, verify byte identity and structure
for filename,sha in HASH.items():
    fp=BASE/filename
    assert hashlib.sha256(fp.read_bytes()).hexdigest()==sha
    with zipfile.ZipFile(fp) as f:
        assert f.testzip() is None
        root=f.namelist()[0].split('/')[0]
        for lib in LIBS:
            ns=[n for n in f.namelist() if '/endpoints/'+lib+'_' in n and n.endswith('all_source_validation_logits.npz')]
            if not ns: continue
            assert len(ns)==6
            seen_person=set();seen_rows=set();seen_records=set()
            for fold in (1,2,3):
                train=''.join(str(i) for i in (1,2,3) if i!=fold)
                mp=f'{root}/metadata/{lib}_V{fold}_query.csv';m=pd.read_csv(io.BytesIO(f.read(mp)));m['library']=lib
                trainperson=set(pd.read_csv(io.BytesIO(f.read(f'{root}/metadata/{lib}_T{train}_train.csv'))).person);assert not trainperson.intersection(m.person)
                assert (m.source_fold==fold).all() and not m.duplicated(['person','record','start']).any()
                assert m.native_eval_row.is_unique and m.paired_row[m.paired_row>=0].is_unique
                assert not seen_person.intersection(m.person);seen_person.update(m.person)
                assert not seen_rows.intersection(m.native_eval_row);seen_rows.update(m.native_eval_row)
                rec=set(zip(m.person,m.record,m.start));assert not seen_records.intersection(rec);seen_records.update(rec)
                # Predict without accessing S6; close only after predictions constructed.
                arrays=[];preds=[]
                for seed in SEEDS:
                    n=f'{root}/endpoints/{lib}_T{train}_V{fold}_s{seed}/all_source_validation_logits.npz'
                    with load_np(f,n) as q:
                        assert set(q.files)==set(ARMS+['person','y','native_eval_row','paired_row'])
                        for k in ['person','y','native_eval_row','paired_row']: assert np.array_equal(q[k],m[k].to_numpy()),(n,k)
                        z={k:q[k].astype(float) for k in ARMS if k!='S6'}
                        pred=center(z['M6'])+center(z['S3'])-center(z['M3'])
                    arrays.append(z);preds.append(pred)
                    manifests.append(dict(library=lib,fold=fold,seed=seed,n=len(m),n_people=m.person.nunique(),input_zip=filename,endpoint=n,sha256=hashlib.sha256(f.read(n)).hexdigest()))
                for idx,seed in enumerate(SEEDS):
                    n=f'{root}/endpoints/{lib}_T{train}_V{fold}_s{seed}/all_source_validation_logits.npz'
                    with load_np(f,n) as q: arrays[idx]['S6']=q['S6'].astype(float)
                    for k,z in arrays[idx].items(): assert z.shape==preds[idx].shape and np.isfinite(z).all()
                for i,seed in enumerate(SEEDS):
                    z=arrays[i]
                    for a,b in [('P3','M3'),('P6','M6'),('M3','S3'),('M6','S6'),('P3','P6'),('M3','M6'),('S3','S6')]:
                        paircert(z[a],z[b],m,seed,a+'->'+b)
                    paircert(z['M6'],z['M6']/1.7+np.linspace(-.4,.4,z['M6'].shape[1]),m,seed,'SYNTH',True)
                    calc_blind(m,seed,z,preds[i],arrays[1-i])
                for a in ARMS: paircert(arrays[0][a],arrays[1][a],m,'24101->24102',a+' seed change')
                calc_stability(m,arrays)
            assert (len(seen_person),len(seen_rows))==EXPECTED[lib],(lib,len(seen_person),len(seen_rows))
def save(a,name):
    d=pd.DataFrame(a);d.to_csv(R/name,index=False);return d
B=save(bounds,'bias_person_seed.csv');W=save(witnesses,'strict_counterexamples.csv');S=save(stable,'stability_person.csv');L=save(blind,'blind_reconstruction_person_seed.csv');save(manifests,'source_manifest.csv')
# Confirm witness pairing disjoint, counts exactly match strict bound
assert ((W[['ab_old_pair_margin','ba_old_pair_margin','ab_new_pair_margin','ba_new_pair_margin','ab_old_top_margin','ba_old_top_margin','ab_new_top_margin','ba_new_top_margin']]>EPS).all().all())
key=['library','fold','person','seed','contrast']
wa=pd.concat([W[key+['ab_native_eval_row']].rename(columns={'ab_native_eval_row':'row'}),W[key+['ba_native_eval_row']].rename(columns={'ba_native_eval_row':'row'})]);assert not wa.duplicated(key+['row']).any()
# seed-average on people, then 3 libraries with equal weights; KU separately
bs=B.groupby(['library','person','contrast'],as_index=False).bound_pct.mean().pivot(index=['library','person'],columns='contrast',values='bound_pct').reset_index()
bs['primary']=bs['M6->S6']-bs['M3->S3']
ss=S[S.contrast=='C_S'][['library','person','centered_dot']].rename(columns={'centered_dot':'primary'})
ll=L.groupby(['library','person'],as_index=False).improvement_pp.mean().rename(columns={'improvement_pp':'primary'})
rng=np.random.default_rng(20261230);res=[]
for name,v in [('bias_bound_difference_pp',bs),('crossseed_centered_dot',ss),('blind_rank_improvement_pp',ll)]:
    draws={};means={}
    for lib in LIBS:
        x=v[v.library==lib].primary.to_numpy();assert len(x)==EXPECTED[lib][0]
        draws[lib]=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(1);means[lib]=x.mean()
        low,high=np.quantile(draws[lib],[.05/6,1-.05/6]);res.append(dict(metric=name,scope=lib,npeople=len(x),estimate=means[lib],low98_333=low,high98_333=high))
    d=np.mean([draws[k] for k in LIBS[:3]],axis=0);low,high=np.quantile(d,[.05/6,1-.05/6])
    res.append(dict(metric=name,scope='MAIN3_equal_dataset',npeople=70,estimate=np.mean([means[k] for k in LIBS[:3]]),low98_333=low,high98_333=high))
save(res,'primary_intervals.csv')
B.groupby(['library','contrast'],as_index=False).bound_pct.mean().to_csv(R/'bias_dataset.csv',index=False)
S.groupby(['library','contrast'],as_index=False)[['raw_dot','null_dot','centered_dot','energy','nonzero_fraction','opposite_if_both','cosine']].mean().to_csv(R/'stability_dataset.csv',index=False)
L.groupby('library',as_index=False)[['estimate_accuracy','M6_accuracy','S6_other_seed_accuracy','improvement_pp','benchmark_gap_pp','centered_residual_RMS','M6_RMS']].mean().to_csv(R/'blind_dataset.csv',index=False)
print(pd.DataFrame(res).to_string(index=False));print('strict disjoint witnesses',len(W))
