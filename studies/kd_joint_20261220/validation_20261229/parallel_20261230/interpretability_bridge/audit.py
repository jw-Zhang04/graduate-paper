"""Cross-seed P3 anchor, fixed close pairs. Descriptive previously fitted models."""
from pathlib import Path
from zipfile import ZipFile
import io,json,hashlib
import numpy as np,pandas as pd
B=Path(r'D:\Work\毕业论文');root=B/'studies/kd_joint_20261220';OUT=Path(__file__).resolve().parent
SOURCE=Path(r'C:\Users\ASUS\Downloads\HAR_Intervention_1f00449d.zip')
FOLDS=root/'mechanism_20261222/projection/boundary/matched/folds.csv'
z=ZipFile(SOURCE);folds=pd.read_csv(FOLDS);inputs=[SOURCE,FOLDS]
p=pd.read_csv(z.open('investigation/results/pair_index.csv.gz'),compression='gzip').query('close==True')
def read(n):return np.load(io.BytesIO(z.read('investigation/results/runs/'+n+'.npz')),allow_pickle=False)
def tload(ds):
    q=root/'independent_20261222/results/train.csv' if ds=='AICOS' else root/'selection/results'/ds/'train.csv.gz'
    inputs.append(q);t=pd.read_csv(q);t['row']=np.arange(len(t));t['fold']=t.person.map(folds[folds.ds==ds].set_index('person').fold)
    return t[t.fold.isin([1,2,3])].reset_index(drop=True)
metrics=['A2','AK','G','DC','OC','DO']
def flow(new,old):
    net=lambda i,j:100*(((old==i)&(new==j)).astype(float)-((old==j)&(new==i)).astype(float))
    dc,oc,do=net(1,0),net(2,0),net(1,2)
    return np.column_stack([dc+do,dc+oc,do-oc,dc,oc,do])
parts=[];ties=0;anchor_ties=0;sizes={}
for ds in p.ds.unique():
    t=tload(ds);sizes[ds]=[len(t),int(t.person.nunique())]
    for h in [1,2,3]:
        n=f'{ds}_{h}';q=p[(p.ds==ds)&(p.h==h)];idx=t.index[t.fold==h];meta=read(n)
        assert np.array_equal(t.loc[idx,'row'],meta['eval_idx']) and np.array_equal(t.loc[idx,'person'],meta['subject']) and np.array_equal(t.loc[idx,'y'],meta['y'])
        i=np.r_[idx.get_indexer(q.left),idx.get_indexer(q.right)];a=np.r_[q.i,q.j];b=np.r_[q.j,q.i]
        assert min(i)>=0 and np.array_equal(t.loc[q.left,'person'],q.person) and np.array_equal(t.loc[q.right,'person'],q.person) and np.array_equal(meta['y'][i],a)
        for seed in [36101,36102]:
            anchor=read(f'{n}_{72203-seed}_P3')['logits'][i].astype(float)
            anchor_wrong=anchor.copy();u=np.arange(len(a));anchor_wrong[u,a]=-np.inf
            maxw=anchor_wrong.max(1);prob_tie=(anchor_wrong==maxw[:,None]).sum(1)>1
            anchor_ties+=int(prob_tie.sum());rank1=anchor_wrong[u,b]==maxw
            anchor_correct=anchor.argmax(1)==a
            A2anchor=(anchor[u,a]>anchor[u,b]);AKanchor=anchor_correct
            d=pd.concat([q[['person','action']],q[['person','action']]],ignore_index=True)
            d['true']=a;d['op']=b;d['ds']=ds;d['seed']=seed;d['fold']=h;d['anchor_designated_strongest']=rank1;d['anchor_correct']=anchor_correct
            d['anchor_A2']=A2anchor.astype(float)*100;d['anchor_AK']=AKanchor.astype(float)*100
            d['anchor_G']=d.anchor_A2-d.anchor_AK;d['anchor_tied']=prob_tie
            st={}
            for arm in ['M6','M3','P6','P3']:
                l=read(f'{n}_{seed}_{arm}')['logits'][i];m=l[u,a]-l[u,b]
                ties+=int((m==0).sum());st[arm]=np.where(l.argmax(1)==a,0,np.where(m<0,1,2))
            d['own_P3_A2']=(st['P3']!=1)*100;d['own_P3_AK']=(st['P3']==0)*100;d['own_P3_G']=(st['P3']==2)*100
            for name,arr in [('I',flow(st['M6'],st['P6'])-flow(st['M3'],st['P3'])),('M6-M3',flow(st['M6'],st['M3']))]:
                e=d.copy();e['contrast']=name;e[metrics]=arr;parts.append(e)
assert ties==anchor_ties==0
r=pd.concat(parts,ignore_index=True)
# Anchor coverage and actual same-seed baseline accuracy by stratum. Grouped at same endpoint support as effects.
s=r[r.contrast=='I'];cv=s.groupby(['ds','person','action','true','seed','anchor_designated_strongest','anchor_correct']).agg(n=('op','size'),A2=('anchor_A2','mean'),AK=('anchor_AK','mean'),G=('anchor_G','mean'),cross_P3_A2=('own_P3_A2','mean'),cross_P3_AK=('own_P3_AK','mean'),cross_P3_G=('own_P3_G','mean')).reset_index()
coverage=cv.groupby(['ds','anchor_designated_strongest','anchor_correct']).agg(endpoint_rows=('n','sum'),people=('person','nunique')).reset_index()
coverage.to_csv(OUT/'coverage.csv',index=False)
# Full strata effects: common-support only for high-low differences, preserve actual count separately.
rng=np.random.default_rng(30012026);rows=[];seeds=[]
gkeys=['ds','contrast','person','action','true','seed']
def report(r,factor,eligible):
    a=r if eligible is None else r[r.anchor_correct==eligible]
    g=a.groupby(gkeys+[factor])[metrics].mean()
    plus=g.xs(True,level=factor);minus=g.xs(False,level=factor)
    both=plus.index.intersection(minus.index)
    # explicit common support; same persons, same actions, same true side, same seed
    for label,v in [('true',plus.loc[both]),('false',minus.loc[both]),('true_minus_false',plus.loc[both]-minus.loc[both])]:
        per=v.groupby(level=['ds','contrast','person','seed']).mean()
        pp=per.groupby(level=['ds','contrast','person']).mean()
        for name,d in pp.groupby(level='contrast'):
            bc=[];be=[];nmain=0
            for ds,xx in d.groupby(level='ds'):
                x=xx.values;bs=x[rng.integers(len(x),size=(20000,len(x)))].mean(1)
                for i,k in enumerate(metrics):rows.append([factor,str(eligible),label,name,ds,len(x),k,x[:,i].mean(),*np.quantile(bs[:,i],[.025,.975])])
                for seed,j in per.xs((ds,name),level=('ds','contrast')).groupby(level='seed'):
                    for k in metrics:seeds.append([factor,str(eligible),label,name,ds,seed,k,j[k].mean()])
                if ds!='KU':bc.append(bs);be.append(x.mean(0));nmain+=len(x)
            if len(bc)==3:
                for i,k in enumerate(metrics):rows.append([factor,str(eligible),label,name,'main_equal',nmain,k,np.mean(be,0)[i],*np.quantile(np.mean(bc,0)[:,i],[.025,.975])])
# preordered primary, then two truth-status checks and truth-status-only foil
report(r,'anchor_designated_strongest',None)
report(r,'anchor_designated_strongest',True)
report(r,'anchor_designated_strongest',False)
report(r,'anchor_correct',None)
cols='stratifier anchor_correct_filter level contrast ds people metric point_pp lo95 hi95'.split()
table=pd.DataFrame(rows,columns=cols);table.to_csv(OUT/'effects.csv',index=False)
pd.DataFrame(seeds,columns='stratifier anchor_correct_filter level contrast ds seed metric point_pp'.split()).to_csv(OUT/'seed_effects.csv',index=False)
# Secondary diagnostic: proportions of true-op strongest and anchor errors person-balanced with common grouping, no model outcome in stratum definition.
a=s.assign(real_op=s.anchor_designated_strongest*100,anchor_error=(~s.anchor_correct)*100).groupby(['ds','person','action','true','seed'])[['real_op','anchor_error','anchor_A2','anchor_AK','anchor_G','own_P3_A2','own_P3_AK','own_P3_G']].mean().groupby(['ds','person']).mean().groupby('ds').mean();a.to_csv(OUT/'anchor_profile.csv')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
receipt=dict(source_windows_people=sizes,close_pair_count=len(p),comparison_rows=len(r),endpoint_rows=len(s),unique_source_people=int(s[['ds','person']].drop_duplicates().shape[0]),tie_endpoints=ties,tie_other_seed_anchor_wrong=anchor_ties,bootstrap_seed=30012026,bootstrap_draws=20000,input_sha256={str(p):sha(p) for p in inputs})
(OUT/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8')
print(receipt);print('ANCHOR PROFILE',a.round(3).to_string());print(table.query("ds=='main_equal' and metric in ['G','A2','AK','DC','OC','DO']").round(3).to_string(index=False))
