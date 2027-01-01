"""Paired HAR reanalysis. Input is the archived HAR_Gait_23d3fcea.zip file."""
import argparse
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

SEEDS = [36101, 36102]
BOOT = 20000
RSEED = 20261231
KEY = ['ds','pair','person']
DS = ['AICOS','MOT','WISDM','KU']
ARMS = ['CE','LS10','P3','P6','M3','M6','S3a','S6a']
INDEX = ['person','device','row','act','fold']
def csv(z, name):
    with z.open('gait/'+name) as f:
        return pd.read_csv(f,compression='gzip' if name.endswith('.gz') else None)

def comparisons(z):
    a=csv(z,'natural_person.csv')
    a=a[a.ds!='KU'].pivot(index=['ds','person'],columns='arm',values='macro_f1')
    assert len(a)==70 and a.notna().all().all()
    return pd.DataFrame({'S6a-P3':a.S6a-a.P3, 'P6-P3':a.P6-a.P3,
        'S6a-P6':a.S6a-a.P6, 'S3a-P3':a.S3a-a.P3, 'S6a-S3a':a.S6a-a.S3a,
        'interaction':(a.S6a-a.P6)-(a.S3a-a.P3)})

def joint(z):
    pr=csv(z,'probe_predictions.csv.gz')
    parts=[]
    for ds in DS:
        meta=csv(z,ds+'_arrow.csv.gz')
        assert not meta.row.duplicated().any()
        label=meta.set_index('act').y.to_dict()
        for h,sub in meta.groupby('fold'):
            sub=sub.reset_index(drop=True)
            sub['idx']=sub.index
            table=pr[(pr.ds==ds)&(pr.fold==h)]
            rows=table.merge(sub[INDEX+['idx']],how='left',on=INDEX,validate='many_to_one')
            assert rows.idx.notna().all() and not rows.duplicated(['row','pair']).any()
            for seed in SEEDS:
                lg={}
                for arm in ARMS:
                    name=f'gait/predictions/{ds}_{h}_{seed}_{arm}.npz'
                    with np.load(z.open(name),allow_pickle=False) as f:
                        lg[arm]=f['z'][0]
                        assert lg[arm].shape==(len(sub),len(label))
                for pair,t in rows.groupby('pair'):
                    first,second=pair.split('-')
                    assert set(t.act)=={first,second}
                    i=t.idx.to_numpy()
                    truth=(t.act==second).to_numpy()
                    yy=t.act.map(label).to_numpy()
                    def correct(field):
                        return ((t[field].to_numpy()>=.5)==truth).astype(float)
                    base=correct('ADO')
                    gyro=correct('ADO_G')
                    d=gyro-base
                    out=t[KEY+['act']].copy()
                    out['seed']=seed
                    out['probe3']=base
                    out['probe6']=gyro
                    out['addG']=d
                    out['g_fix']=d>0
                    out['g_break']=d<0
                    for arm,pred in lg.items():
                        mat=pred[i]
                        gap=mat[:,label[second]]-mat[:,label[first]]
                        correct2=(np.where(truth,gap,-gap)>0).astype(float)
                        full=(mat.argmax(1)==yy).astype(float)
                        assert not (gap==0).any()
                        out[arm+'_ba']=correct2
                        out[arm+'_full']=full
                        out[arm+'_loss']=correct2-full
                    failed=1-out.P3_ba
                    out['on_right']=d*(1-failed)
                    out['on_wrong']=d*failed
                    out['fix_wrong']=(d>0)*failed
                    out['break_wrong']=(d<0)*failed
                    out['null_wrong']=d*failed.groupby([out.person,out.act]).transform('mean')
                    out['excess_wrong']=out.on_wrong-out.null_wrong
                    for base_arm in ['CE','LS10']:
                        err=1-out[base_arm+'_ba']
                        out[base_arm+'_on_wrong']=d*err
                        out[base_arm+'_excess_wrong']=d*(err-err.groupby([out.person,out.act]).transform('mean'))
                    for a,b in [('P6','P3'),('M6','M3'),('S6a','S3a')]:
                        for suffix in ['_ba','_full','_loss']:
                            out[a+'-'+b+suffix]=out[a+suffix]-out[b+suffix]
                        change=out[a+'-'+b+'_full']
                        out[a+'-'+b+'_gfix']=change*(d>0)
                        out[a+'-'+b+'_gbreak']=change*(d<0)
                        out[a+'-'+b+'_gflat']=change*(d==0)
                        out[a+'-'+b+'_gfix_excess']=(d>0)*(change-change.groupby([out.person,out.act]).transform('mean'))
                    parts.append(out)
    frames=pd.concat(parts,ignore_index=True)
    assert len(frames)==len(pr)*len(SEEDS)
    u=frames.groupby(KEY+['seed','act']).mean(numeric_only=True)
    assert (u.groupby(level=KEY).size()==4).all()
    s=u.groupby(level=KEY+['seed']).mean()*100
    p=s.groupby(level=KEY).mean()
    # Link checks against archived summary tables, not fitted models.
    reference=csv(z,'pairs_person.csv').set_index(KEY+['arm'])
    for a in ARMS:
        for key,field in [('ba','real_ba'),('full','real_full')]:
            np.testing.assert_allclose(p[a+'_'+key],reference.xs(a,level='arm')[field].reindex(p.index),atol=1e-5,rtol=0)
    np.testing.assert_allclose(p.addG,csv(z,'probe_person.csv').set_index(KEY).add_G.reindex(p.index),atol=1e-5,rtol=0)
    np.testing.assert_allclose(p.addG,p.on_right+p.on_wrong,atol=1e-7)
    for a in ['P6-P3','M6-M3','S6a-S3a']:
        np.testing.assert_allclose(p[a+'_full'],p[a+'_gfix']+p[a+'_gbreak']+p[a+'_gflat'],atol=1e-7)
    return p,s

def summarize(c,p):
    rng=np.random.default_rng(RSEED)
    records=[]
    def add(ds,pair,x,mu,sim):
        lo,hi=np.quantile(sim,[.025,.975],axis=0)
        for col,m,l,h in zip(x.columns,mu,lo,hi):
            records.append([ds,pair,col,len(x),m,l,h])
    sims=[]
    for ds,t in c.groupby(level=0):
        sim=t.values[rng.integers(0,len(t),(BOOT,len(t)))].mean(1)
        sims.append(sim)
        add(ds,'macro_F1',t,t.mean(),sim)
    add('main3','macro_F1',c,c.groupby(level=0).mean().mean(),np.mean(sims,axis=0))
    rng=np.random.default_rng(RSEED)
    for ds,t in p.groupby(level=0):
        n=len(t.index.get_level_values('person').unique())
        idx=rng.integers(0,n,(BOOT,n))
        for pair,x in t.groupby(level=1):
            x=x.sort_index()
            assert len(x)==n
            arr=x.values
            sim=np.vstack([arr[j].mean(1) for j in np.array_split(idx,20)])
            add(ds,pair,x,x.mean(),sim)
    # Exploratory same-person contrasts, not confirmatory.
    mot = p.xs('MOT',level=0)
    x = mot.xs('walk-up',level=0) - mot.xs('walk-down',level=0)
    idx = rng.integers(0,len(x),(BOOT,len(x)))
    sim = np.vstack([x.values[j].mean(1) for j in np.array_split(idx,20)])
    add('MOT','walk-up minus walk-down',x,x.mean(),sim)
    return pd.DataFrame(records,columns=['ds','pair','measure','n','mean','lo','hi'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive')
    parser.add_argument('--out',type=Path,default=Path('results'))
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(args.archive) as z:
        c=comparisons(z)
        p,s=joint(z)
    c.to_csv(args.out/'f1_by_person.csv')
    p.to_csv(args.out/'actions_by_person.csv')
    s.to_csv(args.out/'actions_by_seed_person.csv')
    summary=summarize(c,p)
    summary.to_csv(args.out/'summary.csv',index=False)
    print(summary[summary.measure.isin(['addG','P3_ba','on_right','on_wrong','null_wrong','excess_wrong','fix_wrong','break_wrong'])].pivot(index=['ds','pair'],columns='measure',values='mean').round(2).to_string())
