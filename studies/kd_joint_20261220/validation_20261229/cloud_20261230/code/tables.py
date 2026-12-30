"""Summarize paired training runs. Only reads CSV tables; independent of torch and the source data."""
import numpy as np,pandas as pd
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results'
def gather(tag):
    return pd.concat([pd.read_csv(p) for p in sorted((OUT/tag).glob('*.csv'))],ignore_index=True)
def mids(x):return x.groupby(['arch','loss','ds']).mean(numeric_only=True)
def coeffs():
    c={}
    def pair(a,b):c[a+'-'+b]={a:1,b:-1}
    for a,b in [('R66','LS10'),('R66','CE'),('R60','LS10'),('R60','R66'),('R06','LS10'),('R66','R06'),('R66','R33'),('R63','R33'),('R63','R66'),('R36','R33'),('R66','R36'),('R36','R66'),('R30','R33'),('R03','LS10'),('R30','LS10'),('R66','T6D'),('R33','T3D')]:pair(a,b)
    for name,s,t,u,v in [('0to6','LS10','R60','R06','R66'),('3to6','R33','R63','R36','R66'),('0to3','LS10','R30','R03','R33')]:
        c['association_'+name]={t:.5,s:-.5,v:.5,u:-.5}
        c['margin_'+name]={u:.5,s:-.5,v:.5,t:-.5}
        c['interaction_'+name]={v:1,s:1,t:-1,u:-1}
    for a in ['Sync','Shift','Other','Acc','Tail','EndBN','SF','TreeVar','TreeUniform','Uniform','PersonRep']:
        pair(a,'R66')
    for a,b in [('Sync','Shift'),('Sync','Other'),('Sync','Acc'),('Tail','EndBN'),('PersonRep','Uniform'),('PersonRep','SF'),('PersonRep','TreeVar'),('TreeVar','TreeUniform'),('TreeVar','SF'),('Uniform','SF'),('TreeUniform','SF')]:pair(a,b)
    for a in ['Sync','Shift','Other','Acc','R66','R33','CE','LS10']:
        pair('Body'+a,a)
        if a!='R66':pair('Body'+a,'BodyR66')
    for a,b in [('Sync','Shift'),('Sync','Other'),('Sync','Acc'),('R66','R33'),('R66','LS10'),('R66','CE'),('Sync','R66')]:
        pair('Body'+a,'Body'+b)
        c['input_x_'+a+'-'+b]={'Body'+a:1,'Body'+b:-1,a:-1,b:1}
    for a,b in [('Sync','Phase'),('Phase','Shift'),('Phase','R66'),('R63','E33'),('R66','E36'),('E33','R33'),('E36','R36')]:pair(a,b)
    c['shape_3to6']={'R63':.5,'R66':.5,'E33':-.5,'E36':-.5}
    c['entropy_3to6']={'E33':.5,'E36':.5,'R33':-.5,'R36':-.5}
    for z in ('R33','R66'):
        pair('BodyGlobal'+z,'Body'+z)
        pair('Global'+z,z)
        pair('BodyGlobal'+z,'Global'+z)
        c['input_x_rms_'+z]={'BodyGlobal'+z:1,'Global'+z:-1,'Body'+z:-1,z:1}
    for pre in ('Global','BodyGlobal'):
        pair(pre+'R66',pre+'R33')
    c['global_input_x_R66-R33']={'BodyGlobalR66':1,'BodyGlobalR33':-1,'GlobalR66':-1,'GlobalR33':1}
    for a,b in [('TreeCenter','TreeUniform'),('TreeVar','UniformShift'),('UniformShift','TreeUniform'),('TreeVar','TreeCenter'),('TreeCenter','R66'),('UniformShift','R66')]:pair(a,b)
    c['swap_center']={'TreeVar':.5,'TreeCenter':-.5,'UniformShift':.5,'TreeUniform':-.5}
    c['swap_window']={'TreeVar':.5,'UniformShift':-.5,'TreeCenter':.5,'TreeUniform':-.5}
    return c
M=['F1','NLL','top2','acc','dynamic','static']
def run(strict):
    x=gather('by_run')
    old=pd.read_csv(ROOT/'ref/anchors.csv')
    x=pd.concat([x,old],ignore_index=True)
    keys=['arch','ds','h','subject','seed','loss']
    assert not x.duplicated(keys).any()
    for ds,cut in [('MOT',4),('UCI',3)]:
        idx=x.ds==ds
        x.loc[idx,'dynamic']=x.loc[idx,['F1_'+str(k) for k in range(cut)]].mean(1)
        x.loc[idx,'static']=x.loc[idx,['F1_'+str(k) for k in range(cut,6)]].mean(1)
    if strict:
        assert len(x.groupby(keys))==len(x)
        assert (x.groupby(['arch','ds','loss','seed']).subject.nunique()==x.groupby(['arch','ds','loss','seed']).subject.size()).all()
        assert len(x)==(4*2+8*2+6*2+8+5+2*2+2+4+2)*82,len(x)
    x.sort_values(keys).to_csv(OUT/'subjects.csv',index=False)
    metrics=M+['F1_'+str(j) for j in range(6)]+[k for k in ['gyro_cos','gyro_q2'] if k in x]
    levels=x.groupby(['arch','loss','ds'])[metrics].mean().reset_index()
    pooled=levels.groupby(['arch','loss'])[metrics].mean().reset_index().assign(ds='equal')
    pd.concat([levels,pooled]).to_csv(OUT/'levels.csv',index=False)
    x.groupby(['arch','loss','ds','seed'])[metrics].mean().reset_index().to_csv(OUT/'by_seed.csv',index=False)
    x.groupby(['arch','loss','ds','h'])[metrics].mean().reset_index().to_csv(OUT/'by_fold.csv',index=False)
    slopes=coeffs()
    rows=[];by_person=[];by_seed=[];by_fold=[]
    rng=np.random.default_rng(8718)
    boots={d:rng.multinomial(n,[1/n]*n,size=10000)/n for d,n in [('MOT',24),('UCI',17)]}
    for arch,s in x.groupby('arch'):
        p=s.set_index(['ds','h','subject','seed','loss'])[M].unstack('loss')
        for name,weights in slopes.items():
            if not all(k in s.loss.unique() for k in weights):continue
            diff=sum(v*p.xs(k,axis=1,level=1) for k,v in weights.items())
            if diff.isna().any().any():continue
            assert len(diff)==82
            a=diff.groupby(['ds','h','subject']).mean()
            b=diff.groupby(['ds','h']).mean()
            d=diff.groupby(['ds','seed']).mean()
            by_person.append(a.reset_index().assign(arch=arch,contrast=name))
            by_seed.append(d.reset_index().assign(arch=arch,contrast=name))
            by_fold.append(b.reset_index().assign(arch=arch,contrast=name))
            sample={}
            for g in ['MOT','UCI','equal']:
                if g!='equal':
                    t=a.loc[g];mu=t.mean();sds=d.loc[g];folds=b.loc[g]
                    sample[g]=boots[g]@t.to_numpy()
                    draws=sample[g]
                else:
                    t=a;mu=a.groupby('ds').mean().mean()
                    draws=(sample['MOT']+sample['UCI'])/2
                    sds=d.groupby('seed').mean()
                    folds=b
                lo,hi=np.quantile(draws,[.025,.975],axis=0)
                row=dict(arch=arch,contrast=name,ds=g,people=len(t),**mu.to_dict())
                for j,col in enumerate(M):
                    sign=-1 if col=='NLL' else 1
                    row.update({col+'_lo':lo[j],col+'_hi':hi[j],col+'_positive':int((t[col]*sign>1e-10).sum()),col+'_seeds':int((sds[col]*sign>1e-10).sum()),col+'_folds':int((folds[col]*sign>1e-10).sum())})
                rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'contrasts.csv',index=False)
    for b,k in [(by_person,'subject'),(by_seed,'seed'),(by_fold,'fold')]:
        pd.concat(b).to_csv(OUT/f'contrast_{k}.csv',index=False)
    for fname in ('design','replicas','trace','entropy'):
        if any((OUT/fname).glob('*.csv')):
            v=gather(fname)
            v.to_csv(OUT/(fname+'_all.csv'),index=False)
            v.groupby(['ds',{'design':'loss','replicas':'method','trace':'arm','entropy':'loss'}[fname]]).mean(numeric_only=True).reset_index().to_csv(OUT/(fname+'_means.csv'),index=False)
    print(len(x), x.groupby(['arch','loss']).size().value_counts().to_dict())
if __name__=='__main__':run('--partial' not in sys.argv)

