"""Descriptive cross-source summary. Use each original split once, pair both teachers within source."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent/'results'
ROOT = OUT.parents[1]
M = ROOT/'mechanism_20261222'
IX = ['h','person','seed']
MATCH = ['MOT','WISDM','HARBox']
TOL = 1e-9


def sources():
    groups={}
    for panel,fs in [('tree',{'KU':'results/KU','MOT':'results/MOT','WISDM':'results/WISDM'}),
                     ('deep',{'MOT':'motion_teacher/results/MOT','WISDM':'results/deep'})]:
        for ds,subdir in fs.items():
            d=pd.read_csv(M/subdir/'scores.csv.gz')
            groups[panel,ds]=d.groupby(IX+['branch']).F1.mean().unstack()
    d=pd.read_csv(ROOT/'independent_20261222/results/scores.csv').query("step==600 and pool=='test'")
    groups['tree','AICOS']=d.pivot(index=IX,columns='arm',values='F1').rename(columns={'PG':'P'})
    new=pd.read_csv(OUT/'scores.csv.gz').query("split=='test' and step==600")
    f=new.pivot(index=IX,columns='arm',values='F1')
    for p in ('deep','tree'):
        x=f[[p+'E50',p+'P50',p+'V']].copy()
        x.columns=['E','P','V']
        rivals=f[[p+'R'+str(i) for i in range(23)]]
        assert rivals.notna().all().all()
        x['R']=rivals.mean(1)
        groups[p,'HARBox']=x
    for ds in MATCH:
        a,b=groups['deep',ds],groups['tree',ds]
        pd.testing.assert_index_equal(a.index,b.index)
        groups['deep-tree',ds]=a[['E','P','V','R']]-b[['E','P','V','R']]
    return groups


def main():
    data=sources()
    rng=np.random.default_rng(20261222)
    def wt(n):
        return rng.multinomial(n,np.ones(n)/n,size=25000)/n
    wt(6)  # Match the original four-source draws in review_cae01d3/check.py.
    sizes={'KU':18,'MOT':24,'WISDM':48,'AICOS':22,'HARBox':92}
    draws={ds:(wt(n),wt(6)) for ds,n in sizes.items()}
    records=[]
    for left,right in [('E','P'),('V','R'),('R','P'),('E','V')]:
        for p in ('tree','deep','deep-tree'):
            available=[ds for ds in sizes if (p,ds) in data and left in data[p,ds] and right in data[p,ds]]
            parts={}
            for ds in available:
                table=data[p,ds]
                delta=(table[left]-table[right]).unstack('seed')
                assert delta.shape==(sizes[ds],6) and np.isfinite(delta.to_numpy()).all()
                people,seeds=draws[ds]
                boot=((people @ delta.values)*seeds).sum(1)
                parts[ds]=(delta.mean(1).values,boot)
            def record(scope,names):
                avg,boot=zip(*(parts[ds] for ds in names))
                values=np.concatenate(avg)
                lo,hi=np.quantile(np.mean(boot,0),[.025,.975])
                records.append(dict(panel=p,pair=left+'-'+right,scope=scope,sources=' '.join(names),
                    n=len(values),down=sum(values < -TOL),up=sum(values > TOL),
                    mean=np.mean([v.mean() for v in avg]),lo=lo,hi=hi,person_mean=values.mean()))
            for ds in available:
                record(ds,[ds])
            if p=='tree':
                record('before',[ds for ds in available if ds!='HARBox'])
                record('all',available)
            record('matched',MATCH)
    results=pd.DataFrame(records).set_index(['panel','pair','scope'])
    prior=pd.read_csv(ROOT/'review_cae01d3/results/paired.csv').set_index(['pair','group'])
    for pair in ('E-P','V-R','R-P','E-V'):
        fields=['mean','lo','hi','n','down']
        ref=prior.loc[(pair,'four' if pair=='E-P' else 'original'),fields]
        np.testing.assert_allclose(results.loc[('tree',pair,'before'),fields].astype(float),ref,atol=1e-9,rtol=0)
        get=lambda p:results.loc[(p,pair,'matched'),'mean']
        np.testing.assert_allclose(get('deep-tree'),get('deep')-get('tree'),atol=1e-10,rtol=0)
    fresh=pd.read_csv(OUT/'effects.csv').query("question=='mechanism' and metric=='F1'").set_index(['panel','pair'])
    for key,row in results.xs('HARBox',level='scope').drop(index='deep-tree',level='panel').iterrows():
        np.testing.assert_allclose(row['mean'],fresh.loc[key,'mean'],rtol=0,atol=1e-10)
    results.to_csv(OUT/'combined.csv')
    print('matched teacher contrasts and previous study values verified')


if __name__=='__main__':
    main()
