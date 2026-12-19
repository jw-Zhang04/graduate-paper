"""Re-read saved decisions for the two matched cohorts, no fitting or policy choice."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
P=ROOT/'mean_recovery'/'paired'

def data(ds):
    mobile=ds=='phone'
    if mobile:
        d=pd.read_csv(ROOT/'partial_choice_20261212/records.csv').query("part=='dev'")
    else:
        d=pd.read_csv(ROOT/'generalization_20261212/usc/files.csv').query("include==1 and part=='dev'")
    d=d.reset_index(drop=True)
    assert d.groupby(['person','class_id']).size().eq(3).all()
    assert d.groupby('person').fold.nunique().eq(1).all()
    people,ids=np.unique(d.person,return_inverse=True)
    assert (len(d),len(people))==((582,50) if mobile else (495,14))
    y=d.class_id.to_numpy()[:,None]
    k=d.class_id.nunique()
    seed=np.arange(101,141) if mobile else np.arange(7201,7231)
    w=np.ones((2001,len(people)))
    rng=np.random.default_rng(2718 if mobile else 14459)
    strata=d.groupby('person').fold.first().to_numpy() if mobile else np.zeros(len(people))
    for f in np.unique(strata):
        mask=strata==f
        n=mask.sum()
        w[1:,mask]=rng.multinomial(n,[1/n]*n,2000)
    groups,deltas={},{}
    for leaf in [1,5]:
        with np.load((P if leaf==5 else P.parent)/f'{ds}.npz') as z:
            np.testing.assert_array_equal(z['record'],d.record)
            np.testing.assert_array_equal(z['seeds'],seed)
            order=[list(z['methods']).index(m) for m in ['center','rms','direction']]
            pred=z['pred'][:,:,order,:,:2]
            mot=z['motion'][:,:,order]
        assert pred.shape==(2,len(seed),3,2,2,len(d),2)
        assert mot.shape==(2,len(seed),3,len(d),2)
        assert 0<=min(pred.min(),mot.min())<=max(pred.max(),mot.max())<k
        miss=mot[:,:,0]!=y
        recovered=mot[:,:,2]==y
        groups[leaf]=[miss&recovered,miss&~recovered]
        hit=pred==y
        deltas[leaf]=hit[:,:,:,1].astype(np.int8)-hit[:,:,:,0]
        # Independent macro-F1 computation directly over the pooled decisions.
        ref=levels.loc[ds,leaf]
        for j,m in enumerate(['center','rms','direction']):
            for v,view in enumerate(['natural','shift']):
                p=pred[:,:,j,:,v]
                total=0
                for c in range(k):
                    tp=((p==c)&(y==c)).sum((-1,-2))
                    total=total+200*tp/((p==c).sum((-1,-2))+2*(y==c).sum())/k
                np.testing.assert_allclose(total.mean((0,1)),ref.loc[(m,view),['other','own']].to_numpy(float),atol=1e-8,rtol=0)
    return d,ids,people,w,groups,deltas

def run(ds):
    d,ids,people,w,groups,deltas=data(ds)
    def summarize(arr):
        return np.bincount(ids,weights=arr.sum((0,1,3)),minlength=len(people))
    def contrast(g,f,m,v,apart=False):
        x=deltas[f][:,:,m,v]
        if apart:x=np.roll(x,x.shape[1]//2,axis=1)
        n,t=np.array([[summarize(mask),summarize(mask*x)] for mask in groups[g]]).transpose(1,2,0)
        assert (w@n>0).all()
        def diff(q):return q[:,0]-q[:,1]
        strat=100*diff((w@t)/(w@n))
        use=(n>0).all(axis=1)
        indiv=100*diff(t[use]/n[use])
        positive=(indiv>1e-10).sum()
        negative=(indiv< -1e-10).sum()
        values.append([ds,['natural','shift'][v],g,f,['center','rms','direction'][m],apart,
                       *n.sum(0),strat[0],*np.quantile(strat[1:],[.025,.975]),positive,len(indiv)-positive-negative,
                       negative,indiv.mean(),np.median(indiv)])
        if not apart and m==0 and v==1:
            counts=n[use].astype(int)
            for who,z,ab in zip(people[use],indiv,counts):cases.append([ds,who,g,f,z,*ab])
        return strat
    for v in [0,1]:
        view=['natural','shift'][v]
        a,b,c,e=[contrast(g,f,0,v) for g,f in [(1,1),(1,5),(5,1),(5,5)]]
        for leaf,z in [(1,a),(5,e)]:
            np.testing.assert_allclose(z[0],previous.loc[(ds+'_leaf'+str(leaf),'net_'+view),'estimate'],atol=1e-8)
        rms=contrast(5,5,1,v)
        direction=contrast(5,5,2,v)
        contrast(5,5,0,v,True)
        if v:
            group=((c-a)+(e-b))/2
            model=((b-a)+(e-c))/2
            np.testing.assert_allclose(model+group,e-a,atol=1e-9)
            terms=np.stack([e-a,group,model,e-rms,e-direction],axis=1)
            half=np.quantile(np.abs(terms[1:]-terms[0]).max(1),.95)
            for key,col in zip(['total_change','grouping','fusion','vs_RMS','vs_direction'],terms.T):
                tests.append([ds,key,col[0],*np.quantile(col[1:],[.025,.975]),col[0]-half,col[0]+half])
    for i,name in enumerate('AB'):
        p,q=groups[1][i],groups[5][i]
        overlap.append([ds,name,p.sum(),q.sum(),(p&q).sum(),(p|q).sum(),(p&q).sum()/(p|q).sum()])

if __name__=='__main__':
    levels=pd.read_csv(P/'levels.csv').set_index(['dataset','leaf','method','view']).sort_index()
    previous=pd.read_csv(P/'tests.csv').set_index(['group','contrast'])
    values,tests,cases,overlap=[],[],[],[]
    for ds in ['phone','usc']:run(ds)
    for name,rows,columns in [
        ('cross',values,'dataset view group_leaf fusion_leaf method shifted_seeds A B net_gap lo hi positive tie negative mean_person median_person'),
        ('tests',tests,'dataset term estimate lo hi joint_lo joint_hi'),
        ('cases',cases,'dataset person group_leaf fusion_leaf gap A_n B_n'),
        ('membership',overlap,'dataset group leaf1_n leaf5_n intersect union jaccard')]:
        d=pd.DataFrame(rows,columns=columns.split())
        d.to_csv(OUT/(name+'.csv'),index=False)
        if name=='tests':print(d.round(3).to_string(index=False))
        if name=='cases':
            ref=pd.read_csv(P/'by_person.csv').query("view=='shift'").set_index(['dataset','person','leaf','group']).sort_index()
            for row in d[d.group_leaf==d.fusion_leaf].itertuples():
                u=ref.loc[row.dataset,row.person,row.group_leaf]
                np.testing.assert_array_equal(u.n,[row.A_n,row.B_n])
                a,b=100*(u.gain-u.loss)/u.n
                np.testing.assert_allclose(a-b,row.gap,atol=1e-10)
            grid=d.pivot(index=['dataset','person'],columns=['group_leaf','fusion_leaf'],values='gap')
            grid.columns=['g%d_f%d'%pair for pair in grid.columns]
            grid.to_csv(OUT/'people.csv')
            for ds,block in grid.groupby(level=0):
                print(ds,pd.crosstab(np.sign(block.g1_f1).fillna('absent'),np.sign(block.g5_f5).fillna('absent')))
