"""Block-disjoint scoring for USC-HAD controlled checks. The same shuffle is used to fit and score."""
from prepare_usc import U,K,tables,np,pd
from models import FINAL,threadpool_limits
from paired import estimate,draw_weights,draws


def summary(d,p,y,w):
    # p shape (seeds, trials, slots). Labels can change with the seed.
    nseed,n,slots=p.shape
    labels=np.broadcast_to(y,(nseed,n))
    y=np.repeat(labels,slots,axis=1).astype(np.int32)
    pred=p.reshape(nseed,-1).astype(np.int32)
    users,idx=np.unique(d.person,return_inverse=True)
    rank=(np.repeat(idx,slots)*nseed+np.arange(nseed)[:,None])*K
    size=len(users)*nseed*K
    total=np.bincount((rank+y).ravel(),minlength=size)+np.bincount((rank+pred).ravel(),minlength=size)
    tp=np.bincount((rank+y)[pred==y],minlength=size)
    denom=total.reshape(len(users),nseed,K)
    matched=tp.reshape(len(users),nseed,K)
    return estimate(matched.sum(0),denom.sum(0)),draws(matched,denom,w)


def run():
    d=tables()[0]
    w=draw_weights(d,False)
    y=d.class_id.to_numpy()
    results={}
    audit=[]
    with np.load(U/'splits.npz') as z:
        np.testing.assert_array_equal(z['record'],d.record)
        np.testing.assert_array_equal(z['seeds'],FINAL)
        views=z['views'].tolist()
        names=z['columns'].tolist()
        for i,(p,f) in enumerate(zip(z['pred'],z['folds'])):
            conflict=np.ptp(f.reshape(len(FINAL),-1,3),axis=2)>0
            assert (i==0) or conflict.sum()==0
            for j,r in enumerate(f):
                for fold in np.unique(r):
                    tr=np.flatnonzero(r!=fold)
                    te=np.flatnonzero(r==fold)
                    seen=np.isin(te//3,tr//3)
                    sameperson=np.isin(d.person.to_numpy()[te//3],d.person.to_numpy()[tr//3])
                    audit.append([views[i],FINAL[j],fold,len(tr),len(te),seen.sum(),sameperson.sum()])
            for c,name in enumerate(names):
                results[views[i]+'_'+name]=summary(d,p[:,c],z['shuffle'] if name.startswith('perm') else y,w)
        print('changed labels',np.mean(z['shuffle']!=y),'mean trials crossing row split',conflict.shape[1],
              (np.ptp(z['folds'][0].reshape(len(FINAL),-1,3),axis=2)>0).sum(1).mean())
    pd.DataFrame(audit,columns='view seed fold train_windows valid_windows same_trial same_person'.split()).to_csv(
        U/'audit_split.csv',index=False)
    with np.load(U/'move.npz') as z:
        np.testing.assert_array_equal(z['record'],d.record)
        np.testing.assert_array_equal(z['seeds'],FINAL)
        p=z['pred']
        for c,label in enumerate(['raw','center']):
            for s,source in enumerate(['same','other']):
                for j,t in enumerate([0,199]):
                    blocks=[summary(d,p[:,c,dir,s,j],y,w) for dir in (0,1)]
                    results[f'{source}_{label}{t}']=tuple(np.mean(v,0) for v in zip(*blocks))
    scores=[]; seeds=[]; effects=[]
    for nm,(pt,dist) in results.items():
        scores.append([nm,*pt.mean(0),*pt.std(axis=0,ddof=1)])
        for j,sd in enumerate(FINAL): seeds.append([nm,sd,*pt[j]])
    def delta(name,terms):
        pt=sum(weight*results[key][0] for key,weight in terms.items())
        distr=sum(weight*results[key][1] for key,weight in terms.items())
        lo,hi=np.quantile(distr,[.025,.975],axis=0)
        for i,metric in enumerate(['macro_f1','accuracy']):
            effects.append([name,metric,pt[:,i].mean(),lo[i],hi[i],(pt[:,i]>1e-10).sum(),(pt[:,i]<-1e-10).sum()])
        return terms
    def diff(a,b):
        return {key:a.get(key,0)-b.get(key,0) for key in a.keys()|b.keys()}
    moves={}
    for width in (200,400):
        for signal in ['raw','center','perm']:
            delta('row_minus_trial_'+signal+str(width),
                  {f'row_{signal}{width}':1,f'trial_{signal}{width}':-1})
        moves[width]=delta(f'gap_change_{width}',{f'row_raw{width}':1,f'row_center{width}':-1,
                                                  f'trial_raw{width}':-1,f'trial_center{width}':1})
    delta('gap_change_400_minus_200',diff(moves[400],moves[200]))
    gaps={}
    for side in ['same','other']:
        gaps[side]=delta(f'move_{side}',{f'{side}_raw199':1,f'{side}_center199':-1,
                                         f'{side}_raw0':-1,f'{side}_center0':1})
    delta('move_same_minus_other',diff(gaps['same'],gaps['other']))
    for name,rows,cols in [('split_scores',scores,'view macro_f1 accuracy sd_f1 sd_acc'),
                            ('split_seeds',seeds,'view seed macro_f1 accuracy'),
                            ('split_effects',effects,'comparison metric change lo hi positive negative')]:
        a=pd.DataFrame(rows,columns=cols.split())
        a.to_csv(U/(name+'.csv'),index=False,float_format='%.10g')
        if name=='split_scores': print(a.round(3).to_string(index=False))
        if name=='split_effects': print(a[a.metric=='macro_f1'].round(3).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1): run()
