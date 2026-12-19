"""Score known-recording audio pairings. The earlier coverage study is paused."""
from argparse import ArgumentParser
import sys
from allocation import F,np,pd,K,POLICIES,SEEDS,METHODS
from sklearn.metrics import f1_score
sys.path.insert(0,str(F.parent))
from paired import DRAWS,counts,estimate,threadpool_limits

METRICS=('macro_f1','accuracy')
CHECK=np.arange(9701,9731)


def audit(d):
    with np.load(F/'assignment.npz') as z:
        np.testing.assert_array_equal(z['record'],d.record)
        np.testing.assert_array_equal(z['policies'],POLICIES)
        np.testing.assert_array_equal(z['seeds'],SEEDS)
        plan,perm=z['rows'],z['shuffled']
    assert plan.shape==(15,3,28,120) and perm.shape==(15,28,120)
    assert plan.min()>=0 and plan.max()<len(d)
    rows=[]
    for f,draws in enumerate(plan):
        actor=d.person.to_numpy()[draws]
        y=d.class_id.to_numpy()[draws]
        trial=d.trial.to_numpy()[draws]
        assert not (actor==f+1).any()
        assert np.all(y==np.repeat(np.arange(K),6))
        assert np.all(trial==np.tile([1,1,1,2,2,2],K))
        block=np.sort(draws.reshape(3,14,240),axis=-1)
        assert np.all(np.diff(block,axis=2)>0) and np.all(block==block[0])
        assert (np.sort(actor[0]*10+trial[0],axis=1)==np.sort(actor[1]*10+trial[1],axis=1)).all()
        n_ids,n=np.unique(actor[0,::2],return_counts=True)
        assert len(n_ids)==14 and (n==6*20).all()
        for i,policy in enumerate(POLICIES):
            for j,seed in enumerate(SEEDS):
                a=actor[i,j]
                users,amount=np.unique(a,return_counts=True)
                pair,density=np.unique(a*K+y[i,j],return_counts=True)
                if i<2:
                    assert len(users)==6 and (amount==20).all()
                    assert (np.unique(a*10+trial[i,j],return_counts=True)[1]==10).all()
                    assert len(pair)==[60,120][i] and (density==[2,1][i]).all()
                if i==1:
                    np.testing.assert_array_equal(np.sort(a*K+perm[f,j]),pair)
                rows.append([f+1,j//2,seed,policy,len(users),len(pair),3*len(a),
                             3*amount.min(),3*amount.max(),len(pair)/K])
    cols='omitted rotation seed policy actors combinations windows min_per_actor max_per_actor actors_per_class'
    pd.DataFrame(rows,columns=cols.split()).to_csv(F/'budgets.csv',index=False)


def stats(d,p,weights,blocks):
    truth=np.repeat(d.class_id.to_numpy(),p.shape[-1])
    pred=p.reshape(len(p),-1)
    _,tp,den=counts(d,p,K)
    t,b=tp.sum(0),den.sum(0)
    seed=estimate(t,b)
    per_person=estimate(tp,den)[:,:,1].mean(axis=1)
    by_class=(200*t/np.maximum(1,b)).mean(axis=0)
    verify=100*np.array([f1_score(truth,row,labels=np.arange(K),average=None,zero_division=0)
                         for row in pred])
    np.testing.assert_allclose(seed[:,0],verify.mean(1),atol=1e-10)
    np.testing.assert_allclose(seed[:,1],(pred==truth).mean(1)*100,atol=1e-10)
    np.testing.assert_allclose(by_class,verify.mean(0),atol=1e-10)
    ts,ds=[(weights@v.reshape(len(v),-1)).reshape(DRAWS,len(p),K) for v in (tp,den)]
    sim=(estimate(ts,ds)*blocks[:,:,None]).sum(axis=1)
    return seed,sim,per_person,by_class


def score(tag,d,methods,labels,pairs,primary,metrics,rotations,rng):
    w=rng.multinomial(15,np.ones(15)/15,DRAWS)
    if rotations:
        block=np.repeat(rng.multinomial(14,np.ones(14)/14,DRAWS)/28,2,axis=1)
    else: block=np.ones((DRAWS,len(labels)))/len(labels)
    vals={}
    scores=[];people=[];classes=[];seeds=[]
    for name,p in methods.items():
        assert p.shape[0]==len(labels) and p.shape[1]==len(d)
        vals[name]=stats(d,p,w,block)
        per_seed,_,per_person,per_class=vals[name]
        scores.append([name,len(d),p.shape[-1],len(labels),*per_seed.mean(0),*per_seed.std(0,ddof=1)])
        for person,acc in enumerate(per_person,1): people.append([name,person,acc])
        for c,f1 in enumerate(per_class): classes.append([name,c,f1])
        for s,point in zip(labels,per_seed): seeds.append([name,s,*point])
    contrasts={}
    for name,terms in pairs.items():
        contrasts[name]=[sum(mult*vals[key][j] for key,mult in terms.items()) for j in range(4)]
    errors=np.stack([contrasts[key][1]-contrasts[key][0].mean(0) for key in primary],axis=1)
    margin=np.quantile(np.abs(errors[:,:,:metrics]).max(axis=(1,2)),.95)
    results=[]
    for name,(v,sim,individual,cls) in contrasts.items():
        effect=v.mean(0)
        lo,hi=np.quantile(sim,[.025,.975],axis=0)
        for j,key in enumerate(METRICS):
            q=margin if name in primary and j<metrics else np.nan
            strata=cls if j==0 else individual
            r=v.reshape(14,2,2).mean(1)[:,j] if rotations else np.array([])
            results.append([name,key,effect[j],lo[j],hi[j],effect[j]-q,effect[j]+q,
                            (v[:,j]>1e-10).sum(),(v[:,j]<-1e-10).sum(),len(r),
                            (r>1e-10).sum(),(r<-1e-10).sum(),len(strata),
                            (strata>1e-10).sum(),(strata<-1e-10).sum(),strata.min(),strata.max()])
    fields=('contrast metric change lo hi simultaneous_lo simultaneous_hi positive_seeds negative_seeds '
            'rotations positive_rotations negative_rotations groups positive_groups negative_groups min_group max_group')
    for suffix,data,cols in [
        ('scores',scores,'method records positions seeds macro_f1 accuracy sd_f1 sd_accuracy'),
        ('seeds',seeds,'method seed macro_f1 accuracy'),('people',people,'method person accuracy'),
        ('classes',classes,'method class_id macro_component_f1'),('effects',results,fields)]:
        df=pd.DataFrame(data,columns=cols.split())
        df.to_csv(F/(tag+'_'+suffix+'.csv'),index=False,float_format='%.10g')
        if suffix in ('scores','effects'): print(df.iloc[:,:9].round(3).to_string(index=False))


def coverage(d):
    audit(d)
    with np.load(F/'predictions.npz') as z:
        for key,x in [('seeds',SEEDS),('record',d.record),('methods',METHODS),('person',d.person)]:
            np.testing.assert_array_equal(z[key],x)
        pred=z['pred']
    assert pred.shape==(6,28,len(d),3) and pred.min()>=0 and pred.max()<K
    pairs={'coverage':{'broad':1,'concentrated':-1},'random':{'broad':1,'random':-1},
           'imu_coverage':{'imu_broad':1,'imu_concentrated':-1},'signal':{'broad':1,'permuted':-1}}
    score('held',d,dict(zip(METHODS,pred)),SEEDS,pairs,['coverage','random'],2,True,np.random.default_rng(14458))


def main(include_coverage=False):
    d=pd.read_csv(F/'records.csv')
    assert d.eligible.eq(1).all() and len(d)==600 and d.person.nunique()==15
    assert not d.duplicated(['person','class_id','trial']).any()
    assert (d.groupby('person').size()==40).all()
    if include_coverage: coverage(d)
    with np.load(F/'movement.npz') as z:
        for key,x in [('seeds',CHECK),('record',d.record),('trial',d.trial),('roles',['AA','BB','BA']),
                      ('representations',['raw','center']),('positions',['original','moved'])]:
            np.testing.assert_array_equal(z[key],x)
        donor=d.set_index('record').loc[z['donor']]
        for key in ('person','class_id'): np.testing.assert_array_equal(donor[key],d[key])
        np.testing.assert_array_equal(donor.trial,3-d.trial)
        p,train=z['pred'],z['training']
    assert p.shape==(3,2,2,30,len(d),2) and p.min()>=0 and p.max()<K
    methods={};pairs={}
    for m,rep in enumerate(['raw','center']):
        methods['train_'+rep]=train[m,...,None]
        for a,role in enumerate(['AA','BB','BA']):
            for idx,pos in enumerate(['0','299']):
                methods[role+'_'+pos+'_'+rep]=p[a,m,idx]
    for role in ['AA','BB','BA']:
        for pos in ['0','299']:
            key=role+'_'+pos
            pairs[key]={key+'_raw':1,key+'_center':-1}
        pairs[role+'_move']={k:-v for k,v in pairs[role+'_0'].items()} | pairs[role+'_299']
    for label,role in [('net','AA'),('fixed_B','BA')]:
        pairs[label]=pairs[role+'_move'] | {k:-v for k,v in pairs['BB_move'].items()}
    score('move',d,methods,CHECK,pairs,['AA_move','net','fixed_B'],1,False,np.random.default_rng(14459))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--include-coverage',action='store_true')
    with threadpool_limits(1): main(parser.parse_args().include_coverage)
