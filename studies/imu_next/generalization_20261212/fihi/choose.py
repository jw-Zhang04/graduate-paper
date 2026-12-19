"""Decide on the inner subjects only. Then score nested choices on unseen people."""
from argparse import ArgumentParser
from choice_fit import F,pd,np,INNER,FINAL,CRITERIA,NAMES,K,threadpool_limits
from paired import counts,estimate,DRAWS
from models import scores


def read(d,part):
    with np.load(F/(part+'.npz')) as z:
        np.testing.assert_array_equal(z['record'],d.record)
        np.testing.assert_array_equal(z['fold'],d.person-1)
        np.testing.assert_array_equal(z['methods'],NAMES)
        if part=='inner':
            np.testing.assert_array_equal(z['criteria'],CRITERIA)
            np.testing.assert_array_equal(z['trial'],d.trial)
            np.testing.assert_array_equal(z['seeds'],INNER)
        else: np.testing.assert_array_equal(z['seeds'],FINAL)
        return z['pred']


def select(d,w):
    p=read(d,'inner')
    assert p.shape==(5,2,15,len(INNER),len(d),2)
    choices=np.full((len(w),5,15),-1,np.int8)
    info=[]
    actor=d.person.to_numpy()-1
    for f in range(15):
        keep=actor!=f
        seen=np.unique(actor[keep])
        assert f not in seen and len(seen)==14 and (p[:,:,f][:,:,:,~keep]==-1).all()
        w0=w[:,seen]
        assert w0.sum(1).min()>0
        for i,method in enumerate(CRITERIA):
            score=[]
            for values in p[i,:,f]:
                q=values[:,keep]
                assert q.min()>=0 and q.max()<K
                _,t,b=counts(d[keep],q,K)
                boot=[(w0@x.reshape(14,-1)).reshape(len(w),len(INNER),K) for x in [t,b]]
                s=estimate(*boot).mean(1)
                ref=scores(np.repeat(d.class_id.to_numpy()[keep],2),q.reshape(len(INNER),-1),K)
                np.testing.assert_allclose(s[0],ref.mean(0),atol=1e-10)
                score.append(s)
            delta=score[0][:,0]-score[1][:,0]
            chosen=(delta<0).astype(np.int8)
            choices[:,i,f]=chosen
            info.append([f+1,method,*score[0][0],*score[1][0],delta[0],NAMES[chosen[0]],
                         np.count_nonzero(chosen[1:]==0),np.count_nonzero(chosen[1:]==1)])
    assert (choices>=0).all()
    cols='outer criterion raw_f1 raw_acc center_f1 center_acc gap selected raw_draws center_draws'
    frame=pd.DataFrame(info,columns=cols.split())
    path=F/'choices.csv'
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path),frame,check_dtype=False,atol=1e-10,rtol=1e-10)
    else: frame.to_csv(path,index=False,float_format='%.14g')
    print(frame.groupby('criterion').gap.agg(['min','mean','max']).round(3).to_string())
    print(frame.groupby(['criterion','selected']).size().to_string())
    return choices


def evaluate(d,w,choices):
    p=read(d,'outer')
    assert p.shape==(2,len(FINAL),len(d),3) and p.min()>=0 and p.max()<K
    assert not set(INNER)&set(FINAL)
    parts=[counts(d,y,K)[1:] for y in p]
    truth=np.repeat(d.class_id.to_numpy(),3)
    labels=CRITERIA+NAMES
    result={}; scores_out=[];people=[];seed=[]
    actor=d.person.to_numpy()-1
    actions=np.concatenate([choices,np.zeros((len(w),1,15),int),np.ones((len(w),1,15),int)],axis=1)
    for i,name in enumerate(labels):
        decision=actions[:,i]
        per=[sum((w*(decision==m))@parts[m][field].reshape(15,-1) for m in range(2))
             .reshape(len(w),len(FINAL),K) for field in (0,1)]
        sim=estimate(*per).mean(1)
        actual=np.where(decision[0,actor][None,:,None]==0,p[0],p[1])
        raw=scores(truth,actual.reshape(len(FINAL),-1),K)
        np.testing.assert_allclose(sim[0],raw.mean(0),atol=1e-10)
        scores_out.append([name,15-int(decision[0].sum()),int(decision[0].sum()),*sim[0],*raw.std(0,ddof=1)])
        for j in range(15):
            take=actor==j
            s=scores(np.repeat(d.class_id.to_numpy()[take],3),actual[:,take].reshape(len(FINAL),-1),K)
            people.append([name,j+1,NAMES[decision[0,j]],*s.mean(0)])
        for j,s in enumerate(FINAL): seed.append([name,s,*raw[j]])
        result[name]=(sim,raw)
    rows=[]
    for left,right in [('A0','A299'),('B0','B299'),('D','A299'),('D','B0'),('raw','center')]:
        differences=[a-b for a,b in zip(result[left],result[right])]
        x,s=differences
        y=x[1:]
        lo,hi=np.quantile(y,[.025,.975],axis=0)
        for j,key in enumerate(['macro_f1','accuracy']):
            rows.append([left,right,key,x[0,j],lo[j],hi[j],sum(y[:,j]>1e-10),sum(abs(y[:,j])<=1e-10),
                         sum(y[:,j]<-1e-10),sum(s[:,j]>1e-10),sum(s[:,j]<-1e-10)])
    for name,data,cols in [
        ('scores',scores_out,'criterion raw_folds center_folds macro_f1 accuracy sd_f1 sd_acc'),
        ('people',people,'criterion person selected macro_f1 accuracy'),
        ('seeds',seed,'criterion seed macro_f1 accuracy'),
        ('effects',rows,'left right metric change lo hi positive_draws zero_draws negative_draws positive_seeds negative_seeds')]:
        df=pd.DataFrame(data,columns=cols.split())
        df.to_csv(F/('choice_'+name+'.csv'),index=False,float_format='%.10g')
        if name in ['scores','effects']: print(df.round(3).to_string(index=False))


def main(part):
    d=pd.read_csv(F/'records.csv')
    assert len(d)==600 and d.eligible.eq(1).all() and np.all(np.sort(d.person.unique())==np.arange(1,16))
    rng=np.random.default_rng(14460)
    w=np.vstack([np.ones(15),rng.multinomial(15,np.ones(15)/15,DRAWS)])
    picked=select(d,w)
    if part=='score': evaluate(d,w,picked)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('task',choices=['select','score'])
    with threadpool_limits(1): main(parser.parse_args().task)
