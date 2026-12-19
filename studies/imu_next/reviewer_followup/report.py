"""Recombine held predictions and development contrasts. All scores in points."""
import sys
from pathlib import Path
from scipy.stats import rankdata

P=Path(__file__).resolve().parent
R=P.parent/'stat_review'
sys.path.insert(0,str(R))
from mathcheck import np,pd,dev,test,M,G,score,weights,interval
from train import ALG,U
from models import scores

cells=[]
summary=[]
perseed=[]
held=[]
valid=[]
diagnosis=[]
def compare(block,contrasts):
    a=np.stack(list(contrasts.values()),axis=1)
    q=np.quantile(np.max(abs(a[1:]-a[0]),axis=1),.95)
    for name,y in contrasts.items():
        summary.append([block,name,y[0],*interval(y),y[0]-q,y[0]+q])
    print(block,dict(zip(contrasts,a[0].round(3))),round(q,3),flush=True)

def group(label,d,w,k,p,names,seed,contrasts):
    # Score each direction and seed separately, then average. No pooling across fitted seeds.
    values={}
    raw={}
    for j,name in enumerate(names):
        f=score(d,p[:,:,j],w,k)
        values[name]=f.mean((1,2))
        raw[name]=np.diff(f[0].mean(0),axis=1)[:,0]
    result={}
    for a,b in contrasts:
        v=values[a]-values[b]
        h=v[:,1]-v[:,0]
        per=raw[a]-raw[b]
        np.testing.assert_allclose(per.mean(0),h[0],atol=1e-8)
        for i,view in enumerate(['natural','shift','wide']):
            key=a+'-'+b+'_'+view
            cells.append([label,key,*values[a][0,:,i],*values[b][0,:,i],*v[0,:,i],h[0,i],
                          *interval(h[:,i]),len(seed),(per[:,i]>1e-10).sum()])
            perseed.extend([[label,key,s,x] for s,x in zip(seed,per[:,i])])
            result[key]=h[:,i]
    if label in ('phone','usc'):
        first='g' if label=='phone' else 'raw'
        extra={}
        for i,suffix in enumerate(['natural','shift','wide']):
            v=values[first][:,:,i]-values['center'][:,:,i]
            rms=values['rms'][:,:,i]-values['center'][:,:,i]
            extra['rms-center_'+suffix]=rms[:,1]-rms[:,0]
            extra['gap_other_'+suffix]=v[:,0]
            extra['gap_own_'+suffix]=v[:,1]
            f=np.stack([values[j][:,:,i] for j in (first,'center')],axis=1)
            q=100-f[:,:,0]
            assert q.min()>0
            r=(f[:,:,1]-f[:,:,0])/q
            init=-v[:,0]*r.mean(1)
            diff=(r[:,0]-r[:,1])*q.mean(1)
            np.testing.assert_allclose(init+diff,v[:,1]-v[:,0],atol=1e-9)
            diagnosis.append([label,suffix,init[0],diff[0],*interval(diff),*(100*r[0])])
        compare('posthoc_'+label,extra)
    return result

def read(file,d):
    z=np.load(file)
    np.testing.assert_array_equal(z['record'],d.record)
    return z['pred'],z['methods'].tolist(),z['seeds']

def main():
    w=weights(dev,2718)
    base=np.load(R/'reverse.npz')
    np.testing.assert_array_equal(base['record'],dev.record)
    p,names,seed=read(P/'phone_leaf1.npz',dev)
    np.testing.assert_array_equal(seed,base['seeds'])
    x=np.concatenate([base['pred'],p],axis=2)
    names=['native','g']+names
    h=group('phone',dev,w,15,x,names,seed,[('native','g'),('rms','g'),('g','center'),('native','rms')])
    for suffix in ['natural','shift','wide']:
        np.testing.assert_allclose(h['native-rms_'+suffix]+h['rms-g_'+suffix],h['native-g_'+suffix],atol=1e-8)
    np.testing.assert_allclose([h['native-g_'+j][0] for j in ['natural','shift','wide']],pd.read_csv(R/'reverse_cells.csv').H)
    compare('processing',{k:v for k,v in h.items() if not k.startswith('native')})
    sel=dev.platform.eq('iphone').to_numpy()
    ios=dev[sel]
    hh=group('iPhone',ios,weights(ios,2718),15,x[...,sel,:],names,seed,[(m,'g') for m in ['x2','x4','x8','native']])
    compare('scale',{k:v for k,v in hh.items() if not k.startswith('native') and not k.endswith('wide')})
    u=pd.read_csv(U/'files.csv').query("part=='dev' and include==1").reset_index(drop=True)
    p,n,s=read(P/'usc_leaf1.npz',u)
    compare('usc',group('usc',u,weights(u.drop(columns='fold'),14459),12,p,n,s,[('raw','center'),('raw','rms')]))
    change={}
    for model in ALG[1:]:
        file=P/f'phone_{model}.npz'
        if not file.exists():return
        p,n,s=read(file,dev)
        res=group(model,dev,w,15,p,n,s,[('native','g')])
        for j in ['natural','shift']:
            change[model+'_'+j]=res['native-g_'+j]-h['native-g_'+j]
    compare('capacity',change)
    if not (P/'held.npz').exists():return
    z=np.load(P/'held.npz')
    np.testing.assert_array_equal(z['record'],test.record)
    np.testing.assert_array_equal(dev.groupby('person').fold.first(),test.groupby('person').fold.first())
    cap=np.load(G/'capacity/predictions.npz')
    orig=cap['pred']
    assert cap['models'].tolist()==list(ALG[:4])
    out={}
    for j,model in enumerate(ALG):
        f=score(test,z[model],w).mean(1)
        out[model]=f
        pseudo=z['pseudo'] if model=='svc' else orig[:,:,0,1,j]
        a=np.stack([scores(tag.repeat(3),p,15)[:,0] for tag,p in zip(cap['tags'][:,1],pseudo)])
        m=a[:,0]-a[:,1]
        train=z[model+'_train'].mean()
        held.append([model,*a.mean(0),m.mean(),m.std(ddof=1),train,f[0],*interval(f),len(z[model])])
        if j==0:np.testing.assert_allclose(f[0],18.26612566)
        if j<4:
            ref=pd.read_csv(G/'capacity/scores.csv').query("frames==84 and labels=='permuted' and method==@model")
            np.testing.assert_allclose(a.mean(0),ref.macro_f1,atol=1e-6)
    compare('held',{k:v-out['leaf1'] for k,v in out.items() if k!='leaf1'})

def link():
    a=pd.read_csv(M/'width/people.csv').query("width==168").set_index('person').excess
    b=pd.read_csv(M/'accuracy_changes.csv').query("group=='person' and mode=='trees128'")
    b.index=b.value.astype(int)
    ids=dev.groupby('person').size().index
    z=np.load(R/'reverse.npz')['pred']
    hit=(z==dev.class_id.to_numpy()[:,None]).mean((0,1,-1))*100
    h=(hit[0,1]-hit[0,0])-(hit[1,1]-hit[1,0])
    change=pd.Series(h[2]-h[0]).groupby(dev.person).mean()
    for name,other in [('shift_E',b.excess),('posthoc_width_H',change)]:
        agreement(name,np.stack([a.loc[ids],other.loc[ids]]).round(8))

def agreement(name,obs):
    same=(obs[0]*obs[1]>0).sum()
    opposite=(obs[0]*obs[1]<0).sum()
    rng=weights(dev,2718)
    vals=[]
    for row in rng:
        sample=obs[:,np.repeat(np.arange(obs.shape[1]),row.astype(int))]
        vals.append(np.corrcoef(rankdata(sample,axis=1))[0,1])
    n=obs.shape[1]
    valid.append([name,n,same,opposite,n-same-opposite,vals[0],*interval(np.array(vals))])

if __name__=='__main__':
    main()
    link()
    for name,rows,cols in [
        ('cells',cells,'study contrast first_other first_own second_other second_own gap_other gap_own H lo hi seeds positive'),
        ('paired',summary,'family contrast estimate lo hi joint_lo joint_hi'),
        ('seeds',perseed,'study contrast seed H'),
        ('held',held,'model pseudo_row pseudo_record M split_sd train_fold_mean test_pooled lo hi seeds'),
        ('components',diagnosis,'dataset view initial fraction lo_fraction hi_fraction first_pct second_pct'),
        ('agreement',valid,'vs_width_E people same opposite ties rho lo hi')]:
        if rows: pd.DataFrame(rows,columns=cols.split()).to_csv(P/(name+'.csv'),index=False)
