"""Separate classes with the same low-capacity descriptor, and inspect natural six-class errors."""
from residual_model import ROOT,summarize
from thigh import D,V,OUT,load,filter_wave,terms,evaluation
from check import SEEDS,weights,lin,auc
from scipy.stats import rankdata
import numpy as np
import pandas as pd

def rms(x):
    return np.sqrt((x*x).sum(2).mean(1))

def components(x,g):
    v=(x*g).sum(2,keepdims=True)*g
    return v,x-v

def desc(x,g):
    v,h=components(x,g)
    z=(x*g).sum(2)
    e=np.linalg.norm(x,axis=2)
    a=rms(x).clip(1e-9)
    p=abs(np.fft.rfft((x-x.mean(1,keepdims=True))*np.hanning(80)[None,:,None],axis=1))**2
    p=p.sum(2)
    f=np.fft.rfftfreq(80,1/50)
    def band(lo,hi):return p[:,(f>=lo)&(f<hi)].sum(1)/p[:,1:].sum(1).clip(1e-12)
    def asym(t):
        diff=np.diff(t,axis=1)
        return (diff**3).sum(1)/(abs(diff)**3).sum(1).clip(1e-12)
    return dict(rms=a,vertical=rms(v),horizontal=rms(h),vertical_frac=(rms(v)/a)**2,
        crest=e.max(1)/a,rough=rms(np.diff(x,axis=1))/a,low=band(.5,1.6),high=band(3,6.1),
        rise=asym(e),vrise=asym(z),skew=(z**3).mean(1)/a**3)

def block(d):
    # Express scale only once. All variants use these same nine columns.
    return np.column_stack([np.log(d['rms'])]+[v for k,v in d.items() if k not in ('rms','vertical','horizontal')])

def probe(t,designs,split):
    rows=[]
    for other,lab in [(1,'down_up'),(2,'down_walk')]:
        pair=t.y.isin([0,other]).values
        for h in range(4):
            train=pair&(t.fold.values!=h)
            test=pair&(t.fold.values==h)
            assert set(t.person[train]).isdisjoint(t.person[test])
            w=weights(t.person.values[train],t.y.values[train])
            target=np.where(t.y.values[train]==0,1.,-1.)
            preds={}
            for name,x in designs.items():
                mu,beta=lin(x[train],w,target)
                preds[name]=(x[test]-mu)@beta
            for p,ix in t[test].groupby('person').indices.items():
                m=t.y.values[test][ix]==0
                def scores(z):
                    s=z[ix]
                    return np.array([auc(s,m),50*((s[m]>0).mean()+(s[~m]<=0).mean())])
                all_scores={k:scores(x) for k,x in preds.items()}
                for key,base,extra in [('add_res','rot','rot_res'),('vs_full','full','res'),
                      ('add_rot','res','rot_res'),('add_to_full','full','full_res'),
                      ('refinement','res','refined'),('net_over_sham','sham','res'),
                      ('net_add_sham','rot_sham','rot_res'),('net_add_full','rot_full','rot_res'),('res_minus_rot','rot','res')]:
                    all_scores[key]=all_scores[extra]-all_scores[base]
                for name,(a,b) in all_scores.items():
                    rows.append(dict(split=split,pair=lab,arm=name,person=p,auc=a,ba=b))
    return rows

def natural(t):
    ev=evaluation('MOT')
    y=ev.y.values
    vals=np.zeros((len(ev),7))
    for h in range(4):
        ix=ev.fold.values==h
        for seed in SEEDS:
            with np.load(V/f'runs/fixed/MOT_{h}_{seed}_1200_w1.npz') as z:
                for key in ('person','y'):np.testing.assert_array_equal(ev[key][ix],z[key])
                logits=z['CE']
                call=logits.argmax(1)
                delta=logits[:,0]-logits[:,1:].max(1)
                vals[ix]+=np.c_[100*(call==0),100*(call==1),100*(call==2),delta,
                    100*(z['Prior3'].argmax(1)==0),100*(z['Prior6'].argmax(1)==0),
                    100*(z['SFixed6'].argmax(1)==0)]/len(SEEDS)
    keys=['person','y','trial','start','fold']
    ids=t[keys].merge(ev[keys].assign(row=np.arange(len(ev))),on=keys,validate='1:1').row
    assert len(ids)==len(t)
    return pd.DataFrame(vals[ids],columns=['CE','to_up','to_walk','margin','Prior3','Prior6','SFixed6'])

def contrasts(t,signals,split,reference):
    rows=[]
    for (p,j),ix in t[t.y==0].groupby(['person','trial']).groups.items():
        idx=np.asarray(ix)
        for feat,s in signals.items():
            for ctrl in ['raw','stratified']:
                strata=[idx] if ctrl=='raw' else np.array_split(idx[np.argsort(signals['total_rms'][idx])],2)
                groups=[v[s[v].argsort()] for v in strata]
                low=np.concatenate([q[:len(q)//2] for q in groups])
                high=np.concatenate([q[-(len(q)//2):] for q in groups])
                assert len(low)==len(high)>0 and not set(low)&set(high)
                d=reference.iloc[high].mean()-reference.iloc[low].mean()
                rows.append(dict(person=p,trial=j,split=split,feature=feat,control=ctrl,**d,
                    rho=np.corrcoef(rankdata(s[idx]),rankdata(reference.margin.values[idx]))[0,1],
                    Prior6_CE=d.Prior6-d.CE,Prior6_Prior3=d.Prior6-d.Prior3))
    return pd.DataFrame(rows)

def run():
    t,g,w,a=load()
    native=natural(t)
    probes=[];checks=[]
    for split in ['later','earlier']:
        with np.load(ROOT/(split+'.npz')) as z:
            ids=z['ids'];y=z['target'];b=z['rigid'];bs=z['slide4']
        u=t.iloc[ids].reset_index(drop=True)
        ref=native.iloc[ids].reset_index(drop=True)
        gv=g[ids,10:-10]
        assert np.allclose(y,filter_wave(a[ids],6))
        res=y-b
        # Shift the predicted component, preserving the measured dynamic waveform.
        sham=y-np.roll(b,25,axis=1)
        r=desc(res,gv)
        d={name:block(desc(signal,gv)) for name,signal in [('full',y),('rot',b),
             ('refined',y-bs),('sham',sham)]}
        d['res']=block(r)
        d['scale']=d['res'][:,:1]
        d['shape']=d['res'][:,1:]
        for name,base,added in [('rot_res','rot','res'),('rot_full','rot','full'),('rot_sham','rot','sham'),('full_res','full','res')]:
            d[name]=np.c_[d[base],d[added]]
        probes.extend(probe(u,d,split))
        signals=dict(total_rms=rms(y),rot_rms=rms(b),fit=1-(rms(res)/rms(y))**2,
            new_fit=1-(rms(y-bs)/rms(y))**2,refined_rms=rms(y-bs),
            sham_rms=rms(sham),alignment=(y*b).sum((1,2))/(80*rms(y)*rms(b)),**r)
        raw=desc(y,gv)
        signals.update({'raw_'+k:raw[k] for k in ['vertical','horizontal','crest','rough','vrise','rise','vertical_frac']})
        checks.append(contrasts(u,signals,split,ref))
    p=summarize(pd.DataFrame(probes),['split','pair','arm'],'residual_probe')
    check=pd.concat(checks,ignore_index=True)
    check.to_csv(ROOT/'recording_contrasts.csv',index=False)
    c=check.drop(columns='trial').groupby(['person','split','feature','control']).mean().reset_index()
    q=summarize(c,['split','feature','control'],'residual_contrast')
    first=q.query("split=='later' and field=='CE' and control=='raw' and feature=='fit'")
    assert abs(first['mean'].item()+8.256)<.002
    print(p.query("split=='later' and field=='auc'").pivot(index='arm',columns='pair',values='mean').round(2))
    print(q.query("field=='CE'").pivot(index='feature',columns=['control','split'],values='mean').round(2))
if __name__=='__main__':run()
