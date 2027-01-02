"""Answer the original 450-step question with the original proxy and P6 arrays."""
import sys
from pathlib import Path
from zipfile import ZipFile
from devices import devices
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'transfer_review_20270102'))
from review import (np,pd,packet,held,OUT,meta,SEEDS,parts,weights,readout,metrics,
                    LABELS,threadpool_limits)


def compare(z,ds):
    t=meta(z,ds)
    lab=LABELS[ds]
    acts=[lab.index(c) for c in ['walk','up','down','stairs'] if c in lab]
    if ds=='AICOS':
        folder=D.parents[1]/'independent_20261222/results'
        m=pd.read_csv(folder/'train.csv').iloc[t.row].reset_index(drop=True)
        np.testing.assert_array_equal(t[['person','y']],m[['person','y']])
        t=t.join(m[['name']]).join(pd.read_csv(folder/'cohort.csv').set_index('name')[['device','trial']],on='name')
    rows=[]
    for h in [1,2,3]:
        tr=t.fold.to_numpy()!=h
        obj=packet(z,f'proxy/{ds}_{h}_target',t.row)
        with np.load(OUT/f'{ds}_{h}.npz') as a:
            np.testing.assert_array_equal(a['rows'],t.row)
            d=dict(a)
        logits=np.full((len(t),len(lab)),np.nan)
        for k,fit,va in parts(t,h):
            if k<3:logits[va]=packet(z,f'cache/{ds}_{h}_27023_A_{k}',t.row[va])['z']
        w=weights(t[tr])
        w*=1200/w.sum()
        for s in SEEDS:
            p=t[~tr].copy()
            r=packet(z,f'proxy/{ds}_{h}_{s}',p.row)
            logits[~tr]=held(z,ds,h,s,'A',p.row)['z']
            x=np.c_[logits-logits.mean(1,keepdims=True),d['ax']]
            p['Base']=r['Base'].argmax(1)
            p['P6']=held(z,ds,h,s,'P6',p.row)['z'].argmax(1)
            p['Wave']=readout(np.c_[x,d['sync']],t.y.values,tr,w)[0].argmax(1)
            p['FixedWave']=(r['Real']+((d['sync'][~tr]-obj['truth'][~tr])/r['Real_sd'][-5:])@r['Real_coef'][:,-5:].T).argmax(1)
            rows.append(p.assign(seed=s))
    df=pd.concat(rows,ignore_index=True)
    methods=['Base','P6','Wave','FixedWave']
    if ds=='AICOS':
        devices(df,methods,'Base').to_csv(D/'legacy_devices.csv',index=False,float_format='%.6f')
    out=[]
    for m in methods:
        vals=[metrics(g.y.values,g[m].values,len(lab),acts) for _,g in df.groupby(['person','seed'])]
        assert np.isfinite(vals).all()
        out.append([ds,m,t.person.nunique(),*np.mean(vals,axis=0)])
    return out


if __name__=='__main__':
    with ZipFile(sys.argv[1]) as z, threadpool_limits(limits=1):
        rows=sum((compare(z,ds) for ds in ('MOT','WISDM','AICOS')),[])
        df=pd.DataFrame(rows,columns=['ds','method','people','gait','F1','walk','stairs'])
        df.to_csv(D/'legacy.csv',index=False,float_format='%.6f')
        print(df.round(3))
