"""Person-first effects. No training and no per-window independence assumption."""
from common import *
from evaluate import ARMS
from probes import auc,corr,controls
def compare(raw,keys,name,fields):
    t=raw.set_index(['arm',*keys,'person','h','seed'])[fields]
    out=[]
    for i,j in [('P6','P3'),('M6','M3'),('S6a','S3a'),('S6a','P6'),('P6','CE'),('P3','CE'),('S6a','CE'),('LS10','CE')]:
        z=t.loc[i]-t.loc[j];z['arm']=i+'-'+j;out.append(z.reset_index())
    for i,j in [('M6','M3'),('S6a','S3a')]:
        z=t.loc[i]-t.loc[j]-t.loc['P6']+t.loc['P3'];z['arm']=i+'_interaction';out.append(z.reset_index())
    summarise(pd.concat(out,ignore_index=True),keys+['arm'],name)
def trial(ds):
    t,raw=get(ds);names=LABELS[ds].split();walk=names.index('walk')
    dst='stairs' if ds=='WISDM' else 'down'
    j=names.index(dst);x=raw[:,:,:3].astype(float)
    ctrl=controls(x)
    arr=pd.read_csv(D/(ds+'_arrow.csv.gz')); assert np.array_equal(arr.row,t.row)
    aa=arr.arrow.values;uniq=arr['unique'].values
    pairs=[('walk',dst)] if ds=='WISDM' else [('walk','down'),('up','down'),('walk','up')]
    rev=[];flow=[];contrasts=[];trail=[];geom=[];blocks=[];native=[];toc=[];link=[]
    for h in FOLDS:
        test=t.index[t.fold==h].to_numpy()
        sub=t.iloc[test].reset_index(drop=True)
        for arm in ARMS:
            for seed in SEEDS:
                with np.load(D/'predictions'/f'{ds}_{h}_{seed}_{arm}.npz') as arch:
                    data=dict(arch)
                z=data['z']
                for p,g in sub.groupby('person'):
                    key={'ds':ds,'h':h,'person':p,'arm':arm,'seed':seed}
                    ids={names[k]:r.index.values for k,r in g.groupby('y')}
                    ix=g.index.values; y=g.y.values
                    ok=z[0,ix].argmax(-1)
                    cm=np.bincount(y*len(names)+ok,minlength=len(names)**2).reshape(len(names),-1)
                    f1=200*np.mean(cm.diagonal()/(cm.sum(1)+cm.sum(0)))
                    native.append(dict(**key,macro_f1=f1,acc=100*(ok==y).mean()))
                    for act,idx in ids.items():
                        row=test[idx];y0=names.index(act);other=j if y0!=j else walk
                        f,b=z[:,idx].argmax(-1);m=z[0,idx,other]-z[0,idx,y0]
                        score=aa[row];valid=uniq[row]
                        diag=dict(**key,act=act)
                        rev.append(dict(**diag,fwd=100*(f==j).mean(),back=100*(b==j).mean(),change=100*((b==j).mean()-(f==j).mean()),
                            gain_dedup=100*((b[valid]==j).mean()-(f[valid]==j).mean()),
                            correct=100*(f==y0).mean(),rev_correct=100*(b==y0).mean(),even_correct=100*(z[:,idx].mean(0).argmax(-1)==y0).mean()))
                        if arm=='P3':
                            link.append(dict(**diag,rival_r=corr(score,m),adjusted_r=corr(score,m,ctrl[row])))
                            for k,lab in enumerate(names):
                                flow.append(dict(**diag,destination=lab,fwd=100*(f==k).mean(),back=100*(b==k).mean(),change=100*((b==k).mean()-(f==k).mean())))
                            # Surrogates keep their own orientation for paired reversal.
                            def rates(a):
                                ab=a.argmax(-1)
                                return np.array([(ab[:,s]==j).mean() for s in (0,1)])*100
                            st={'real':z[:,idx][None,...],'ft':data['ft'][:,:,idx],'it':data['it'][:,:,idx],
                                'dense':data['dense'][:,idx][None,...],'five':np.stack([z[0,idx],data['rev5'][idx]])[None,...]}
                            gain0=np.diff(rates(st['real']))[0]
                            for cond,sc in st.items():
                                ff,bb=rates(sc)
                                co=(sc[:,0].argmax(-1)==y0).mean()
                                trail.append(dict(**diag,condition=cond,fwd=ff,back=bb,change=bb-ff,attenuation=gain0-bb+ff,correct=co*100,
                                    move_from_real=ff-100*(f==j).mean(),move_from_reverse=ff-100*(b==j).mean(),
                                    margin=(sc[:,0,:,j]-sc[:,0,:,walk]).mean(),rev_margin=(sc[:,1,:,j]-sc[:,1,:,walk]).mean()))
                            for cond,ref in [('real',data['geometry'][0,idx]),('reverse',data['geometry'][1,idx]),('ft',data['sur_geo'][::2,idx]),('it',data['sur_geo'][1::2,idx])]:
                                val=ref.reshape(-1,4);full,orth,cos,near=val.T
                                geo=val.reshape(-1,len(idx),4)
                                nat=data['geometry'][0,ids[dst]]
                                txt=dict(**diag,condition=cond)
                                geom.append(dict(**txt,q95_rate=100*(full>1).mean(),q95_null=100*(orth>1).mean(),
                                    d_mean=full.mean(),d_null_mean=orth.mean(),cos=cos.mean(),nearest=100*near.mean(),
                                    farther_than_natural=100*auc(full,nat[:,0]),null_farther=100*auc(orth,nat[:,1])))
                            # Joint cell, not just comparing marginal rates.
                            geom0=data['geometry'][1,idx]
                            blocks.append(dict(**diag,both=100*((b==j)&(geom0[:,3]==1)).mean(),
                               discordant=100*((b==j)&(geom0[:,3]==0)).mean(),
                               far_called_down=100*((b==j)&(geom0[:,0]>1)).mean(),
                               null_far_called_down=100*((b==j)&(geom0[:,1]>1)).mean()))
                    for u,v in pairs:
                        l,r=ids[u],ids[v];pk=dict(**key,pair=u+'-'+v)
                        d=dict(**pk);c1=names.index(u);c2=names.index(v)
                        for n,zz in [('real',z[0]),('even',z.mean(axis=0)),('odd',(z[0]-z[1])/2)]:
                            m=zz[:,c1]-zz[:,c2];pred=zz.argmax(-1)
                            d[n+'_auc']=100*auc(m[l],m[r])
                            d[n+'_ba']=50*((m[l]>0).mean()+(m[r]<0).mean())
                            d[n+'_full']=50*((pred[l]==c1).mean()+(pred[r]==c2).mean())
                            d[n+'_outside']=50*sum(((pred[idx]!=c1)&(pred[idx]!=c2)).mean() for idx in (l,r))
                        for i in ['auc','ba','full','outside']:d['gap_'+i]=d['real_'+i]-d['even_'+i]
                        d['lost_to_other']=d['real_ba']-d['real_full'];d['rival_loss']=100-d['real_ba']
                        contrasts.append(d); assert d['lost_to_other']>=-1e-8
    print(ds,flush=True)
    return [rev,flow,contrasts,trail,geom,blocks,native,link]
if __name__=='__main__':
    datasets=parallel(trial,DS)
    sets=[sum(items,[]) for items in zip(*datasets)]
    for entries,(title,ks,cols) in zip(sets,[
      ('direction',['act'],'fwd back change correct rev_correct'),
      ('flow',['act','destination'],''),
      ('pairs',['pair'],'real_ba real_auc real_full lost_to_other gap_full'),
      ('phase',['act','condition'],''),
      ('geometry',['act','condition'],''),
      ('joint',['act'],''),
      ('natural',[],'macro_f1 acc'),
      ('link',['act'],'')]):
        d=summarise(entries,['ds',*ks,'arm'],title)
        if cols:compare(d,['ds',*ks],title+'_contrasts',cols.split())
