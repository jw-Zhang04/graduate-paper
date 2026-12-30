"""Describe the fixed primary gait-only probe and deployable reranker; no new feature, model or selection."""
import audit as a
import numpy as np,pandas as pd
def rates(y,p,ds):
    w,u,d=(2,1,0) if ds=='MOT' else (0,1,2)
    m=np.bincount(6*y+p,minlength=36).reshape(6,6);r=m/np.maximum(m.sum(1,keepdims=True),1)
    return dict(walk_to_stairs=100*(r[w,u]+r[w,d]),stairs_to_walk=50*(r[u,w]+r[d,w]),stair_direction_swap=50*(r[u,d]+r[d,u]),up_to_down=100*r[u,d],down_to_up=100*r[d,u],walk_to_up=100*r[w,u],walk_to_down=100*r[w,d],up_to_walk=100*r[u,w],down_to_walk=100*r[d,w])
def main():
    out=[]
    for ds in ('MOT','UCI'):
        frame,x,ei=a.getdata(ds);p=frame.person.to_numpy();y=frame.y.to_numpy();f=frame.fold.to_numpy()
        batches=[a.features(x[j:j+256]) for j in range(0,len(x),256)];E=np.concatenate([b[0] for b in batches]);O=np.concatenate([b[1] for b in batches])
        for h in range(4):
            train=np.flatnonzero((f!=h)&(y<3));v=ei[f[ei]==h]
            for method,X in [('even',E),('arrow',np.c_[E,O])]:
                pr=a.logistic(X[train],y[train],p[train],X[v]).argmax(1)
                for uid in np.unique(p[v]):
                    i=(p[v]==uid)&(y[v]<3); out.append(dict(ds=ds,fold=h,person=uid,family='gait_only_probe',method=method,seed=0,**rates(y[v][i],pr[i],ds)))
            with np.load(a.OUT/'predictions.npz',allow_pickle=False) as z:
                tag=f'{ds}_{h}_'
                np.testing.assert_array_equal(z[tag+'y'],y[v]);np.testing.assert_array_equal(z[tag+'person'],p[v])
                for method in ('LS10','plus_arrow'):
                    for j,seed in enumerate(a.SEEDS):
                        pp=z[tag+method][j]
                        for uid in np.unique(p[v]):
                            i=(p[v]==uid)&(y[v]<3);out.append(dict(ds=ds,fold=h,person=uid,family='matched_LS',method=method,seed=seed,**rates(y[v][i],pp[i],ds)))
    out=pd.DataFrame(out);out.to_csv(a.OUT/'pair_rates_people.csv',index=False);summ=[]
    mets=list(rates(np.arange(6),np.arange(6),'UCI'))
    for (ds,fam),g in out.groupby(['ds','family']):
        sm=g.groupby(['person','method'])[mets].mean().unstack('method')
        b,m=('even','arrow') if fam=='gait_only_probe' else ('LS10','plus_arrow')
        for met in mets:
            l,r=sm[met,b],sm[met,m];summ.append(dict(ds=ds,family=fam,rate=met,baseline=l.mean(),candidate=r.mean(),**a.reportdiff(r-l)))
    summ=pd.DataFrame(summ);summ.to_csv(a.OUT/'pair_rates_summary.csv',index=False);print(summ[summ.rate.isin(['walk_to_stairs','stairs_to_walk','stair_direction_swap'])].round(3).to_string(index=False))
if __name__=='__main__':main()