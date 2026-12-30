"""Which classes account for the net O state? Conserves the original person and action-pair weights."""
from flow import *
def run():
    v=pd.read_csv(OUT/'pair_index.csv.gz'); v=v[v.close].copy()
    rows=[]
    for ds,f in v.groupby('ds'):
        labels=np.array(LABELS[ds].split());n=f.person.nunique()
        T=pd.read_csv(CACHE/(ds+'.csv'))
        for h,g in f.groupby('h'):
            for seed in seeds:
                arm={};pred={}
                for a in ['M3','M6']:
                    z=np.full((len(T),len(labels)),np.nan)
                    z[T.fold==h]=np.load(runs/f'{ds}_{h}_{seed}_{a}.npz')['logits']
                    arm[a]=states(z,g)
                    pred[a]=z[np.r_[g.left,g.right]].argmax(1)
                w=100/(2*len(seeds)*n*g.groupby('person').action.transform('nunique')*g.groupby(['person','action']).i.transform('size'))
                for source,dest,sign in [('M3','M6',1),('M6','M3',-1)]:
                    k=(arm[dest]==2)&(arm[source]!=2)
                    for q in np.flatnonzero(k):
                        idx=q%len(g);r=g.iloc[idx];b=q>=len(g);y=r.j if b else r.i;other=r.i if b else r.j
                        rows.append([ds,h,seed,r.person,r.action,labels[y],labels[other],labels[pred[dest][q]],labels[pred[source][q]],
                                     ('D' if arm[source][q]==1 else 'C'),pred[dest][q]==pred[source][q],w.iloc[idx]*sign])
    z=pd.DataFrame(rows,columns='ds h seed person action truth opponent third other_pred state unchanged contribution'.split())
    z.to_csv(OUT/'destination_events.csv',index=False)
    a=z.groupby(['ds','truth','opponent','third']).contribution.sum().reset_index()
    a.to_csv(OUT/'destination_summary.csv',index=False)
    x=pd.read_csv(OUT/'flow_summary.csv').query('scope=="close" and contrast=="M6-M3" and ds!="main"').set_index('ds')
    assert abs(z.groupby('ds').contribution.sum()-x.third).max()<1e-9
    print(a.sort_values('contribution',ascending=False).groupby('ds').head(2).round(4).to_string(index=False))
    print(z[z.ds!='KU'].groupby(['state','unchanged']).contribution.sum()/3)
if __name__=='__main__':run()
