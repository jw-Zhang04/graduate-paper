"""Post-hoc joint resampling of test people and complete three-seed training rotations."""
from report import B,targets,PRIMARY,PAIRS,ACTIONS,SEEDS,np,pd,threadpool_limits
from paired import DRAWS,draw_weights,counts,estimate


def evaluate(name,rows):
    _,parts,k=targets(name)
    with np.load(B/(name+'_pred.npz')) as z:
        np.testing.assert_array_equal(z['seeds'],SEEDS)
        np.testing.assert_array_equal(z['methods'],ACTIONS)
        p=z['pred']
    n=len(SEEDS)//3
    rng=np.random.default_rng(14436)
    # Never give individual windows, seeds inside a rotation, or methods separate weights.
    blocks=rng.multinomial(n,np.ones(n)/n,size=DRAWS)/n
    use=np.repeat(blocks/3,3,axis=1)
    ix=0
    for sample,d in parts.items():
        w=draw_weights(d,name=='extra')
        data=p[:,:,ix:ix+len(d)]
        ix+=len(d)
        original=pd.read_csv(B/(sample+'_effects.csv')).set_index(['comparison','metric'])
        results={}
        for tag,pred in zip(ACTIONS[:4],data[:4]):
            _,tp,den=counts(d,pred,k)
            size=(DRAWS,len(SEEDS),k)
            t=(w@tp.reshape(w.shape[1],-1)).reshape(size)
            b=(w@den.reshape(w.shape[1],-1)).reshape(size)
            values=estimate(t,b)
            pts=estimate(tp.sum(0),den.sum(0))
            groups=pts.reshape(n,3,2).mean(1)
            leave=(groups.sum(0)-groups)/(n-1)
            results[tag]=dict(point=pts.mean(0),people=values.mean(1),rotation=use@pts,
                              joint=(values*use[:,:,None]).sum(1),rotation_means=groups,leave=leave)
        obs={}
        for c in PRIMARY:
            l,r=PAIRS[c]
            obs[c]={q:val-results[r][q] for q,val in results[l].items()}
        for source in ['people','rotation','joint']:
            deviation=np.stack([np.abs(z[source]-z['point']) for z in obs.values()],axis=1)
            half=np.quantile(deviation.max(axis=(1,2)),.95)
            for c,z in obs.items():
                lo,hi=np.quantile(z[source],[.025,.975],axis=0)
                for j,metric in enumerate(['macro_f1','accuracy']):
                    val=z['point'][j]
                    check=original.loc[(c,metric)]
                    assert abs(val-check.change)<1e-7
                    if source=='people':
                        np.testing.assert_allclose([lo[j],hi[j],val-half,val+half],
                            [check.lo,check.hi,check.family_lo,check.family_hi],atol=1e-7)
                    m=z['rotation_means'][:,j]
                    omit=z['leave'][:,j]
                    rows.append([sample,c,metric,source,val,lo[j],hi[j],val-half,val+half,
                                 (m>1e-10).sum(),(m<-1e-10).sum(),m.min(),m.max(),omit.min(),omit.max()])
    assert ix==p.shape[2]


if __name__=='__main__':
    cases=[]
    with threadpool_limits(1):
        for name in ['extra','usc','utd','center']: evaluate(name,cases)
    fields='sample comparison metric vary change lo hi family_lo family_hi positive_groups negative_groups group_min group_max omit_min omit_max'
    a=pd.DataFrame(cases,columns=fields.split())
    a.to_csv(B/'resampling.csv',index=False,float_format='%.10g')
    print(a.query("vary=='joint'")[['sample','comparison','metric','change','family_lo','family_hi','positive_groups','omit_min','omit_max']].round(3).to_string(index=False))
