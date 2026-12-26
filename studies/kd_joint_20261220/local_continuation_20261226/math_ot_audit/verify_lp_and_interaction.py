"""Paired interaction and an independent sparse LP implementation for real panels."""
import itertools,json
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.special import softmax
import swap as s
def lp(z,q):
    n,k=z.shape;p=np.arange(n*k)
    A=coo_matrix((np.ones(n*k*2),(np.r_[np.repeat(np.arange(n),k),n+np.tile(np.arange(k),n)],np.r_[p,p])),shape=(n+k,n*k)).tocsr()
    B=np.r_[np.ones(n),q]
    r=linprog(-z.ravel(),A_eq=A,b_eq=B,bounds=(0,None),method='highs')
    assert r.success,r.message
    sol=r.x.reshape(n,k)
    np.testing.assert_allclose(sol,np.round(sol),atol=1e-7)
    np.testing.assert_allclose(sol.sum(0),q,atol=1e-10)
    np.testing.assert_allclose(sol.sum(1),1,atol=1e-10)
    return sol.argmax(1),float(-r.fun)
def main():
    t=pd.read_csv(s.OUT/'person_seed_swaps.csv');records=[];tests=0;maxerr=0.
    # one actual person from each fold, all 7 comparison cells, first seed,
    # both score definitions, both directions: independently solve sparse LP.
    for ds in s.DSET:
        for h in range(4):
            seed=s.SEEDS[0]
            inp={}
            for mode in ('body','total','mimic','capacity'):
                with np.load(s.CACHE/f'{ds}_{mode}'/f'test_{seed}_{h}.npz',allow_pickle=False) as a:inp[mode]={k:a[k] for k in a.files}
            persons=inp['body']['person'];person=int(persons.min());keep=persons==person
            for v,srcA,a,srcB,b,comp in s.PAIRS:
                za,zb=[inp[src][arm][keep].astype(float) for src,arm in [(srcA,a),(srcB,b)]]
                for mode in s.MODES:
                    z=(za,zb) if mode=='logit' else (softmax(za,axis=1),softmax(zb,axis=1))
                    row=t.query('dataset==@ds and view==@v and comparison==@comp and person==@person and seed==@seed and mode==@mode').iloc[0]
                    for i,j in [(0,1),(1,0)]:
                        q=s.quota(z[j].argmax(1),6)
                        lab,obj=lp(z[i],q);mainlab,co,_=s.solve(z[i],q)
                        np.testing.assert_array_equal(lab,mainlab)
                        err=abs(co['primal']-obj);assert err<1e-7
                        maxerr=max(maxerr,err);tests+=1
                        tag=str(i)+str(j);np.testing.assert_allclose(row[tag+'_primal'],obj,atol=1e-7,rtol=1e-11)
    for (ds,mode),g in t.query("comparison.str.startswith('mimic')",engine='python').groupby(['dataset','mode']):
        p=g.pivot(index=['person','seed','fold'],columns='comparison',values=['score','count','total','score_at_old','score_at_new','delta_U','delta_R'])
        for a in ['s3','sd']:
            delta=p.xs('mimic_s6_t6_vs_t3',axis=1,level=1)-p.xs('mimic_'+a+'_t6_vs_t3',axis=1,level=1)
            pp=delta.groupby('person').mean()
            n=len(pp); b=pp.to_numpy()[np.random.default_rng(12262026).integers(n,size=(10000,n))].mean(1)
            ci=np.quantile(b,[.025,.975],axis=0)
            for i,k in enumerate(pp.columns):
                records.append(dict(dataset=ds,mode=mode,contrast='s6_minus_'+a,metric=k,mean=pp[k].mean(),lo=ci[0,i],hi=ci[1,i],people=n,people_pos=(pp[k]>0).sum(),folds_pos=(delta.groupby('fold').mean()[k]>0).sum(),seeds_pos=(delta.groupby('seed').mean()[k]>0).sum()))
    r=pd.DataFrame(records);s.write_csv(r,'mimic_interactions.csv')
    proof=dict(independent_lp_cross_checks=tests,max_hungarian_lp_objective_gap=maxerr)
    target=s.OUT/'lp_check.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(proof,indent=2),'utf-8')
    print(proof)
    print(r.query("mode=='logit' and contrast=='s6_minus_sd' and metric in ['score','count','total','score_at_old','score_at_new']").round(4).to_string(index=False))
if __name__=='__main__':main()
