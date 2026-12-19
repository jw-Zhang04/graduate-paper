"""Participant marginals of the actual scikit-learn sample weights."""
from design_phone import Q,CONTEXT,SEEDS,frames,np,pd
from sklearn.utils.class_weight import compute_sample_weight


def main():
    d=frames()[2]
    rows=[]
    with np.load(Q/'plan.npz') as z:
        for context in CONTEXT:
            for f in range(5):
                plan=z[f'{context}_{f}']
                for name,weight in [('original','balanced'),('uniform',None)]:
                    # Three windows per recording; all receive the same class weight.
                    shares=[]
                    for mat in plan[:2]:
                        values=[]
                        for r in mat:
                            ix=np.repeat(r,3)
                            y=d.class_id.to_numpy()[ix]
                            u=d.person.to_numpy()[ix]
                            w=compute_sample_weight(weight,y)
                            assert np.isclose(w.sum(),len(y))
                            values.append(np.bincount(u,weights=w,minlength=61)/w.sum())
                        shares.append(np.stack(values))
                    delta=shares[1]-shares[0]
                    tv=np.abs(delta).sum(1)/2
                    combined=np.abs(delta.reshape(10,3,-1).mean(1)).sum(1)/2
                    assert combined.max()<1e-10
                    if weight is None: assert tv.max()<1e-12
                    for j in range(len(SEEDS)):
                        rows.append([context,f,SEEDS[j],name,100*tv[j],100*combined[j//3]])
    ranks=pd.DataFrame(rows,columns='context fold seed weighting tv_pct rotation_tv_pct'.split())
    ranks.to_csv(Q/'weight_shift.csv',index=False,float_format='%.10g')
    print(ranks.groupby(['context','weighting']).tv_pct.agg(['min','mean','max']).round(3))


if __name__=='__main__': main()
