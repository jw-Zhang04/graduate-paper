"""Descriptive sensitivity to individual participants. Keep the primary analysis unaltered."""
import numpy as np
import pandas as pd
from scipy.stats import trim_mean,binomtest
from threadpoolctl import threadpool_limits
from train import HERE,MATCHED
from evaluate import write,PARTS


def sensitivity():
    people=pd.read_csv(HERE/"matched_people.csv")
    support=pd.read_csv(HERE/"matched_support.csv").set_index("person")
    main=pd.read_csv(HERE/"matched_effects.csv").query("sample=='both' and metric=='accuracy'")
    rows,persons=[],[]
    for method in MATCHED:
        m=people[people.method==method]
        z=m.pivot(index="person",columns="subset",values="accuracy_delta").dropna()
        assert len(z)==31
        z["seen_minus_new"]=z.seen-z.new_pair
        n=support.loc[z.index,list(PARTS)]
        frame=z[[*PARTS,"seen_minus_new"]].to_numpy()
        original=frame.mean(axis=0)
        np.testing.assert_allclose(original,main.loc[main.method==method,"point"],atol=1e-7)
        loo=(len(z)*original-frame)/(len(z)-1)
        table=z.join(n.add_suffix("_n"))
        for j,(pid,record) in enumerate(table.iterrows()):
            persons.append(dict(method=method,person=pid,seen_records=int(record.seen_n),
                                new_records=int(record.new_pair_n),seen=record.seen,new_pair=record.new_pair,
                                seen_minus_new=record.seen_minus_new,loo_seen=loo[j,0],
                                loo_new=loo[j,1],loo_difference=loo[j,2]))
        # Identify two large contrasts after seeing the estimates, never for eligibility.
        extreme=abs(z.seen_minus_new).nlargest(2).index
        masks={"both":np.ones(len(z),bool),
               "min_2_each":(n.min(axis=1)>=2).to_numpy(),"min_3_each":(n.min(axis=1)>=3).to_numpy(),
               "omit_two_largest_absolute":~z.index.isin(extreme)}
        for which,mask in masks.items():
            x=frame[mask]
            count=len(x)
            assert count>=2
            w=np.random.default_rng(121211).multinomial(count,np.full(count,1/count),size=2000)/count
            effect=x.mean(axis=0)
            bounds=np.quantile(w@x,[.025,.975],axis=0)
            for ix,metric in enumerate([*PARTS,"seen_minus_new"]):
                a=x[:,ix]
                pos,neg=(a>1e-8).sum(),(a< -1e-8).sum()
                rows.append(dict(method=method,sample=which,people=count,
                                 seen_records=n.loc[mask,"seen"].sum(),new_records=n.loc[mask,"new_pair"].sum(),
                                 contrast=metric,mean=effect[ix],median=np.median(a),trim10=trim_mean(a,.1),
                                 min_without_one=(a.sum()-a.max())/(count-1),
                                 max_without_one=(a.sum()-a.min())/(count-1),
                                 positive=pos,negative=neg,tied=count-pos-neg,
                                 sign_two_sided=binomtest(int(pos),int(pos+neg)).pvalue if pos+neg else 1.,
                                 p025=bounds[0,ix],p975=bounds[1,ix]))
    write(rows,"matched_influence")
    write(persons,"matched_delete")
    print(pd.DataFrame(rows).query("method=='common_g'").round(3).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        sensitivity()
