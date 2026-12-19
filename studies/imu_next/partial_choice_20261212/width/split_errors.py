"""Trace the bidirectional screen's remaining errors to the source windows."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_pairs import candidate_sets
from split_audio import extract,SEEDS
from train_width import HERE,PRIVATE
from choose_width import write


def shared(x,y):
    return 168-np.abs(np.array([0,45,89])[x%3]-np.array([0,45,89])[y%3])


def votes(x,y):
    z=(x[26:]==y[26:]).reshape(2,13)
    return int(z.any(axis=0).sum())


def run(cache):
    folder=cache/PRIVATE
    table=pd.read_csv(folder/"prospective"/"quality.csv")
    rows=table.index[table.used==1].to_numpy()
    a,who=extract(folder)
    a=a[1]
    first=[]
    for i in rows:
        path=folder/"prospective"/"raw"/f"{i:04}.dat"
        first.append(pd.read_csv(path,nrows=1,header=None).to_numpy()[0,:13])
    first=np.array(first,dtype=np.float32)
    pairs=[]
    for j,k in ((0,1),(1,2),(0,2)):
        score=np.array([votes(x,y) for x,y in zip(a[j::3],a[k::3])])
        pairs.append(dict(slot1=j,slot2=k,shared=shared(j,k),pairs=len(score),
                          zero=(score==0).sum(),one=(score==1).sum(),two_plus=(score>=2).sum()))
    write("extrema_per_pair",pairs)
    print(pd.DataFrame(pairs).to_string(index=False))
    errors=[]
    counts=pd.read_csv(HERE/"splits_by_seed.csv")
    selected=counts[(counts.width==168)&(counts.rule=="exact_or_bidir")]
    for seed in SEEDS:
        for mode in ("row","record"):
            rng=np.random.default_rng(seed)
            ids=rng.permutation(len(a)) if mode=="row" else (3*rng.permutation(len(rows))[:,None]+[0,1,2]).ravel()
            tr,te=ids[:1398],ids[1398:]
            case=selected[(selected["mode"]==mode)&(selected.seed==seed)]
            missed=wrong=0
            for i,sets in enumerate(candidate_sets(a[tr],a[te])):
                q=te[i]
                true=tr[(tr//3)==(q//3)]
                hit=tr[sorted(sets[-1])]
                base=dict(mode=mode,seed=seed,query=int(q),q_slot=q%3,n_true=len(true),
                          platform=table.iloc[rows[q//3]].platform)
                if len(true) and q//3 not in hit//3:
                    missed+=1
                    # Even allowing all repetitions, an unmatched true pair should have too few votes.
                    best=max(votes(a[q],a[j]) for j in true)
                    errors.append(dict(**base,error="miss",candidates=len(hit),max_common=shared(q,true).max(),
                                       best_votes=best))
                other=hit[hit//3!=q//3]
                if len(other):
                    wrong+=1
                    eq=np.all(first[other//3]==first[q//3],axis=1)
                    tied=0
                    for j in other:
                        same=((a[q,26:]==a[j,26:])&(a[q,26:]==np.tile(first[q//3],2)))
                        tied+=int(same.reshape(2,13).any(axis=0).sum()>=2 and q%3==0 and j%3==0)
                    errors.append(dict(**base,error="unrelated",candidates=len(hit),
                                       n_wrong=len(other),same_first_frames=eq.sum(),two_at_start=tied,
                                       other_people=(who[other]!=who[q]).sum()))
            assert (missed,wrong)==(case.missed.sum(),case.wrong.sum())
    out=pd.DataFrame(errors)
    write("split_errors",out)
    print(out.groupby(["mode","error","platform","n_true"]).size().to_string())
    print(out[out.error=="miss"].groupby(["max_common","best_votes"]).size().to_string())
    print(out[out.error=="unrelated"][["n_wrong","same_first_frames","two_at_start","other_people"]].sum())


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("cache",type=Path)
    with threadpool_limits(limits=1):
        run(ap.parse_args().cache)
