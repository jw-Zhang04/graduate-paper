"""Select a common budget on training subjects only, using balanced LS10."""
from itertools import combinations
from time import perf_counter
from signals import sys, Path, inputs, base, torch, np, pd, HERE
from engine import weights, present, fit, metrics


def choose(rows):
    votes = []
    for h in range(4):
        dev = rows.query("split=='inner' and a!=@h and b!=@h and fold!=@h")
        assert not dev.duplicated(["ds","person","seed","epochs"]).any()
        score = dev.groupby(["epochs","ds"]).F1.mean().groupby("epochs").mean()
        best = score.idxmax()
        use = 3 if score.max()-score.loc[3]<=.5 else best
        votes.append(dict(h=h,one=score.loc[1],three=score.loc[3],six=score.loc[6],epochs=int(use)))
    return pd.DataFrame(votes)


def main(cache):
    table,raw,ev,query = inputs(cache)
    rows = []
    start = perf_counter()
    for a,b in combinations(range(4),2):
        keep = table.h.isin([a,b]).to_numpy()
        test = ~ev.h.isin([a,b]).to_numpy()
        t = table[keep].reset_index(drop=True)
        v = ev[test].reset_index(drop=True)
        assert not set(zip(t.ds,t.person)) & set(zip(v.ds,v.person))
        x = torch.tensor(raw[keep,:,:3]).transpose(1,2)
        x = x/x.square().mean((1,2),keepdim=True).sqrt()
        both = torch.cat((x,query[test])).cuda()
        weight = weights(t)["equal"]
        for seed in [24101,24102]:
            for epochs in [1,3,6]:
                s = present(raw[keep],epochs,10*a+b,seed,False)
                ids = s[1]
                q = .9*np.eye(5)[t.action.values[ids]]+.02
                w = weight[ids]*len(s[2])/epochs
                score, info = fit(s,both,dict(LS10=(q,w)),verify=not rows)
                z = score["LS10"]
                if not rows:
                    print("gradient check",info)
                for split,d,zz in (("fit",t,z[:len(t)]),("inner",v,z[len(t):])):
                    rows.append(metrics(d,zz).assign(a=a,b=b,split=split,seed=seed,epochs=epochs))
        print(a,b,round(perf_counter()-start,1),"s",flush=True)
    out = pd.concat(rows,ignore_index=True)
    print(out.groupby(["split","epochs","ds"])[["F1","acc","NLL"]].mean().groupby(level=[0,1]).mean())
    print(choose(out))
    out.to_csv(HERE/"validation.csv.gz",index=False)
    choose(out).to_csv(HERE/"budget.csv",index=False)


if __name__=="__main__":
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        main(Path(sys.argv[1]))
