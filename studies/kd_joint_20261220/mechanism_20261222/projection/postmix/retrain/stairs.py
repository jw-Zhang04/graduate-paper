"""Follow-up: true stair windows' share of native macro-F1 changes, before merging."""
import numpy as np
import pandas as pd
from outcomes import HERE, P, SEEDS, TREE, DEEP, GROUPS, panel_predictions, read_logits
from by_action import LABELS, split_edges, weight_draw

PAIRS = ["Cap-LS10","P2-LS10","C-LS10","P2-C","Cap-P2"]


def compare(panel):
    ds,df,pred = panel_predictions(panel)
    pred["C"] = read_logits(P/(panel+".npz"),["C"],df)["C"].argmax(2)
    names = LABELS[ds].split()
    stairs = np.isin(names,["up","down","stairs"])
    rows = []
    for person,ix in df.groupby("person").indices.items():
        y = df.y.to_numpy()[ix]
        mask = stairs[y]
        for i,seed in enumerate(SEEDS):
            for pair in PAIRS:
                a,b = (pred[n][i,ix] for n in pair.split("-"))
                _,_,pts,alt = split_edges(y,a,b,len(names))
                wrong = stairs[a[mask]]
                prior = stairs[b[mask]]
                rows.append((pair,person,seed,pts.sum(),pts[stairs].sum(),alt[stairs].sum(),
                             100*(wrong.mean()-prior.mean()),100*((a[mask]==y[mask]).mean()-
                             (b[mask]==y[mask]).mean())))
    return pd.DataFrame(rows,columns="pair person seed F1 points alt merged_recall native_recall".split())


if __name__=="__main__":
    rng = np.random.default_rng(20261223)
    actions = pd.read_csv(HERE/"actions.csv")
    results,draws = {},{}
    for panel in TREE+DEEP:
        df = compare(panel)
        users = weight_draw(rng,df.person.nunique())
        seeds = weight_draw(rng,len(SEEDS))
        for pair,g in df.groupby("pair"):
            d = g.pivot(index="person",columns="seed",values="points")[SEEDS].to_numpy()
            x = d.mean(1)
            leave = (x.sum()-x)/(len(x)-1)
            if pair=="Cap-LS10":
                keep = (actions.panel==panel)&(actions.base=="LS10")&(actions["mode"]=="native")
                check = actions[keep & actions.action.isin(["stairs","up","down"])].points.sum()
                assert abs(x.mean()-check)<1e-8
            results[panel,pair] = dict(F1=g.F1.mean(),points=x.mean(),alt=g.alt.mean(),other=g.F1.mean()-x.mean(),
                recall=g.native_recall.mean(),merged_recall=g.merged_recall.mean(),
                people=len(x),down=(x < -1e-10).sum(),seeds_down=(d.mean(0)<-1e-10).sum(),
                leave_min=leave.min(),leave_max=leave.max())
            draws[panel,pair] = ((users@d)*seeds).sum(1)
    tab = pd.DataFrame.from_dict(results,orient="index")
    tab.index.names = ["panel","pair"]
    for group,panels in GROUPS.items():
        for pair in PAIRS:
            if len(panels)>1:
                t = tab.loc[[(p,pair) for p in panels]]
                tab.loc[(group,pair),:] = t.mean()
                for col in ["people","down","seeds_down"]:
                    tab.loc[(group,pair),col] = t[col].sum()
                for col in ["leave_min","leave_max"]:
                    tab.loc[(group,pair),col] = np.nan
            d = np.mean([draws[p,pair] for p in panels],axis=0)
            tab.loc[(group,pair),["lo","hi"]] = np.quantile(d,[.025,.975])
    tab.to_csv(HERE/"stairs.csv",float_format="%.10g")
    print(tab.points.unstack().round(4))
