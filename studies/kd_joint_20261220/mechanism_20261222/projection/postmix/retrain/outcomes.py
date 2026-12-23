"""Paired student comparisons. Reuse the P2 scoring and resampling conventions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"joint"))
from report import P, KEYS, INDEX, TREE, DEEP, SEEDS, read, save, contrasts, read_logits, ref
from projection.analyze import GROUPS
from correction.analyze import paired_events

ARMS = ["Cap","MV","M"]
PAIRS = ["Cap-P2","Cap-LS10","Cap-MV","MV-M","MV-P2","M-P2","M-LS10","MV-LS10","Cap-CE"]


def panel_predictions(panel):
    ds = {"strong":"MOT", "deep":"WISDM"}.get(panel,panel)
    df = (pd.read_csv(P.parents[1]/"independent_20261222/results/evaluation.csv")
          if ds=="AICOS" else ref.windows(ds))
    new = read_logits(HERE/(panel+".npz"), ARMS+["LS10"],df)
    np.testing.assert_array_equal(new["LS10"],read_logits(P/(ds+".npz"),["LS10"],df)["LS10"])
    new.update(read_logits(P/(panel+".npz"),["P2"],df))
    assert all(np.isfinite(v).all() for v in new.values())
    return ds, df, {a:v.argmax(2) for a,v in new.items()}


def changes(panel,log):
    _, df, pred = panel_predictions(panel)
    n = df.groupby("fold").person.nunique()
    weights = n.loc[log.index.get_level_values("h")].to_numpy()
    rows = {}
    for phase in ("mid","end"):
        rows["fit_"+phase] = np.average(log["fit_"+phase],weights=n.sum()-weights)
        rows["held_"+phase] = np.average(log["held_"+phase],weights=weights)
    # Keep LS10 as the reference and trace which P2 decisions survive in Cap.
    ev = paired_events(df,dict(pred,E=pred["P2"]),"LS10","Cap")
    rows.update({k:100*ref.group(df,x).mean() for k,x in ev.items()})
    for base in ("LS10","P2","MV","M"):
        left, right, y = pred[base], pred["Cap"], df.y.to_numpy()
        for name, mask in [("fix",(left!=y)&(right==y)),("harm",(left==y)&(right!=y)),
                           ("other",(left!=y)&(right!=y)&(left!=right))]:
            rows[base+"_"+name] = 100*ref.group(df,mask).mean()
    return rows


def main():
    log,data = read(HERE,ARMS)
    geo = pd.read_csv(HERE.parent/"geometry.csv").set_index(KEYS).loc[log.index]
    np.testing.assert_array_equal(geo.limited_count,log.limited_count)
    for panel, cells in log[log.limited_count==0].groupby(level="panel"):
        with np.load(HERE/(panel+".npz")) as z:
            for _,h,s in cells.index:
                np.testing.assert_array_equal(z[f"fold{h}_{s}_Cap"],z[f"fold{h}_{s}_MV"])
    for a,b in zip(ARMS,["cap","V","M"]):
        np.testing.assert_allclose(log[a+"_ratio"],geo[b+"_full_rms_ratio"],rtol=0,atol=1e-10)
    effects = pd.concat([contrasts(data,k,PAIRS if k=="F1" else PAIRS[:4])
                         for k in ["F1","accuracy","NLL","fixed","harmed"]])
    by = pd.DataFrame.from_dict({p:changes(p,log.loc[p]) for p in TREE+DEEP}, orient="index")
    by["active_fraction"] = (log.limited_count>0).groupby(level="panel").mean()
    out = pd.DataFrame({k:by.loc[list(names)].mean() for k,names in GROUPS.items()}).T
    accuracy = data.pivot_table(index="panel",columns="arm",values="accuracy")
    for a in ["LS10","P2","M","MV"]:
        np.testing.assert_allclose((by[a+"_fix"]-by[a+"_harm"]).loc[accuracy.index],
                                   accuracy.Cap-accuracy[a],atol=1e-9)
    np.testing.assert_allclose(out.P2_fix,out.saved+out.extra_fix,atol=1e-9)
    np.testing.assert_allclose(out.P2_harm,out.fixes-out.kept+out.extra_harm,atol=1e-9)
    out.to_csv(HERE/"changes.csv",index_label="panel")
    save(HERE,data,effects)


if __name__=="__main__":
    main()
