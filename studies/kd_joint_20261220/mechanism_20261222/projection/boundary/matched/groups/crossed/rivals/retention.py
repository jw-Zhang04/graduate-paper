"""Conditional retention on CE errors and CE successes. No model or cutoff selection."""
import sys
import numpy as np
import pandas as pd
from score_rivals import MAIN, HERE, DATA, cells, S, INDEX, weights


def events(ds, old):
    for t,seed,pred in cells(ds,old):
        for person,ix in t.groupby("person").indices.items():
            right = {a:p[ix]==t.y.values[ix] for a,p in pred.items()}
            ce = right["CE"]
            for b in ["KD25","KD50","DKD25","DKD50","DIST","Fold",S]:
                if b not in right:
                    continue
                fix,harm = ~ce&right[b],ce&~right[b]
                for a in ["LS10","LS05",*MAIN]:
                    if a not in right:
                        continue
                    hit = right[a]
                    counts = [
                        fix,harm,fix&hit,harm&~hit,
                        ~ce&~right[b]&hit,ce&right[b]&~hit,
                        fix&right["LS10"],harm&~right["LS10"],
                    ]
                    c,h,keep,repeat,more,extra,lk,lr = 100*np.mean(counts,axis=1)
                    change = h-repeat-(c-keep)+more-extra
                    assert abs(change-100*(hit.mean()-right[b].mean()))<1e-10
                    yield ds,t.fold.iat[0],person,seed,b,a,c,h,keep,repeat,more,extra,lk,lr


def fraction(x):
    c,h,keep,repeat,more,extra,lk,lr = x.T
    assert c.min()>0 and h.min()>0
    gain,loss = 100*keep/c,100*repeat/h
    return dict(keep_pct=gain,repeat_pct=loss,gap=gain-loss,
                gap_vs_ls=gain-loss-100*(lk/c-lr/h),gain_vs_ls=100*(keep-lk)/c,
                loss_vs_ls=100*(repeat-lr)/h,protected=h-repeat,missed=c-keep,
                net=h-repeat-(c-keep)+more-extra)


def run(old):
    fields = "fix harm keep repeat more extra ls_keep ls_repeat".split()
    frame = pd.DataFrame((x for ds in DATA for x in events(ds,old)),columns=INDEX+["base","arm"]+fields)
    out = []
    for (b,a),t in frame.groupby(["base","arm"]):
        resampled,all_ds = [],[]
        for ds,u in t.groupby("ds"):
            assert not u.duplicated(INDEX).any()
            point = u[fields].mean().values
            all_ds.append(point)
            counts = u.groupby("h").person.nunique().values
            blocks = u.groupby(["h","seed"])[fields].mean().sort_index().values
            resampled.append(weights(ds,counts)@blocks)
            out.append(dict(ds=ds,base=b,arm=a,**dict(zip(fields,point)),**fraction(point)))
        mean = np.mean(all_ds,axis=0)
        row = dict(ds="All",base=b,arm=a,**dict(zip(fields,mean)),**fraction(mean))
        for name,values in fraction(np.mean(resampled,axis=0)).items():
            if name in ("gap_vs_ls","gain_vs_ls","loss_vs_ls","gap"):
                row[name+"_low"],row[name+"_high"] = np.quantile(values,[.025,.975])
        out.append(row)
    mode = "old" if old else "new"
    r = pd.DataFrame(out)
    r.to_csv(HERE/(mode+"_retention.csv"),index=False,float_format="%.10g")
    print(r.query("ds=='All' and arm=='Residual'").iloc[:,[1,11,12,13,14,15,16,17,18,19]].round(3).to_string(index=False))


if __name__=="__main__":
    for mode in sys.argv[1:] or ["old","new"]:
        assert mode in ["old","new"]
        run(mode=="old")
