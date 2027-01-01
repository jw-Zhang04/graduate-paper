"""Post-hoc accounting of held-person predictions. No change to trained models."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
V = OUT.parent
sys.path.insert(0, str(V))
from collection_check import LABELS, SEEDS, evaluation, score
from stage5_report import boot_weights

SIZES = {'AICOS':22, 'MOT':24, 'WISDM':48}
PAIRS = [('SFixed6','Prior6'), ('SFixed3','Prior3'), ('Prior6','Prior3'),
         ('SFixed6','Prior3'), ('Prior6','CE')]


def stair_scores(ev, labels, z):
    # For split stairs, test the opposite direction as the designated rival.
    # WISDM has one stairs class, so only its full decision and walk errors apply.
    y = ev.y.to_numpy()
    pred = z.argmax(1)
    take = np.isin(y, [i for i,a in enumerate(labels) if a in ('up','down','stairs')])
    cols = dict(stair_recall=pred==y, stair_to_walk=pred==labels.index('walk'))
    if 'up' in labels:
        rival = np.where(y==labels.index('up'),labels.index('down'),labels.index('up'))
        i = np.arange(len(y))
        pair = (z[i,y]>z[i,rival]) | ((z[i,y]==z[i,rival]) & (y<rival))
        cols.update(pair_win=pair,third_loss=pair & (pred!=y),stair_opposite=pred==rival)
        assert np.array_equal((pair & (pred==y))[take], (pred==y)[take])
    return pd.DataFrame(cols,index=pd.MultiIndex.from_arrays([ev.person,y]))[take]


def stair_change(a,b):
    d = a.astype(int)-b.astype(int)
    if 'third_loss' in a:
        # A switch between two errors can change third_loss without a correction.
        d['third_fix'] = (b.third_loss & a.stair_recall).astype(int)
        d['third_break'] = (a.third_loss & b.stair_recall).astype(int)
        d['third_net'] = d.third_fix-d.third_break
        d['pair_net'] = (a.stair_recall & ~b.pair_win).astype(int)-(b.stair_recall & ~a.pair_win).astype(int)
        assert (d.stair_recall==d.third_net+d.pair_net).all()
        assert (d.stair_recall==d.pair_win-d.third_loss).all()
    return 100*d.groupby(level=[0,1]).mean().groupby(level=0).mean()


def account(ev, labels, left, right, loss):
    # Replace whole true-label rows. Average marginal changes over all six orders.
    y = ev.y.to_numpy()
    stairs = np.isin(y, [i for i,a in enumerate(labels) if a in ('up','down','stairs')])
    walk = y == labels.index('walk')
    group = np.select([walk, stairs], [1,2], default=4)
    f = [score(ev, np.where(group & m, left, right), len(labels))[0] for m in range(8)]
    out = pd.DataFrame({'F1':f[7]-f[0]})
    for bit,name in [(1,'walk'),(2,'stairs'),(4,'other')]:
        out[name] = sum((f[m+bit]-f[m]) / (3 if m in (0,7-bit) else 6)
                        for m in range(8) if not m & bit)
    out['gait'] = out.walk + out.stairs
    np.testing.assert_allclose(out.gait+out.other, out.F1, atol=1e-10)
    target = labels.index('stairs' if 'stairs' in labels else 'down')
    def rate(p):
        return pd.Series(100.*(p==target)[walk]).groupby(ev.person.to_numpy()[walk]).mean()
    out['walk_to_target_pp'] = rate(left)-rate(right)
    if loss is not None:
        same = left == right
        masks = {'same_right':same & (left==y), 'same_wrong':same & (left!=y),
                 'wrong_switch':~same & (left!=y) & (right!=y),
                 'fix':~same & (left==y), 'break':~same & (right==y)}
        assert (sum(masks.values())==1).all()
        def avg(x):
            return pd.Series(x).groupby(ev.person.to_numpy()).mean()
        for name, mask in masks.items():
            out['nll_'+name] = avg(loss*mask)
        out['nll_changed'] = avg(loss*~same)
        out['nll_same'] = avg(loss*same)
        out['nll_T'] = avg(loss)
        out['wrong_switch_pct'] = avg(100.*masks['wrong_switch'])
        np.testing.assert_allclose(out.nll_same+out.nll_changed,out.nll_T,atol=1e-10)
    return out


def collect():
    temps = pd.read_csv(V/'runs/analysis/performance_review/source_temperatures.csv')
    temps = temps.set_index(['ds','h','width','arm'],verify_integrity=True)['T']
    tables = []
    events = {ds:evaluation(ds) for ds in SIZES}
    assert sum(map(len,events.values()))==34583
    for stage in ['fixed','performance']:
        selected = stage=='performance'
        root = V/'runs'/('performance/outer' if selected else 'fixed')
        truth = pd.read_csv(V/'results'/stage/'scores_person_seed.csv.gz',dtype={'budget':str})
        truth = truth.set_index(['ds','width','budget','seed','arm','person'],verify_integrity=True).sort_index()
        pairs = PAIRS + ([('Prior6','LowKD'),('Prior6','KD'),('Prior3','LowKD')] if selected else [])
        arms = sorted({a for pair in pairs for a in pair})
        for ds,ev in events.items():
            labels = LABELS[ds]
            y = ev.y.to_numpy()
            assert ev.person.nunique()==SIZES[ds]
            for width in (1,2):
                for budget in (['selected'] if selected else ['1200','2400']):
                    suffix = '' if selected else '_'+budget
                    for seed in SEEDS:
                        logits = {a:np.full((len(y),len(labels)),np.nan) for a in arms}
                        nll = {a:np.zeros(len(y)) for a in arms}
                        for h in range(4):
                            mask = ev.fold.to_numpy()==h
                            with np.load(root/f'{ds}_{h}_{seed}{suffix}_w{width}.npz') as z:
                                np.testing.assert_array_equal(z['person'], ev.person[mask])
                                np.testing.assert_array_equal(z['y'], y[mask])
                                for a in arms:
                                    l = z[a].astype(float)
                                    logits[a][mask] = l
                                    if selected:
                                        l /= temps[ds,h,width,a]
                                        nll[a][mask] = np.logaddexp.reduce(l,axis=1)-l[np.arange(len(l)),y[mask]]
                        preds = {a:z.argmax(1) for a,z in logits.items()}
                        stairs = {a:stair_scores(ev,labels,z) for a,z in logits.items()}
                        for a in arms:
                            assert np.isfinite(logits[a]).all()
                            t = truth.loc[ds,width,budget,seed,a]
                            np.testing.assert_allclose(score(ev,preds[a],len(labels))[0],t.F1,rtol=0,atol=1e-8)
                            if selected:
                                np.testing.assert_allclose(pd.Series(nll[a]).groupby(ev.person.to_numpy()).mean(),t.NLL_T,rtol=0,atol=1e-8)
                        diffs = {}
                        for a,b in pairs:
                            df = account(ev, labels, preds[a], preds[b], nll[a]-nll[b] if selected else None)
                            diffs[a+'-'+b] = df.join(stair_change(stairs[a],stairs[b]),validate='1:1')
                        diffs['interaction'] = diffs['SFixed6-Prior6']-diffs['SFixed3-Prior3']
                        for name,df in diffs.items():
                            tables.append(df.rename_axis('person').reset_index().assign(ds=ds,width=width,
                                          budget=budget,seed=seed,contrast=name))
    return pd.concat(tables,ignore_index=True)


def main():
    data = collect()
    weights = boot_weights({s:range(n) for s,n in SIZES.items()},10000)
    rows = []
    for (w,b,c),g in data.groupby(['width','budget','contrast']):
        means,draws = {},{}
        for ds,tab in g.dropna(axis=1,how='all').groupby('ds'):
            assert (tab.groupby('person').seed.nunique()==6).all() and len(tab)==6*SIZES[ds]
            person = tab.drop(columns=['width','budget','seed','contrast','ds']).groupby('person').mean()
            means[ds] = person.mean().to_numpy()
            draws[ds] = weights[ds]@person.to_numpy()
        for ds in [*SIZES,'equal3']:
            m = means[ds] if ds in SIZES else np.mean(list(means.values()),axis=0)
            bs = draws[ds] if ds in SIZES else np.mean(list(draws.values()),axis=0)
            lo,hi = np.quantile(bs,[.025,.975],axis=0)
            for key,value,l,h in zip(person.columns,m,lo,hi):
                if key in ('pair_win','third_loss','stair_opposite','third_fix','third_break','third_net','pair_net') and ds in ('WISDM','equal3'):
                    assert np.isnan(value)
                    continue
                assert np.isfinite([value,l,h]).all(), (w,b,c,ds,key,value,l,h)
                rows.append((w,b,c,ds,key,value,l,h))
    pd.DataFrame(rows,columns='width budget contrast ds metric mean lo hi'.split()).to_csv(
        OUT/'gait_gap.csv',index=False,float_format='%.9g')


if __name__=='__main__':
    main()
