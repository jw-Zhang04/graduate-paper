"""Audit saved logits without training. Also test separation versus decision bias.

Run with Python, numpy, pandas and scipy. No scores, IDs or raw records are exported.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / 'runs'
SOURCE = RUNS / HERE.name
TIME = RUNS / 'prior_time_20270102'
GROUPS = {'MOT': ('MOT',), 'WISDM': ('WISDM',), 'AICOS': ('AICOS',), 'MW': ('MOT','WISDM')}
# (walk, rival): MotionSense and AICOS have separate downstairs; WISDM combines stairs.
PAIR = {'MOT': (2,0), 'AICOS': (0,3), 'WISDM': (0,2)}
CONTRASTS = ('H-P6', 'H-ShuffleH', 'D-P6', 'D-Diffuse', 'HD-P6', 'P6J-P6',
             'P6J-P6Perm','DJ-P6J','HDJ-P6','HDJ-P6J','HDJ-HDPerm','DJ-D')
LABELS = {'MOT': 6, 'AICOS': 6, 'WISDM': 5}
KEY = ['ds','seed','person']
BASE_SEEDS = (9101,9201)
MAIN_SEEDS = (9101,9102,9103,9201,9202,9203)


def balanced_auc(y, score, walk, rival):
    keep = (y==walk) | (y==rival)
    w = y[keep]==walk
    n = w.sum()
    ranks = rankdata(score[keep], method='average')
    return 100*(ranks[w].sum()-n*(n+1)/2)/(n*(len(w)-n))


def run():
    rows, transitions, q2, checked = [], [], [], 0
    maxima = {'F1': 0., 'NLL': 0.}
    files = sorted(SOURCE.glob('*.npz'))
    expected = {f'{ds}_{fold}_{s}' for ds in LABELS for fold in range(4)
                for s in (BASE_SEEDS if ds=='AICOS' else MAIN_SEEDS)}
    assert {f.stem for f in files}==expected
    for f in files:
        ds,fold,seed = f.stem.split('_')
        fold,seed,k = int(fold),int(seed),LABELS[ds]
        walk,rival = PAIR[ds]
        ctrl = f.stem if seed in BASE_SEEDS else f.stem+'_controls'
        origj = f.stem if seed in BASE_SEEDS else f.stem+'_more'
        with np.load(f) as current, np.load(TIME/(ctrl+'.npz')) as perm, np.load(
                TIME/(origj+'.npz')) as oldj, np.load(RUNS/'fixed'/(f.stem+'_1200_w1.npz')) as old:
            y, persons = current['y'], current['person']
            for other in (perm,oldj,old):
                for field in ('y','person'):
                    np.testing.assert_array_equal(current[field],other[field])
            np.testing.assert_array_equal(current['P6'],old['Prior6'])
            for method in ('P6','P6J'):
                np.testing.assert_array_equal(current[method],oldj[method])
            scores = {m:current[m] for m in current if m not in ('y','person','hard')}
            scores['P6Perm'] = perm['P6Perm']
            scores.update({m:old[m] for m in ('LS10','CE','Prior3','SFixed6')})
        assert len(scores)==16
        reference = pd.read_csv(SOURCE/(f.stem+'_people.csv')).set_index(['person','method'])
        reference = reference.sort_index()
        assert len(reference)==16*len(set(persons)) and not reference.index.has_duplicates
        guesses = {m:z.argmax(1) for m,z in scores.items()}
        for p in sorted(set(persons)):
            i = persons==p
            t = y[i]
            ns = np.bincount(t,minlength=k)
            assert ns.min()>0
            weight = 100/(k*ns[t])
            ok = {}
            for m,z in scores.items():
                assert np.isfinite(z).all()
                g = guesses[m][i]
                zz = z[i].astype('float64')
                ok[m] = g==t
                f1 = 100*np.mean([2*((g==c)&(t==c)).sum()/((g==c).sum()+ns[c]) for c in range(k)])
                nll = (logsumexp(zz,axis=1)-zz[np.arange(len(t)),t]).mean()
                ref = reference.loc[(p,m)]
                maxima['F1'] = max(maxima['F1'],abs(f1-ref.F1))
                maxima['NLL'] = max(maxima['NLL'],abs(nll-ref.NLL))
                checked+=1
                auc = balanced_auc(t,zz[:,walk]-zz[:,rival],walk,rival)
                rows.append((ds,seed,p,m,f1,nll,auc,100*np.mean(g[t==walk]==rival),
                             100*np.mean(g[t==rival]==walk)))
            for contrast in CONTRASTS:
                a,b = contrast.split('-')
                transitions.append((ds,seed,p,contrast,weight[ok[a]&~ok[b]].sum(),
                                    weight[~ok[a]&ok[b]].sum()))
            a,b='HDJ','HDPerm'
            q2.append((ds,seed,p,reference.loc[(p,a),'within']-reference.loc[(p,b),'within'],
                       reference.loc[(p,a),'F1']-reference.loc[(p,b),'F1']))
    assert checked==7616 and max(maxima.values()) < 1e-9
    df = pd.DataFrame(rows, columns=KEY+['method','F1','NLL','pair_AUC','walk_to_rival','rival_to_walk'])
    tx = pd.DataFrame(transitions,columns=KEY+['contrast','corrected','broken'])
    metric = ['F1','NLL','pair_AUC','walk_to_rival','rival_to_walk','corrected','broken']
    known = pd.read_csv(HERE/'comparisons.csv').set_index(['pair','group'])
    draws = {}
    rng = np.random.default_rng(103901)
    for ds in LABELS:
        n = df[df.ds==ds].person.nunique()
        draws[ds] = rng.multinomial(n,np.full(n,1/n),10000)/n
    diffs=[]
    for contrast in CONTRASTS:
        a,b=contrast.split('-')
        rel = (df[df.method==a].set_index(KEY).drop(columns='method')
               - df[df.method==b].set_index(KEY).drop(columns='method'))
        rel = rel.join(tx[tx.contrast==contrast].set_index(KEY)[metric[-2:]],validate='one_to_one')
        people = rel.groupby(['ds','person'])[metric].mean().sort_index()
        for group,libs in GROUPS.items():
            sub = [people.loc[ds] for ds in libs]
            avg = np.mean([x.mean().values for x in sub],axis=0)
            bs = np.mean([draws[ds]@x.values for ds,x in zip(libs,sub)],axis=0)
            lo,hi = np.quantile(bs,[.025,.975],axis=0)
            np.testing.assert_allclose(avg[:2],known.loc[(contrast,group),['F1','NLL']].to_numpy(float),atol=6e-8)
            diffs.extend([(contrast,group,m,est,l,h) for m,est,l,h in zip(metric,avg,lo,hi)])
    pd.DataFrame(diffs,columns=['contrast','group','metric','estimate','low','high']).to_csv(
        HERE/'paired_logit_audit.csv',index=False,float_format='%.7f')
    read = pd.DataFrame(q2,columns=KEY+['Q2','F1']).groupby(['ds','person']).mean()
    read=read.drop(columns='seed')
    counts={}
    for name,libs in GROUPS.items():
        s=read.loc[list(libs)]
        up=s.Q2>1e-7
        counts[name]=dict(n=len(s),Q2_up=int(up.sum()),both_up=int((up&(s.F1>1e-7)).sum()),
                          Q2_up_F1_down=int((up&(s.F1< -1e-7)).sum()))
    out=dict(archives=len(files),participant_seed_method_rows=checked,max_absolute_error=maxima,
             arms_per_case=16,distinct_participants={ds:int(df[df.ds==ds].person.nunique()) for ds in LABELS},
             readout_counts_HDJ_minus_HDPerm=counts,
             note='Readout sign counts re-aggregated from existing probe outputs; not an independent Q2 refit.')
    (HERE/'audit_summary.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    run()
