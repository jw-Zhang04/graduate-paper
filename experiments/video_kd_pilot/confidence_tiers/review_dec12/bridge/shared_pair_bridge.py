"""Post-hoc identity and material-group decomposition of two binary ranking metrics.

Run from the repository root with python PATH/shared_pair_bridge.py --repo . --out DIR
Inputs are archived predictions, with no model fitting or threshold selection.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

def credit(a, b):
    return (a[:,None] > b).astype(float) + .5*(a[:,None] == b)

def ratio(a, b):
    return np.divide(a, b, out=np.full(b.shape, np.nan), where=b>0)

def compute(x, z, y, ids, w, common=None):
    # Positive signed scores are class 1 and zero is class 0.
    old, new = z>0, x>0
    if common is None:
        common = old == new
    assert np.all(old[common] == new[common])
    good = common & (old==y)
    bad = common & (old!=y)
    pos, neg = y==1, y==0
    k=w.shape[1]
    def counts(mask):
        return w @ np.bincount(ids[mask], minlength=k)
    def pair_sum(a,b,change):
        ii=ids[a,None]*k + ids[b]
        matrix=np.bincount(ii.ravel(),weights=change.ravel(),minlength=k*k).reshape(k,k)
        return ((w @ matrix)*w).sum(axis=1)
    total=counts(pos)*counts(neg)
    n_shared=counts(good)*counts(bad)
    out={}
    numer, denom={},{}
    for l, c, e in [('TN_FN',0,0),('TP_FP',1,1),('TN_FP',0,1),('TP_FN',1,0)]:
        a=good & (old==c)
        b=bad & (old==e)
        change=credit(abs(x[a]),abs(x[b]))-credit(abs(z[a]),abs(z[b]))
        numer[l]=pair_sum(a,b,change)
        denom[l]=counts(a)*counts(b)
        out['confidence_contrib_'+l]=ratio(numer[l],n_shared)
        out['confidence_share_'+l]=ratio(denom[l],n_shared)
        out['confidence_conditional_'+l]=ratio(numer[l],denom[l])
        if c==e:
            out['auc_contrib_'+l]=numer[l]/total
    assert np.array_equal(sum(denom.values()),n_shared)
    n_same=numer['TN_FN']+numer['TP_FP']
    d_same=denom['TN_FN']+denom['TP_FP']
    n_cross=numer['TN_FP']+numer['TP_FN']
    out['confidence_delta']=ratio(n_same+n_cross,n_shared)
    out['confidence_contrib_same_prediction']=ratio(n_same,n_shared)
    out['confidence_contrib_different_prediction']=ratio(n_cross,n_shared)
    out['confidence_share_same_prediction']=ratio(d_same,n_shared)
    out['confidence_share_different_prediction']=ratio(n_shared-d_same,n_shared)
    out['confidence_conditional_same_prediction']=ratio(n_same,d_same)
    out['confidence_conditional_different_prediction']=ratio(n_cross,n_shared-d_same)
    out['auc_common_contrib']=n_same/total
    m=credit(x[pos],x[neg])-credit(z[pos],z[neg])
    mask=common[pos,None] & common[neg]
    out['auc_delta']=pair_sum(pos,neg,m)/total
    out['auc_other_contrib']=pair_sum(pos,neg,m*(~mask))/total
    np.testing.assert_allclose(out['auc_common_contrib']+out['auc_other_contrib'],out['auc_delta'],atol=1e-13)
    np.testing.assert_allclose(out['auc_delta'][0],roc_auc_score(y,x)-roc_auc_score(y,z),atol=1e-13)
    np.testing.assert_allclose(out['confidence_delta'][0],roc_auc_score(good[common],abs(x[common]))-roc_auc_score(good[common],abs(z[common])),atol=1e-13)
    audit=dict(common_correct=int(good.sum()),common_wrong=int(bad.sum()),auc_pairs=int(total[0]),confidence_pairs=int(n_shared[0]),
               **{l+'_pairs':int(d[0]) for l,d in denom.items()},**{l+'_net_pair_credit':float(d[0]) for l,d in numer.items()})
    return out,audit

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', default=Path('.'), type=Path)
    ap.add_argument('--out',default=Path(__file__).resolve().parent/'results',type=Path)
    ap.add_argument('--draws',default=2000,type=int)
    args=ap.parse_args()
    root=args.repo.resolve()/'experiments/video_kd_pilot/confidence_tiers'
    args.out.mkdir(exist_ok=True,parents=True)
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(root))
    from analyze import MAPS, bootstrap_weights
    arch=pd.read_csv(root/'predictions.csv.gz')
    data=pd.concat([arch]+[pd.read_csv(root/target/'predictions.csv.gz').assign(source='rlvs_dev') for target in ('mean_target','student_order')],ignore_index=True)
    assert np.array_equal(data.p>.5,data.margin>0)
    baseline=pd.read_csv(root/'transfer/shared_intervals.csv').set_index(['source','current','reference'])
    baseline_auc=pd.read_csv(root/'analysis/intervals.csv').query("metric=='auc'").set_index(['source','current','reference'])
    diagnostic=pd.read_csv(root/'mean_target/statistics/decision_decomposition.csv').set_index('metric')
    results, details, simultaneous=[],[],[]
    for source, rows in data.groupby('source'):
        groups,weights=bootstrap_weights(source,rows,args.draws)
        specs=[('kd','shuffle'),('kd','tier'),('tier','shuffle'),('kd','ce')]
        if source=='rlvs_dev': specs += [('kd','mean'),('kd','rank')]
        by_contrast={}
        for (fold,seed),part in rows.groupby(['fold','seed']):
            wide=part.pivot(index=['clip','group','label'],columns='method',values='margin')
            assert wide.notna().all().all()
            y=wide.index.get_level_values('label').to_numpy()
            groupcodes=groups.get_indexer(wide.index.get_level_values('group'))
            kept,ids=np.unique(groupcodes,return_inverse=True)
            w=np.ascontiguousarray(weights[:,kept],dtype=float)
            assert min(kept)>=0
            for current, reference in specs:
                maps=MAPS if reference in ['tier','shuffle'] else [None]
                for mapping in maps:
                    a=current+str(mapping) if current=='tier' else current
                    b=reference+str(mapping) if mapping else reference
                    x=wide[a].to_numpy()
                    z=wide[b].to_numpy()
                    pools=['pairwise','all_three'] if mapping else ['pairwise']
                    for pool in pools:
                        shared=None
                        if pool=='all_three':
                            decisions=wide[['kd','shuffle'+str(mapping),'tier'+str(mapping)]].to_numpy()>0
                            shared=decisions.min(1)==decisions.max(1)
                        out,denoms=compute(x,z,y,ids,w,shared)
                        by_contrast.setdefault((current,reference,pool),[]).append(out)
                        details.append(dict(source=source,fold=fold,seed=seed,mapping=mapping,current=current,reference=reference,pool=pool,
                                            **denoms,**{m:v[0] for m,v in out.items()}))
        compact={}
        for (current,reference,pool),values in by_contrast.items():
            agg={k:np.mean([v[k] for v in values],axis=0) for k in values[0]}
            compact[current,reference,pool]=agg
            for metric,vec in agg.items():
                finite=vec[1:][np.isfinite(vec[1:])]
                lo,hi=np.quantile(finite,[.025,.975]) if len(finite) and np.isfinite(vec[0]) else (np.nan,np.nan)
                results.append(dict(source=source,current=current,reference=reference,pool=pool,metric=metric,
                                    estimate=vec[0],lo95=lo,hi95=hi,used_draws=len(finite),requested_draws=args.draws,model_pairs=len(values)))
                if pool=='pairwise' and metric=='confidence_delta' and (source,current,reference) in baseline.index:
                    ref=baseline.loc[source,current,reference]
                    np.testing.assert_allclose(vec[0],ref.delta,atol=1e-12)
                    if args.draws==2000:
                        np.testing.assert_allclose([lo,hi],[ref.lo,ref.hi],atol=1e-12)
                if pool=='pairwise' and metric=='auc_delta' and (source,current,reference) in baseline_auc.index:
                    np.testing.assert_allclose(vec[0],baseline_auc.loc[(source,current,reference),'delta'],atol=1e-12)
                if pool=='pairwise' and reference=='mean' and metric=='auc_common_contrib':
                    np.testing.assert_allclose(vec[0],diagnostic.loc['both_decisions_unchanged','delta'],atol=1e-12)
        for metric in ('auc_delta','auc_common_contrib','confidence_delta','confidence_contrib_same_prediction','confidence_contrib_different_prediction'):
            np.testing.assert_allclose(compact['kd','shuffle','all_three'][metric],
                compact['kd','tier','all_three'][metric]+compact['tier','shuffle','all_three'][metric],atol=1e-12,equal_nan=True)
        # Sensitivity: simultaneous 95% bands for the two components together,
        # plus the four disaggregated cells as a separate family. No adjustment
        # across all post-hoc endpoints, sources or comparison choices.
        for family,names in [('two_components',['same_prediction','different_prediction']),
                             ('four_cells',['TN_FN','TP_FP','TN_FP','TP_FN'])]:
            metrics=['confidence_contrib_'+name for name in names]
            x=np.stack([compact['kd','shuffle','pairwise'][metric] for metric in metrics])
            x=x[:,np.isfinite(x).all(axis=0)]
            sd=x[:,1:].std(axis=1,ddof=1)
            q=np.quantile(np.abs((x[:,1:]-x[:,:1])/sd[:,None]).max(axis=0),.95)
            for i,metric in enumerate(metrics):
                simultaneous.append(dict(source=source,current='kd',reference='shuffle',pool='pairwise',
                    family=family,metric=metric,estimate=x[i,0],simultaneous_lo95=x[i,0]-q*sd[i],
                    simultaneous_hi95=x[i,0]+q*sd[i],critical_value=q,used_draws=x.shape[1]-1))
        print('verified',source,flush=True)
    pd.DataFrame(results).to_csv(args.out/'bridge_summary.csv',index=False)
    pd.DataFrame(simultaneous).to_csv(args.out/'bridge_simultaneous.csv',index=False)
    detail=pd.DataFrame(details)
    detail.to_csv(args.out/'bridge_by_model.csv',index=False)
    metrics=[c for c in detail if c.startswith(('auc_','confidence_')) and not c.endswith('_pairs')]
    fold_summary=detail.groupby(['source','current','reference','pool','fold'])[metrics].mean()
    fold_summary.to_csv(args.out/'bridge_by_fold.csv')
    frame=pd.DataFrame(results).pivot(index=['source','current','reference','pool'],columns='metric',values='estimate')
    print((100*frame[['auc_delta','auc_common_contrib','confidence_delta','confidence_contrib_same_prediction','confidence_contrib_different_prediction','confidence_conditional_same_prediction','confidence_conditional_different_prediction']]).round(3).to_string())

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
