"""Read-only rerun of the signal audit (no imported/executed cloud code).

Usage: from the research repository, python -B path/to/audit.py --zip PATH.
Outputs JSON to stdout; --out may specify an output JSON (new file only).
Local source signal preparation is reused from vetted repository scripts,
without running their top-level code. All evaluations use source folds 1/2/3.
"""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import argparse
import ast
import hashlib
import json
import platform
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[5]
ROOT = REPO / 'studies/kd_joint_20261220'
V = ROOT / 'validation_20261229'
DATA = REPO / 'data'
PREP = V / 'parallel_20261230/algorithm_pilot/paired_prepare.py'
BIO = V / 'gait_explanation_20261230/biomechanics_probe/probe.py'
FOLDS = ROOT / 'mechanism_20261222/projection/boundary/matched/folds.csv'
TRAIN = ROOT / 'independent_20261222/results/train.csv'
RAW = DATA / 'AICOS-HAR_24304932_leg.zip'
CLOUD_DEFAULT = Path.home() / 'Downloads/HAR_Gait_23d3fcea.zip'
BOOT_N = 100000


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''):h.update(data)
    return h.hexdigest()


def vetted_source_functions(src, names):
    """Select only the necessary definitions/constants, not top-level actions."""
    for nd in ast.parse(src.read_text(encoding='utf-8-sig')).body:
        matched = (isinstance(nd,ast.FunctionDef) and nd.name in names) or (
            isinstance(nd,ast.Assign) and isinstance(nd.targets[0],ast.Name) and nd.targets[0].id in names)
        if matched:
            exec(compile(ast.Module(body=[nd],type_ignores=[]),str(src),'exec'),globals())


def odd(x):
    x = np.asarray(x,dtype=np.float64)
    u=np.linalg.norm(x[:,1:-1],axis=-1)
    v=np.linalg.norm(x[:,2:]-x[:,:-2],axis=-1)
    u-=u.mean(1)[:,None];v-=v.mean(1)[:,None]
    ret=[]
    for l in [1,2,4,8]:
        for a in (u,v):
            d=a[:,l:]-a[:,:-l]
            ret.append(np.sum(d**3,axis=1)/np.maximum(np.sum(np.abs(d)**3,axis=1),1e-25))
        ret.append(np.sum(u[:,:-l]*v[:,l:]-v[:,:-l]*u[:,l:],axis=1)/np.maximum(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1),1e-25))
    return np.stack(ret,axis=1)


def ba(y,p):
    return 50*((p[y]>=.5).mean()+(p[~y]<.5).mean())


def summarize(x):
    rng=np.random.default_rng(511402)
    x=x.dropna()
    ix=rng.integers(len(x),size=(BOOT_N,len(x)))
    lo,hi=np.quantile(x.to_numpy()[ix].mean(1),[.025,.975])
    return dict(n=len(x),mean=float(x.mean()),lo=float(lo),hi=float(hi),positive=int((x>1e-12).sum()),negative=int((x< -1e-12).sum()))


def main(zpath):
    p={}
    with ZipFile(zpath) as z:
        x=pd.read_csv(z.open('gait/probe_predictions.csv.gz'),compression='gzip')
        ref=pd.read_csv(z.open('gait/probe_person.csv')).set_index(['ds','pair','person'])
        err=[]; err_auc=[]; rows=[]
        cols=['AD','AG','ADO','AGO','AD_abs','AD_sq','ADO_G']
        for (ds,pair,person),g in x.groupby(['ds','pair','person']):
            y=g.act.eq(pair.split('-')[1]).to_numpy()
            b={};a={}
            for col in cols:
                tt=g[col].to_numpy()
                b[col]=ba(y,tt);a[col]=100*roc_auc_score(y,tt)
                err.append(abs(b[col]-ref.loc[(ds,pair,person),col]))
                err_auc.append(abs(a[col]-ref.loc[(ds,pair,person),col+'_auc']))
            rows.append(dict(ds=ds,pair=pair,person=int(person),gain=b['ADO']-b['AD'],original=b['AG']-b['AD'],
                augmented=b['AGO']-b['ADO'],interaction=(b['AGO']-b['ADO'])-(b['AG']-b['AD']),
                nested=b['ADO_G']-b['ADO'],signed=b['ADO']-b['AD_abs'],signed_auc=a['ADO']-a['AD_abs']))
        q=pd.DataFrame(rows)
        pp=[]
        for (ds,pair),g in q.groupby(['ds','pair']):
            pp.append(dict(ds=ds,pair=pair,measures={k:summarize(g[k]) for k in ['gain','original','augmented','interaction','nested','signed','signed_auc']}))
        p['saved_probe_recalculation']=dict(rows=len(x),people_action_pairs=len(q),BA_max_abs_error=max(err),AUC_max_abs_error=max(err_auc),summary=pp)
        assert len(q)==177 and max(err)<1e-6 and max(err_auc)<1e-6

        v=pd.read_csv(z.open('gait/aicos_predictions.csv.gz'),compression='gzip')
        ar=pd.read_csv(z.open('gait/aicos_per_device.csv')).set_index(['scenario','person','device'])
        er=[];obs=[]
        for (sc,person,dv),g in v.groupby(['scenario','person','device']):
            y=g.y.eq(3).to_numpy()
            b={}
            for col in ['AD','AG','ADO','AGO','ADabs','joint','ADreverse','AOmiddle']:
                b[col]=ba(y,g[col].to_numpy());er.append(abs(b[col]-ar.loc[(sc,person,dv),col]))
            obs.append(dict(sc=sc,person=int(person),gain=b['ADO']-b['AD'],interaction=(b['AGO']-b['ADO'])-(b['AG']-b['AD']),
                augmented=b['AGO']-b['ADO'],nested=b['joint']-b['ADO'],crop=b['AOmiddle']-b['AD']))
        ob=pd.DataFrame(obs).groupby(['sc','person']).mean().reset_index()
        p['saved_aicos_device_recalculation']=dict(rows=len(v),unique_windows=int(v.row.nunique()),device_labels=int(v.device.nunique()),
            person_device_scenario_count=len(obs),max_abs_BA_error=max(er),scenarios={sc:{k:summarize(g[k]) for k in ['gain','interaction','augmented','nested','crop']} for sc,g in ob.groupby('sc')})
        assert max(er)<1e-6 and v.row.nunique()==638

        # Reread local raw source dataset, no cached feature labels or held-out h0.
        vetted_source_functions(PREP,['interp','read','LABELS','FILES'])
        vetted_source_functions(BIO,['desc','coupling'])
        t,X=read('AICOS')
        assert set(t.fold)=={1,2,3}
        ix=t.y.isin([0,3]);t=t[ix].reset_index(drop=True);X=X[ix]
        assert len(t)==638
        o=odd(X[:,:,:3])
        oa=pd.read_csv(z.open('gait/AICOS_arrow.csv.gz'),compression='gzip').set_index('row').loc[t.row]
        assert np.array_equal(oa.person.to_numpy(),t.person.to_numpy())
        assert np.array_equal(oa.fold.to_numpy(),t.fold.to_numpy())
        odd_error=float(np.max(abs(o-oa[['odd'+str(j) for j in range(12)]].to_numpy())))
        reversal_error=float(np.max(abs(o+odd(X[:,::-1,:3]))))
        assert odd_error<1e-9 and reversal_error<1e-12
        y=t.y.eq(3).to_numpy()
        A,a=desc(X[:,:,:3]);G,g=desc(X[:,:,3:]);D,d=desc(np.diff(X[:,:,:3],axis=1,prepend=X[:,:1,:3]));zi=np.zeros(len(t),dtype=int)
        ad=np.c_[A,D,coupling(a,d,zi)];ag=np.c_[A,G,coupling(a,g,zi)]
        mats={'AD':ad,'AG':ag,'ADO':np.c_[ad,o],'AGO':np.c_[ag,o],
              'ADabs':np.c_[ad,abs(o)],'joint':np.c_[ad,o,G,coupling(a,g,zi)]}
        results={}
        for sc in ['base','no_device']:
            saved=v[v.scenario.eq(sc)].set_index('row').loc[t.row]
            assert np.array_equal(saved.y.to_numpy(),t.y.to_numpy())
            m=t.copy();model_stats={};fit_count=0
            for nm,xx in mats.items():
                out=np.full(len(t),np.nan)
                for h,dv in t[['fold','device']].drop_duplicates().itertuples(index=False):
                    tr=t.fold.ne(h)
                    if sc=='no_device':tr&=t.device.ne(dv)
                    te=t.fold.eq(h)&t.device.eq(dv)
                    assert set(t.loc[tr,'person']).isdisjoint(t.loc[te,'person'])
                    if sc=='no_device':assert not set(t.loc[tr,'device'])&set(t.loc[te,'device'])
                    wt=1/t[tr].groupby(['person','y']).y.transform('size').to_numpy()
                    wt*=len(wt)/wt.sum()
                    ss=StandardScaler().fit(xx[tr],sample_weight=wt)
                    lr=LogisticRegression(C=1,solver='lbfgs',max_iter=500).fit(ss.transform(xx[tr]),y[tr],sample_weight=wt)
                    out[te]=lr.predict_proba(ss.transform(xx[te]))[:,1];fit_count+=1
                assert np.isfinite(out).all()
                old=saved[nm].to_numpy()
                model_stats[nm]=dict(max_probability_abs_error=float(np.max(abs(out-old))),threshold_disagreements=int(((out>=.5)!=(old>=.5)).sum()))
                m[nm]=((out>=.5)==y)*100;m[nm+'_cloud']=((old>=.5)==y)*100
            summaries={}
            for by in [['person','y'],['person','device','y']]:
                mm=m.groupby(by).mean(numeric_only=True)
                if len(by)==3:mm=mm.groupby(['person','device']).mean()
                aa=mm.groupby('person').mean()
                ss={}
                for suffix in ['', '_cloud']:
                    def d(a,b):return aa[a+suffix]-aa[b+suffix]
                    ss['cloud' if suffix else 'local']={k:summarize(z) for k,z in [
                        ('gain',d('ADO','AD')),('original',d('AG','AD')),('augmented',d('AGO','ADO')),
                        ('interaction',d('AGO','ADO')-d('AG','AD')),('nested',d('joint','ADO')),('signed',d('ADO','ADabs'))]}
                summaries['/'.join(by)]=ss
            results[sc]=dict(models=fit_count,prediction_cells=len(t)*len(mats),model_comparison=model_stats,summaries=summaries)
        p['raw_aicos_refit']=dict(windows=len(t),people=int(t.person.nunique()),folds=sorted(map(int,t.fold.unique())),
            time_odd_max_abs_error=odd_error,time_odd_reversal_max_abs_residual=reversal_error,results=results)
    p['input_sha256']={str(x.relative_to(REPO)):sha(x) for x in [PREP,BIO,FOLDS,TRAIN,RAW]}
    p['zip_sha256']=sha(zpath)
    p['software']={'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__}
    p['bootstrap']={'seed':511402,'draws':BOOT_N,'statistical_unit':'person; descriptive within original development people, no multiple-comparison adjustment'}
    return p


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--zip',type=Path,default=CLOUD_DEFAULT)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    result=main(args.zip)
    raw=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)
    if args.out:
        with args.out.open('x',encoding='utf-8') as dst:dst.write(raw+'\n')
    print(raw)
