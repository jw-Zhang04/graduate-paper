"""Refit the HDJ and within-person/action shuffle timing probes from frozen weights.

Shares the research CNN, pooling and deterministic runtime with training; independently
constructs the source-only standardized ridge via augmented least squares (not fitted outputs).
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from rival_metrics import LABELS, vt, features, torch, base

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'runs'/HERE.name
TIME = SOURCE.parent/'prior_time_20270102'


def standardize(a, keep, weights):
    a = np.asarray(a, dtype=np.float64)
    m = np.average(a[keep],axis=0,weights=weights)
    sd = np.sqrt(np.average((a[keep]-m)**2,axis=0,weights=weights))
    return (a-m)/np.where(sd>1e-8,sd,1.)


@torch.inference_mode()
def main():
    base.setup()
    max_err, replay_err, checked, records = 0.,0.,0,[]
    for ds in ('MOT','WISDM','AICOS'):
        meta = pd.read_csv(TIME/f'{ds}_d.csv.gz')
        ev = pd.read_csv(TIME/f'{ds}_ev.csv.gz')
        names = LABELS[ds]
        actions = [names.index(n) for n in ('walk','up','down','stairs') if n in names]
        with np.load(TIME/f'{ds}_data.npz') as data:
            x = torch.as_tensor(data['x'],device='cuda')
            test = torch.as_tensor(data['query'],device='cuda')
            J = data['J']
        for path in sorted(SOURCE.glob(ds+'_*.pt')):
            _,h,s = path.stem.split('_')
            h,s=int(h),int(s)
            tr = meta.fold.to_numpy()!=h
            evfold=ev.fold.to_numpy()==h
            assert set(meta.loc[tr,'person']).isdisjoint(meta.loc[~tr,'person'])
            size=meta.loc[tr].groupby(['person','y']).y.transform('size').to_numpy()
            w=(1./size);w/=w.sum()
            j=standardize(J,tr,w)
            truth=pd.read_csv(SOURCE/(path.stem+'_people.csv')).set_index(['person','method'])
            weights = torch.load(path,map_location='cpu',weights_only=True)
            net = vt.Student('motion',len(names))
            net.aux = torch.nn.Linear(64,5)
            net.cuda().eval()
            for tag in ('HDJ','HDPerm'):
                net.load_state_dict(weights[tag])
                logits=torch.cat([net.head(features(net,b,'both')) for b in test[evfold].split(512)]).cpu().numpy()
                with np.load(path.with_suffix('.npz')) as src:
                    old=src[tag]
                np.testing.assert_allclose(logits,old,atol=2e-5,rtol=1e-5)
                np.testing.assert_array_equal(logits.argmax(1),old.argmax(1))
                replay_err=max(replay_err,float(np.max(np.abs(logits-old))))
                z=standardize(torch.cat([features(net,b,'both') for b in x.split(512)]).cpu().numpy(),tr,w)
                design=np.vstack((z[tr]*np.sqrt(w[:,None]),np.sqrt(.05)*np.eye(z.shape[1])))
                target=np.vstack((j[tr]*np.sqrt(w[:,None]),np.zeros((z.shape[1],j.shape[1]))))
                pred=z@np.linalg.lstsq(design,target,rcond=None)[0]
                for p,part in meta.loc[~tr].groupby('person'):
                    error,var=0.,0.
                    for c in actions:
                        ix=part.index[part.y==c]
                        a=j[ix]; b=pred[ix]; a=a-a.mean(0);b=b-b.mean(0)
                        error+=np.mean((a-b)**2);var+=np.mean(a**2)
                    q=100*(1-error/var);max_err=max(max_err,abs(q-truth.loc[(p,tag),'within']))
                    records.append((ds,p,s,tag,q))
                checked+=1
    assert checked==112 and max_err < 2e-4
    frame=pd.DataFrame(records,columns=['ds','person','seed','method','q']).pivot(
        index=['ds','person','seed'],columns='method',values='q')
    delta=(frame.HDJ-frame.HDPerm).groupby(['ds','person']).mean()
    means=delta.groupby('ds').mean().to_dict()
    summary=dict(frozen_model_replays=checked,participant_seed_model_rows=len(records),
                 replayed_logit_max_abs_error=replay_err,refit_Q2_max_abs_error=max_err,
                 Q2_difference_by_dataset=means,MW_equal_dataset_Q2=(means['MOT']+means['WISDM'])/2)
    (HERE/'probe_audit.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
