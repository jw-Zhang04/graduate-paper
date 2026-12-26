"""MotionSense only: genuine file trial and nonoverlap falsification, never guessed UCI divisions."""
import numpy as np,pandas as pd
import audit as a
def main():
    people,_=a.getrows('MOT')
    path=a.K/'selection/results/MOT/evaluation.csv.gz'
    meta=pd.read_csv(path,usecols=['person','y','trial','start','fold','paired_row'])
    assert len(meta)==10709 and meta.paired_row.is_unique
    e=meta.set_index('paired_row'); length=100
    counts=meta.groupby(['person','y']).trial.nunique(); assert sorted(counts.unique())==[1,2]
    rows=[]; notes=[]
    for uid,rec in people.items():
        m=e.loc[rec['row']]
        assert (m.person==uid).all() and (m.fold==rec['fold']).all() and np.array_equal(m.y,rec['y'])
        gaplist=[]
        for key,ii in m.groupby(['person','y','trial']).indices.items():
            starts=np.sort(m.start.to_numpy()[ii]);gaps=np.diff(starts)
            assert len(starts)==len(np.unique(starts)) and (gaps>=length).all()
            gaplist.extend(gaps.tolist())
        repeated=m.groupby('y').trial.transform('nunique').to_numpy()>1
        for split,take in [('all',np.ones(len(m),bool)),('repeat_recordings',repeated)]:
            y=m.y.to_numpy()[take]; v=rec['v'][:,:,take,:]; trials=m.trial.to_numpy()[take]
            # File directory names have an activity component, so key by (label,trial), not trial alone.
            tx=np.c_[y,trials]; _,gidx=np.unique(tx,axis=0,return_inverse=True)
            wt=np.ones(len(y))/len(y)
            classmean=np.stack([v[:,:,y==c].mean(2) for c in np.unique(y)],axis=2)[:,:,np.searchsorted(np.unique(y),y)]
            trialmean=np.stack([v[:,:,gidx==c].mean(2) for c in np.unique(gidx)],axis=2)[:,:,gidx]
            mats={k:a.moments(z,wt,'cross') for k,z in [('within_person_activity',v-classmean),('between_trials',trialmean-classmean),('within_trial',v-trialmean)]}
            np.testing.assert_allclose(mats['within_person_activity'],mats['within_trial']+mats['between_trials'],atol=1e-12)
            for name,Q in mats.items():
                rows.append(dict(subset=split,component=name,person=uid,windows=len(y),teacher=Q[0,0],**{arm:2*Q[0,j]-Q[j,j] for j,arm in enumerate(a.ARMS,1)}))
        notes.append(dict(person=uid,windows=len(m),files=m.groupby(['y','trial']).ngroups,repeat_action_windows=int(repeated.sum()),min_start_gap=min(gaplist),max_start_gap=max(gaplist)))
    panel=pd.DataFrame(rows);result=[]
    for split,t in panel.groupby('subset'):
        orig=t.query("component=='within_person_activity'").sort_values('person').teacher.to_numpy()
        idx=np.random.default_rng(20261226).integers(24,size=(10000,24));b0=orig[idx].mean(1)
        for name,d in t.groupby('component'):
            v=d.sort_values('person')[['teacher',*a.ARMS]].to_numpy()
            assert v.shape==(24,4)
            def calc(x,base):
                den=x[...,0]
                return np.stack([den/base,*[x[...,j]/den for j in (1,2,3)],(x[...,3]-x[...,2])/den],axis=-1)
            point=calc(v.mean(0),orig.mean());ints=np.quantile(calc(v[idx].mean(1),b0),[.025,.975],axis=0)
            for j,metric in enumerate(('share_of_within','gain_s3','gain_sd','gain_s6','gain_s6_minus_sd')):
                result.append(dict(subset=split,component=name,metric=metric,value=point[j],lo=ints[0,j],hi=ints[1,j]))
    t=pd.DataFrame(result)
    a.safe_csv(panel,'trial_people.csv');a.safe_csv(pd.DataFrame(notes),'trial_nonoverlap_audit.csv');a.safe_csv(t,'trial_summary.csv')
    print(t.query("component=='within_trial'").round(4).to_string(index=False)); print('evaluation manifest SHA-256',a.read_file(path))
if __name__=='__main__':main()
