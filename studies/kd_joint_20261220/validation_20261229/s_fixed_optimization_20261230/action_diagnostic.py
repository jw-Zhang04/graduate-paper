"""Post-hoc action-level summaries; no additional tuning, training or model selection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
# Canonical local encoding: AICOS activity field, MOT's dws/ups/wlk/jog/std/sit,
# WISDM archived raw ABCDE phone labels. No inferred stairs direction for WISDM.
LABELS={'AICOS':('walk','run','upstairs','downstairs','sit','stand'),
        'MOT':('downstairs','upstairs','walk','run','stand','sit'),
        'WISDM':('walk','run','stairs','sit','stand')}
def main():
 sig=[];fl=[]
 for ep in sorted(D.glob('endpoints/*/COMPLETE.json')):
  ds,l1,l2,seed=ep.parent.name.split('_'); lab=np.array(LABELS[ds]);K=len(lab)
  with np.load(ep.parent/'validation_logits.npz',allow_pickle=False) as z:
   y=z['y'];pid=z['person']; yh={a:z[a].argmax(1) for a in ('Qhalf','P3','M6','S6')}; assert y.min()==0 and y.max()==K-1
   for p in np.unique(pid):
    ix=pid==p; Y=y[ix]; cm={a:np.bincount(K*Y+yp[ix],minlength=K*K).reshape(K,K) for a,yp in yh.items()}
    ref=dict(ds=ds,lane=l1+'_'+l2,seed=int(seed[1:]),person=int(p))
    for a,b in [('Qhalf','S6'),('Qhalf','M6'),('Qhalf','P3'),('S6','M6')]:
     pair=a+'-'+b; now=yh[a][ix];old=yh[b][ix]
     def ff(c):return 200*c.diagonal()/(c.sum(0)+c.sum(1))
     d=ff(cm[a])-ff(cm[b]);assert np.isfinite(d).all()
     for i,act in enumerate(lab):sig.append(dict(**ref,pair=pair,action=act,F1_change_pp=d[i],support=int((Y==i).sum())))
     # Directional errors conditioned on true walk or stairs; within-group stair mistakes do not count as walk.
     w=lab=='walk';st=np.array(['stairs' in x for x in lab])
     for key,origin,dest in [('walk_as_stairs',w,st),('stairs_as_walk',st,w)]:
      m=origin[Y];assert m.any()
      old_err=dest[old[m]];new_err=dest[now[m]];v=100*np.mean(new_err.astype(float)-old_err)
      group=dict(**ref,pair=pair,flow=key,rate_delta_pp=v,old_rate_pp=100*old_err.mean(),new_rate_pp=100*new_err.mean(),rows=m.sum())
      # An error leaving this specific path need not be repaired; similarly an entry need not damage an originally correct classification.
      leave=old_err&~new_err;enter=~old_err&new_err;oc=old[m]==Y[m];nc=now[m]==Y[m]
      for label,vec in [('exit_to_correct',leave&nc),('exit_to_other_error',leave&~nc),('entry_from_correct',enter&oc),('entry_from_other_error',enter&~oc)]:group[label+'_pp']=100*vec.mean()
      assert abs(v-group['entry_from_correct_pp']-group['entry_from_other_error_pp']+group['exit_to_correct_pp']+group['exit_to_other_error_pp'])<1e-10
      fl.append(group)
 R=D/'results_full';scope=json.loads((R/'scope.json').read_text());assert scope['complete']
 s=pd.DataFrame(sig);t=pd.DataFrame(fl); s.to_csv(R/'action_person_seed.csv.gz',index=False);t.to_csv(R/'gait_path_person_seed.csv.gz',index=False)
 def reduce(a,col,key):
  h=a.groupby(['ds','person','pair',key],as_index=False)[col].mean();o=h.groupby(['ds','pair',key],as_index=False)[col].mean();return o
 m=reduce(s,['F1_change_pp'],'action');flow=reduce(t,[x for x in t if x.endswith('_pp')],'flow')
 d= pd.read_csv(R/'paired_by_dataset.csv').set_index(['ds','pair']).F1_pp;m1=m.groupby(['ds','pair']).F1_change_pp.mean()
 np.testing.assert_allclose(m1,d.loc[m1.index],atol=1e-8,rtol=0)
 m.to_csv(R/'action_F1_by_dataset.csv',index=False,float_format='%.12g');flow.to_csv(R/'gait_path_by_dataset.csv',index=False,float_format='%.12g')
 print('ACTION_DIAGNOSTIC_OK',len(s),len(t))
if __name__=='__main__':main()
