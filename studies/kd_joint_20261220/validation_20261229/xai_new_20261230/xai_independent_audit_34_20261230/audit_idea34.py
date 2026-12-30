import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import pandas as pd,numpy as np,zipfile,io,json,hashlib,sys
B=Path.cwd();D=B/'validation_20261229/xai_new_20261230/concept_frequency';N=B/'natural_boundary_20261230';S=N/'deliverable/06_static_recipient_probe/source'
C=D/'concept';CS=D/'concept_summary';F=D/'frequency';FS=D/'frequency_summary'
arms='LS10 P3 M3 S3 P6 M6 S6'.split();RIV={'MOT':[1,0,1,2,5,4],'KU':[1,0,1,2,5,4],'AICOS':[2,0,3,2,5,4],'WISDM':[2,0,0,4,3]}
stack=lambda d,g:pd.concat([pd.read_csv(f) for f in sorted(d.glob(g))],ignore_index=True)
sha=lambda x:hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
a=stack(C,'*.audit.csv');w=stack(C,'*.windows.csv.gz');mt=stack(C,'*.motifs.csv.gz');cv=stack(C,'*_coverage.csv.gz')
key=['ds','h','seed','arm','person','y'];kw=key+['native']
assert len(a)==168 and not a.duplicated(['ds','h','seed','arm']).any()
assert len(w)==400834 and not w.duplicated(kw).any()
assert set(w.seed)=={24101,24102} and set(w.h)=={1,2,3} and set(w.arm)==set(arms)
assert (w.groupby(['ds','native']).size()==14).all()
assert w.groupby(['ds','native'])[['h','y','person']].nunique().eq(1).all().all()
assert np.max(abs(w[['mean_abs_share','max_abs_share','bias_abs_share']].sum(1)-1))<1e-12
assert np.max(a.logit_error)<2e-4 and np.max(a.margin_error)<2e-5
# whole arithmetic motif partition, first in model-window table, then aggregate motif accounting
cols=['mean_abs_share','max_abs_share','bias_abs_share','mean_signed','max_signed','bias_signed','edge_abs','outside_abs']
dest=w.groupby(key)[cols].mean().sort_index()
mm=mt.groupby(key)[['mean_signed','max_signed','mean_abs','max_abs']].sum()
mm=mm.rename(columns={'mean_abs':'mean_abs_share','max_abs':'max_abs_share'}).sort_index()
np.testing.assert_allclose(mm,dest[mm.columns],atol=2e-12,rtol=0)
np.testing.assert_allclose(mt.groupby(key).bias_signed.mean().sort_index(),dest.bias_signed,atol=2e-12,rtol=0)
np.testing.assert_allclose(mt.groupby(key).bias_abs.mean().sort_index(),dest.bias_abs_share,atol=2e-12,rtol=0)
assert not mt.duplicated(key+['motif']).any() and mt.groupby(key).size().eq(10).all()
assert (mt.groupby(key).positions.sum().sort_index()==13*w.groupby(key).size().sort_index()).all()
modelerr=0;numid={}
for ds in RIV:
 z=zipfile.ZipFile(B/('HAR07_full.zip' if ds in ['KU','MOT'] else 'HAR17_full.zip'));p=z.namelist()[0].split('/')[0]
 tr,ev=[pd.read_csv(S/f'{ds}_{s}_source_rows.csv.gz') for s in ['train','eval']]
 X,Y=[np.load(N/f'work/static_probe/{ds}_{s}.npy',mmap_mode='r') for s in ['t','e']]
 numid[ds]={'n':len(ev),'people':ev.person.nunique()}
 for h in [1,2,3]:
  e=ev[ev.fold==h];t=tr[tr.fold!=h];assert not set(t.person)&set(e.person)
  # concept medoid origins all in training side, not in held people
  bank=pd.read_csv(C/f'{ds}_V{h}_prototypes.csv');assert len(bank)==8 and bank.train_native.isin(t.manifest_row).all()
  loc=t.set_index('manifest_row');np.testing.assert_array_equal(loc.loc[bank.train_native].person,bank.person);np.testing.assert_array_equal(loc.loc[bank.train_native].y,bank.y)
  obs=cv[(cv.ds==ds)&(cv.h==h)];assert len(obs)==len(e)
  np.testing.assert_array_equal(obs.native,e.manifest_row)
  np.testing.assert_array_equal(obs.person,e.person);np.testing.assert_array_equal(obs.y,e.y)
  lane='T'+''.join(str(i) for i in (1,2,3) if i!=h)+f'_V{h}'
  for sd in [24101,24102]:
   stem=f'{p}/endpoints/{ds}_{lane}_s{sd}'
   with np.load(io.BytesIO(z.read(stem+'/all_source_validation_logits.npz')),allow_pickle=False) as old:
    np.testing.assert_array_equal(old['native_eval_row'],e.manifest_row)
    np.testing.assert_array_equal(old['person'],e.person);np.testing.assert_array_equal(old['y'],e.y)
    for arm in arms:
     g=w[(w.ds==ds)&(w.h==h)&(w.seed==sd)&(w.arm==arm)].sort_values('native')
     ix=e.sort_values('manifest_row');ori=old[arm][e.index.get_indexer(ix.index)]
     np.testing.assert_array_equal(g.native,ix.manifest_row);np.testing.assert_array_equal(g.person,ix.person);np.testing.assert_array_equal(g.y,ix.y);np.testing.assert_array_equal(g.pred,ori.argmax(1))
     y=g.y.to_numpy();r=np.array(RIV[ds])[y];mm=ori[np.arange(len(y)),y]-ori[np.arange(len(y)),r]
     modelerr=max(modelerr,float(np.max(abs(mm-g.raw_margin))));np.testing.assert_allclose(mm,g.raw_margin,atol=2e-5,rtol=0)
     aa=a.query('ds==@ds and h==@h and seed==@sd and arm==@arm').iloc[0]
     assert aa.queries==len(e) and aa.weight_sha==hashlib.sha256(z.read(stem+'/'+arm+'.pt')).hexdigest()
     assert aa.query_sha==sha(Y[e.index]) and aa.train_sha==sha(X[t.index])
# independently repeat all normalized summary aggregation
person=dest.groupby(['ds','h','seed','arm','person']).mean();ref=pd.read_csv(CS/'per_person_seed.csv.gz').set_index(person.index.names).sort_index();np.testing.assert_allclose(person,ref[cols],atol=1e-12,rtol=0)
levels=person.groupby(['ds','arm']).mean();np.testing.assert_allclose(levels,pd.read_csv(CS/'levels.csv').set_index(levels.index.names).sort_index()[cols],rtol=0,atol=1e-12)
p=person.unstack('arm');co=pd.read_csv(CS/'contrasts_person_seed.csv.gz');vv=[]
for arm,ref in co[['arm','reference']].drop_duplicates().itertuples(index=False):
 if '-' in arm:
  u,v=arm.split('-');r,s=ref.split('-');val=p.xs(u,axis=1,level='arm')-p.xs(v,axis=1,level='arm')-p.xs(r,axis=1,level='arm')+p.xs(s,axis=1,level='arm')
 else:val=p.xs(arm,axis=1,level='arm')-p.xs(ref,axis=1,level='arm')
 orig=co[(co.arm==arm)&(co.reference==ref)].set_index(val.index.names).sort_index();np.testing.assert_allclose(val,orig[cols],atol=1e-12,rtol=0)
 vv.append(val.assign(arm=arm,reference=ref).reset_index())
re=pd.concat(vv).groupby(['ds','arm','reference'])[cols].mean();rr=pd.read_csv(CS/'contrasts_by_library.csv').set_index(re.index.names).sort_index();np.testing.assert_allclose(re,rr[cols],atol=1e-12,rtol=0)
r=re.reset_index();r=r[r.ds!='KU'].groupby(['arm','reference'])[cols].mean();rr=pd.read_csv(CS/'contrasts_main3_equal.csv').set_index(r.index.names).sort_index();np.testing.assert_allclose(r,rr[cols],atol=1e-12,rtol=0)
m=mt[mt.motif<8].copy();m['support']=m.windows_with_motif>0;m['opposite']=(m.min_signed<-1e-6)&(m.max_supported_signed>1e-6)
g=m.groupby(['ds','arm'])[['support','opposite']].sum();g['rate']=g.opposite/g.support
op=pd.read_csv(CS/'motif_opposite_sign.csv').set_index(['ds','arm']).sort_index();np.testing.assert_allclose(g,op,atol=1e-12,rtol=0)
wits=pd.read_csv(CS/'counterexample_witnesses.csv');keys=key+['motif']
for x in wits.itertuples():
 row=m.loc[(m[keys]==np.asarray([getattr(x,k) for k in keys],dtype=object)).all(axis=1)].iloc[0]
 assert row.min_native==x.min_native and row.max_native==x.max_native and row.min_signed<-1e-6 and row.max_supported_signed>1e-6 and row.min_native!=row.max_native
 ix=w[(w.ds==x.ds)&(w.h==x.h)&(w.seed==x.seed)&(w.arm==x.arm)&(w.person==x.person)&(w.y==x.y)]
 assert {x.min_native,x.max_native}.issubset(set(ix.native))
covered=cv.groupby(['ds','h','person','y'])[['coverage','half_agreement','prototype_distance']].mean().groupby(['ds','h','person']).mean().groupby('ds').mean()
np.testing.assert_allclose(covered,pd.read_csv(CS/'coverage_by_library.csv').set_index('ds').sort_index(),atol=1e-12,rtol=0)
# frequency raw identity + exact score rankings; physical reference manifest
f=stack(F,'MOT_*.csv.gz');fa=stack(F,'*.audit.csv');fr=stack(F,'*_reference.csv')
assert len(f)==24192 and len(fa)==42 and len(fr)==432 and fr.native.is_unique
assert not f.duplicated(['h','seed','arm','native','band']).any() and f.groupby(['h','seed','arm','native']).size().eq(4).all()
assert set(f.band)==set(range(4)) and fr.reference_id_type.eq('paired_train_row').all()
oldzip=zipfile.ZipFile(B/'HAR_20261230_七小时研究_新增数据与复算统一交接.zip')
idx=pd.read_csv(io.BytesIO(oldzip.read('03_teacher_xai/MOT_source_index.csv.gz')),compression='gzip')
raw=np.load(N/'work/teacher_xai/MOT_source.npy',mmap_mode='r')
ch=json.loads(oldzip.read('03_teacher_xai/MOT_source_check.json'));assert sha(raw.transpose(0,2,1))==ch['physical_float32_contiguous_sha256']
qref={}
for h in (1,2,3):
 lane='T'+''.join(str(i) for i in (1,2,3) if i!=h)+f'_V{h}'
 path='09_student_xai/frozen_queries.csv' if h==3 else f'16_student_xai_remaining/cells/MOT_{lane}_s24101/frozen_queries.csv'
 qr=pd.read_csv(io.BytesIO(oldzip.read(path))).sort_values('native_eval_row')
 ff=fr[fr.h==h].sort_values('native')
 assert len(qr)==144;np.testing.assert_array_equal(qr.native_eval_row,ff.native);np.testing.assert_array_equal(qr.R1_paired_row,ff.ref1);np.testing.assert_array_equal(qr.R2_paired_row,ff.ref2)
 for pref in ['', 'R1_','R2_']:
  s=idx.iloc[qr[pref+'raw_index']]
  np.testing.assert_array_equal(s.train_row,qr[pref+'paired_row']);np.testing.assert_array_equal(s.person,qr.person);np.testing.assert_array_equal(s.y,qr.y);np.testing.assert_array_equal(s.record.astype(int),qr.record);np.testing.assert_array_equal(s.start,qr[pref+'start'])
 assert ((qr.start-qr.R1_start>=100)&(qr.R1_start-qr.R2_start>=100)).all()
 qref[h]=qr
# verify dose and all-4 gates on each actual referenced band; closure flags and quadrature preserved
fg=f.groupby(['h','seed','arm','person','y','native'])
assert fg[['ig_closed','eligible','all_empirical_gates','quadrature','completeness_error']].nunique().eq(1).all().all()
assert set(f.quadrature).issubset({32,128,256}) and f.loc[~f.ig_closed,'quadrature'].eq(256).all()
assert (fg.empirical_gate.all()==fg.all_empirical_gates.first()).all()
assert fg.ig_closed.first().sum()==6016 and fg.eligible.first().sum()==6048 and fr.all_bands_in_empirical_envelope.sum()==307
test=f.merge(fr,on=['ds','h','person','y','native'],validate='many_to_one')
assert np.max(abs(test.dose_x-test.dose_y))<1e-6 and (test.eligible_x==test.eligible_y).all() and (test.all_empirical_gates==test.all_bands_in_empirical_envelope).all()
# independently verify completeness tolerance through stored query endpoint plus direct reference forward ONLY; no IG re-run
sys.path.insert(0,str(D));from np_student import read_state, forward
zp=zipfile.ZipFile(B/'HAR07_full.zip');pre=zp.namelist()[0].split('/')[0]
closure_err=0.;near_boundary=0
for h,qr in qref.items():
 lane='T'+''.join(str(i) for i in (1,2,3) if i!=h)+f'_V{h}'
 r1=np.asarray(raw[qr.R1_raw_index,:3,:],dtype='float32');r1=r1/np.sqrt(np.mean(r1*r1,axis=(1,2),keepdims=True));y=qr.y.to_numpy();rv=np.array(RIV['MOT'])[y];ridx=np.arange(len(qr))
 for sd in (24101,24102):
  s=f'{pre}/endpoints/MOT_{lane}_s{sd}'
  with np.load(io.BytesIO(zp.read(s+'/all_source_validation_logits.npz')),allow_pickle=False) as ep:
   idxmap=pd.Index(ep['native_eval_row']).get_indexer(qr.native_eval_row)
   for arm in arms:
    state=read_state(zp.read(s+'/'+arm+'.pt'))['state_dict'];refout=forward(r1,state)[1];qout=ep[arm][idxmap];delta=qout[ridx,y]-qout[ridx,rv]-refout[ridx,y]+refout[ridx,rv]
    vv=f[(f.h==h)&(f.seed==sd)&(f.arm==arm)].pivot(index='native',columns='band',values='ig').sort_index();orig=f[(f.h==h)&(f.seed==sd)&(f.arm==arm)&(f.band==0)].sort_values('native')
    error=abs(vv.sum(1).to_numpy()-delta);closure_err=max(closure_err,float(max(abs(error-orig.completeness_error))))
    tol=np.maximum(.02,.05*abs(delta));flags=error<=tol;near_boundary+=int((abs(error-tol)<1e-5).sum())
    assert np.array_equal(flags,orig.ig_closed),(h,sd,arm)
assert closure_err<1e-5
# independent ranking metrics. explicit scipy rankdata tie-aware row-wise
from scipy.stats import rankdata
keys=['ds','h','seed','arm','person','y','native'];v=f.pivot(index=keys,columns='band',values=['ig','margin_drop','scale_only_drop','unrenormalized_drop','eligible','ig_closed','all_empirical_gates'])
I=v.ig.to_numpy();Ddrop=v.margin_drop.to_numpy();i=np.argmax(I,axis=1);ix=np.arange(len(i))
q=v.index.to_frame(index=False);q['selected_minus_uniform']=Ddrop[ix,i]-Ddrop.mean(1);q['correct_top']=i==Ddrop.argmax(1);q['selected_scale_only_drop']=v.scale_only_drop.to_numpy()[ix,i];q['selected_unrenorm_drop']=v.unrenormalized_drop.to_numpy()[ix,i];q['ig_closed']=v.ig_closed[0].to_numpy();q['eligible']=v.eligible[0].to_numpy();q['envelope']=v.all_empirical_gates[0].to_numpy()
x=rankdata(I,axis=1);y=rankdata(Ddrop,axis=1);x-=x.mean(1,keepdims=True);y-=y.mean(1,keepdims=True)
q['spearman']=(x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1))
q['selected_negative']=q.selected_minus_uniform<0;q['normalized_selected_gain']=q.selected_minus_uniform/np.maximum(abs(Ddrop).sum(1),1e-12);q['actual_top_tie']=(Ddrop==Ddrop.max(1,keepdims=True)).sum(1)>1;q['ig_top_tie']=(I==I.max(1,keepdims=True)).sum(1)>1
q=q.set_index(keys).sort_index();orig=pd.read_csv(FS/'query_faithfulness.csv.gz').set_index(keys).sort_index();assert q.index.equals(orig.index)
np.testing.assert_allclose(q.astype(float),orig[q.columns].astype(float),atol=1e-12,rtol=0,equal_nan=True)
metric=list(q.columns);m=q.reset_index()
metrics=['selected_minus_uniform','normalized_selected_gain','actual_top_tie','ig_top_tie','correct_top','selected_scale_only_drop','selected_unrenorm_drop','spearman','selected_negative','ig_closed','eligible','envelope']
ps=[]
for nm,data in [('all_eligible',m[m.eligible]),('closed_eligible',m[m.eligible&m.ig_closed]),('closed_eligible_all_envelope',m[m.eligible&m.ig_closed&m.envelope])]:
 v=data.groupby(['ds','h','seed','arm','person','y'])[metrics].mean().groupby(['ds','h','seed','arm','person']).mean().reset_index();v['scope']=nm;ps.append(v)
p=pd.concat(ps).set_index(['ds','h','seed','arm','person','scope']).sort_index();op=pd.read_csv(FS/'person_seed.csv.gz').set_index(p.index.names).sort_index();np.testing.assert_allclose(p[metrics].astype(float),op[metrics].astype(float),atol=1e-12,rtol=0,equal_nan=True)
group=m.groupby(['h','seed','person','y','native'])[['eligible','ig_closed','envelope']].transform('all');den={}
for nm,mask in [('all7_closed_eligible',group.eligible&group.ig_closed),('all7_closed_eligible_envelope',group.eligible&group.ig_closed&group.envelope)]:
  data=m[mask];den[nm]=int(len(data)/7)
  p=data.groupby(['ds','h','seed','person','y','arm'])[metrics].mean().groupby(['ds','h','seed','person','arm']).mean().unstack('arm')
  other=pd.read_csv(FS/'paired_contrast_person_seed.csv.gz').query('scope==@nm')
  for u,v in other[['arm','reference']].drop_duplicates().itertuples(index=False):
   val=p.xs(u,axis=1,level='arm')-p.xs(v,axis=1,level='arm');r=other.query('arm==@u and reference==@v').set_index(val.index.names).sort_index();np.testing.assert_allclose(val[metrics].astype(float),r[metrics].astype(float),atol=1e-12,rtol=0,equal_nan=True)
print(json.dumps(dict(concept_windows=len(w),concept_models=len(a),concept_motif_rows=len(mt),concept_opposite_rate_range=[float(g.rate.min()),float(g.rate.max())],concept_sign_witnesses=len(wits),source_counts=numid,concept_replay_saved_max=float(a.logit_error.max()),concept_margin_identity_saved_max=float(a.margin_error.max()),independent_concept_original_margin_maxerr=modelerr,frequency_model_windows=len(q),frequency_models=len(fa),frequency_distinct_queries=len(fr),frequency_closed=int(q.ig_closed.sum()),frequency_eligible=int(q.eligible.sum()),frequency_allband_envelope_queries=int(fr.all_bands_in_empirical_envelope.sum()),independent_closure_error_max=closure_err,near_threshold_count=near_boundary,paired_common_query_seed_counts=den,frequency_fd_max=float(fa.gradient_fd_median_abs_error.max()),frequency_dose_error_max=float(fa.max_dose_difference.max())),indent=2))
