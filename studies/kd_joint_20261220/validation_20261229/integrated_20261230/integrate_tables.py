"""Lossless provenance-preserving union of three existing Stage 5 score tables per grain.
Standard library only; no prediction files, model scores, bootstrap draws or training are recomputed.
From the validation directory: python -B integrated_20261230/integrate_tables.py [build | verify].
build refuses any existing output; --out must be a new descendant of the script directory.
"""
import argparse, csv, gzip, hashlib, io, json, math, os, tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = [9101, 9102, 9103, 9201, 9202, 9203]
LIB4 = ('AICOS', 'KU', 'MOT', 'WISDM')
STAGES = {
  'fixed': (2, 'fixed', 'ExtraTrees', 'fixed_mechanism', LIB4, 384, 4128, 112, 38267),
  'performance': (3, 'performance_review', 'ExtraTrees', 'method_specific_inner_selection', LIB4, 192, 2112, 112, 38267),
  'neural': (4, 'neural', 'paired_CNN', 'fixed_cross_teacher_check', ('KU','MOT'), 192, 2304, 42, 14393),
}
MATRIX='3c22662c1c4c862dfdb01d33cc62a5e42f4ee63f37a0de8d1168dbd4a94a721f'
PROB=('NLL','Brier','ECE10')
RANK=('F1','acc','top2')
METRIC=(*RANK,*PROB)
P3=tuple(k+'_T' for k in PROB)
# (source scientific key, row counts: fixed/performance/neural, meaning)
SPEC={
 'scores_person_seed.csv.gz':('ds fold person seed width budget arm',(28416,14784,12096),'Held-out participant, one seed, one fitted arm: metrics across the windows for that participant. No RotMean pseudo-arm.'),
 'scores_person.csv.gz':('ds fold person width budget arm',(5184,2464,2016),'Within-person six-seed means; includes derived RotMean where applicable.'),
 'levels.csv':('ds width budget arm',(232,110,144),'Within-library equal-person levels after seed averaging; All averages available library means equally.'),
 'levels_by_seed.csv':('ds seed width budget arm',(1392,660,864),'One seed: equal people within each library; All equally weights library means.'),
 'contrasts.csv':('ds width budget contrast metric',(2160,5040,2160),'Paired participant contrast: mean and 95% descriptive interval from 12,000 within-library participant resamples; training/folds/seeds fixed. Positive/negative are signs, not favorable/unfavorable counts.'),
 'contrast_by_seed.csv':('ds seed width budget contrast',(2160,3360,2160),'Paired person contrast for one seed, with equal library weights for All; no confidence limits.'),
 'pooled_confusion_F1_by_seed.csv':('ds seed width budget arm',(1392,660,864),'For one library/seed, pool confusion counts over folds and windows before macro F1; All averages library scores, not matrices.'),
 'pooled_confusion_F1_contrasts.csv':('ds width budget contrast',(360,560,360),'Difference of pooled-confusion macro F1, then averaged over seeds, and over libraries for All. Never interchangeable with paired-person macro F1.'),
 'omit_one_person.csv.gz':('omitted_ds omitted_person width budget contrast',(8064,12544,5040),'Overall contrast after omitting one named person from one library; remaining people weighted equally within library; all libraries keep equal weight. Sensitivity, not retraining.'),
 'omit_one_library.csv':('omit width budget contrast',(288,448,240),'Overall contrast after omitting the named library; remaining libraries weighted equally. Sensitivity, not retraining.'),
}
IX={
 'input_manifest.csv':('ds fold seed width budget',{'fixed':384,'performance':192,'neural':192},'Scorer-verified outer shards and digests, not copied or rehashed by this integrator.'),
 'rotations.csv':('width budget ds prior6_minus',{'fixed':120},'Stage 2 only. Prior6 minus each shift and its mean/extrema. Across-library extrema range over the native shift Cartesian product; not trained winners. Indexed in place, no second copy.'),
 'selected_source_audit.csv':('ds h width arm',{'performance':352},'Stage 3 selected strength/steps; join on ds,h=fold,width,arm. CE/Mass value 0 is a no-strength-selection sentinel.'),
 'source_temperatures.csv':('ds h width arm',{'performance':352},'Stage 3 locked inner-OOF STUDENT temperature, one per ds,h,width,arm; never the Stage 4 teacher calibration.'),
 'source_provenance.csv.gz':('ds h width arm inner_validation_fold inner_seed',{'performance':3168},'Selected source traces: nine rows for every lock. Exact aliases can share a physical file.'),
}
CONTEXT=['stage','stage_number','experiment_teacher_family','design','comparison_block','included_libraries','metric_temperature_mode']
ORIGIN=['source_file','source_data_row']
FIT=['actual_student_steps','selection_lock_value','source_student_T']
INT=set('stage_number source_data_row width people windows seed_n below_CE_count fold h seed positive negative shifts arms steps strength_n length_n inner_validation_fold inner_seed reused_fixed_arms trained_selected_arms actual_student_steps'.split())
BOOL={'below_CE','anchor_matched_now','anchor_matched_at_fit'}
FLOAT=set(METRIC+P3+('mean','lo','hi','pooled_F1','pooled_F1_delta','downside_F1_pp','value','T','selection_lock_value','source_student_T'))
FLOAT.update([k+suffix for k in PROB for suffix in ('_raw','_source_T')]+[suffix+k for k in ('mean','lo','hi') for suffix in ('raw_','source_T_')])
TEXT=set('stage ds person omitted_person omitted_ds omit budget arm contrast metric prior6_minus file sha256 neural_teacher_id neural_oof_digest neural_runner logit_key logit_sha256 experiment_teacher_family design comparison_block included_libraries metric_temperature_mode source_file'.split())
DESC={
 'stage':'Canonical audit stage (fixed / performance / neural). Do not pool stages or treat repeated people or reused models as new observations.',
 'stage_number':'Experiment stage that produced predictions, not the Stage 5 scoring pass.',
 'experiment_teacher_family':'Teacher family of the experiment, not an assertion that CE or LS used a teacher.',
 'design':'fixed_mechanism: matched widths/steps and fixed target recipe; method_specific_inner_selection: each method independently selects allowed settings on inner participants, not equal chosen steps/dose; fixed_cross_teacher_check: KU/MOT fixed schedules and strengths, no re-selection. Never average budgets or widths.',
 'comparison_block':'stage|w{width}|{budget}. Pair only within the block and same library/person/seed where applicable; All has different constituent libraries in Stage 4.',
 'included_libraries':'Libraries represented by this output row. All is equal library-weight, not all windows pooled; leave-one-library omits the indicated library.',
 'metric_temperature_mode':'Raw and source-student-T probability columns are physically separate. Rank/argmax statistics use native logits. Raw plus calibrated probability scores coexist only for Stage 3; blank = unavailable/not applicable, never zero.',
 'actual_student_steps':'Stage 2/4 fixed budget; Stage 3 shown only on participant rows that identify a unique lock. No single selected step is assigned to aggregate rows.',
 'selection_lock_value':'Verbatim stage 3 lock.value where unambiguously joinable only; CE/Mass 0.0 is a sentinel, not a zero soft-target mass. Fixed-stage recipes are specified in the linked protocols.',
 'source_student_T':'Verbatim Stage 3 selected-source temperature on single-lock person rows only; not a neural-teacher temperature. All reported classifications use native logits.',
 'source_data_row':'1-based CSV data row, excluding header, in source_file relative to the validation directory.',
 'budget':'String enum: 1200, 2400 or selected. Never parse selected as a number or say selected budgets match.',
 'person':'Opaque participant identifier within dataset (not a global person ID). Same rule for omitted_person.',
 'metric':'Verbatim scorer metric token. In contrasts, _T denotes source-calibrated; mean/lo/hi appear in exactly one scale group. Rank metrics occupy raw columns.',
 'probability_units':'NLL: nats/window; Brier: sum over native K classes; ECE10: 10 equal-width top-confidence bins on [0,1]. Lower is better. Signs of contrast counts are arithmetic.',
 'rank_units':'F1/acc/top2 absolute: %, contrasts/downside: percentage points. Per-person macro F1 uses native class set; pooled-confusion F1 is separately named and tabled.',
 'RotMean':'Virtual average of separately trained rotation scores (not an independently fitted arm and not a logits/probability mixture). A Rot4 level has no four-library aggregate, since WISDM has only three legal shifts.',
 'Delta_gyro':'(SFixed6 - Prior6) - (SFixed3 - Prior3); includes teacher changes, not an isolated physical effect.',
}

def need(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20), b''): h.update(block)
    return h.hexdigest()

def desc(p,root):
    return {'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)}

def srct(root,stage,name):
    return root/'runs'/'analysis'/STAGES[stage][1]/name

@contextmanager
def reading(p):
    f=gzip.open(p,'rt',encoding='utf-8-sig',newline='') if p.suffix=='.gz' else p.open(encoding='utf-8-sig',newline='')
    with f:
        r=csv.DictReader(f,strict=True); h=r.fieldnames
        need(h and len(set(h))==len(h),f'Nonunique or missing header: {p}')
        yield h,r

@contextmanager
def writing(p,headers):
    with p.open('xb') as fw, gzip.GzipFile(filename='',fileobj=fw,mode='wb',compresslevel=6,mtime=0) as gz, io.TextIOWrapper(gz,encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=headers,lineterminator='\n');w.writeheader();yield w

def types(cs):
    r={}
    for k in cs:
        if k in INT:r[k]='integer'
        elif k in BOOL:r[k]='boolean'
        elif k in FLOAT:r[k]='decimal/numeric (source lexeme intact)'
        elif k in TEXT:r[k]='string'
        else: raise ValueError('Unrecognized column: '+k)
    return r

def body_ok(row,h):
    need(None not in row and all(row[k] not in (None,'') for k in h),'Ragged/empty cell in frozen source')
    for k in h:
        v=row[k]
        if k in FLOAT:need(math.isfinite(float(v)),'Nonfinite source '+k)
        elif k in INT:need(str(int(v))==v,'Noncanonical source integer '+k)
        elif k in BOOL:need(v in ('True','False'),'Unexpected boolean '+k)

def lookup(root):
    def get(name):
        with reading(srct(root,'performance',name)) as (_,rr):
            rows=list(rr); by={tuple(r[k] for k in ('ds','h','width','arm')):r for r in rows}
            need(len(by)==len(rows)==352,'Invalid selection key count: '+name); return by
    locks=get('selected_source_audit.csv');temps=get('source_temperatures.csv')
    with reading(root/'runs/performance/locks.csv') as (h,rr):
        truth={tuple(r[k] for k in ('ds','h','width','arm')):r for r in rr}
        need(locks.keys()==temps.keys()==truth.keys(),'Stage 3 lock/T key mismatch')
        for k,r in truth.items():
            need(all(locks[k][c]==r[c] for c in h) and .25<=float(temps[k]['T'])<=4,'Lock/T mismatch')
    return locks,temps

def renamed(k):
    if k in PROB:return k+'_raw'
    if k in P3:return k[:-2]+'_source_T'
    return k

def probscale(name,stage,row):
    if name.startswith('pooled_confusion'): return 'argmax_raw_only'
    if name=='contrasts.csv':
        return 'source_student_T' if row['metric'] in P3 else ('argmax_or_rank_raw' if row['metric'] in RANK else 'raw_probabilities')
    return 'rank_raw_plus_raw_and_source_T_probabilities' if stage=='performance' else 'rank_raw_plus_raw_probabilities'

def allowed_header(name,stage,h):
    spec_keys=SPEC[name][0].split()
    if name=='contrasts.csv': expected=set(spec_keys+['mean','lo','hi','people','positive','negative'])
    elif name.startswith('pooled_confusion'):expected=set(spec_keys+['pooled_F1' if 'by_seed' in name else 'pooled_F1_delta'])
    else:
        extra={'scores_person_seed.csv.gz':['windows'],'scores_person.csv.gz':['windows','seed_n','below_CE','downside_F1_pp'],'levels.csv':['people','windows','seed_n','below_CE_count','downside_F1_pp']}.get(name,[])
        expected=set(spec_keys+list(METRIC)+(list(P3) if stage=='performance' else [])+extra)
    need(set(h)==expected,'Unexpected columns: '+name+' '+stage+' '+repr(set(h)^expected))
    return h

def outheader(name,headers):
    core=[]
    for h in headers:
        for k in h:
            if name=='contrasts.csv' and k in ('mean','lo','hi'): cols=['raw_'+k,'source_T_'+k]
            else:cols=[renamed(k)]
            for c in cols:
                if c not in core:core.append(c)
    # Probability metrics in explicitly separated scale blocks, counts retain native names.
    if name!='contrasts.csv':
        probcols=[p+s for s in ('_raw','_source_T') for p in PROB if p+s in core]
        core=[c for c in core if c not in probcols]+probcols
    else:
        statcols=[s+k for s in ('raw_','source_T_') for k in ('mean','lo','hi')]
        core=[c for c in core if c not in statcols]+statcols
    h=CONTEXT+core+FIT+ORIGIN
    need(len(h)==len(set(h)),'Duplicate output column '+name)
    return h

def transform(name,stage,row,i,path,lk,temps,fields):
    num,_,family,design,libs,*_=STAGES[stage]
    width,budget=row['width'],row['budget']
    need(width in ('1','2') and (budget=='selected' if stage=='performance' else budget in ('1200','2400')),'Invalid experiment condition')
    if 'ds' in row:
        ds=row['ds'];need(ds=='All' or ds in libs,'Unknown ds '+ds);included=libs if ds=='All' else (ds,)
    elif 'omit' in row:
        need(row['omit'] in libs,'Unknown omitted library');included=tuple(d for d in libs if d!=row['omit'])
    else:
        need(row['omitted_ds'] in libs,'Unknown omitted person library');included=libs
    o=dict.fromkeys(fields,'')
    o.update(stage=stage,stage_number=str(num),experiment_teacher_family=family,design=design,
             comparison_block=f'{stage}|w{width}|{budget}',included_libraries='+'.join(included),
             metric_temperature_mode=probscale(name,stage,row),source_file=path,source_data_row=str(i))
    if stage!='performance':o['actual_student_steps']=budget
    elif 'fold' in row and 'arm' in row:
        k=(row['ds'],row['fold'],width,row['arm'])
        o['actual_student_steps']=lk[k]['steps'];o['selection_lock_value']=lk[k]['value'];o['source_student_T']=temps[k]['T']
    if name=='contrasts.csv':
        need(row['metric'] in METRIC+(P3 if stage=='performance' else ()),'Invalid contrast metric')
    for k,v in row.items():
        if name=='contrasts.csv' and k in ('mean','lo','hi'): col=('source_T_' if row['metric'] in P3 else 'raw_')+k
        else:col=renamed(k)
        o[col]=v
    return o

def outname(src):
    return src.removesuffix('.gz').removesuffix('.csv')+'.csv.gz'

PIN={'fixed':'3884a274386d06bc167009055015d49dd013059d24726a4fdd50fdb5e0b6c641',
     'performance':'01c3a2ae7284dad040a04ff6c0dd3ce50827cc11a10f0cc6c13cdc1154cacf47',
     'neural':'9703569502fed9612a0632e7745a9f56b0391fad5518ef4488ce486f412c5b4f'}

def preflight(root):
    rec={'schema_version':1,'scope':'Lossless union of frozen scoring tables; no score recomputation, training or cross-stage estimator.',
      'source_path_base':'validation_20261229','output_path_base':'directory containing this manifest',
      'output_encoding':'UTF-8 CSV, LF, gzip with zero mtime; empty CSV field is not available / not applicable. Numeric source text not converted or rounded.',
      'source_row_projection':'One output row per input data row, in fixed / performance_review / neural source order. Source files and 1-based source_data_row define original row identity; using source headers plus column mapping exactly recovers every source value.',
      'mapping':{'wide':'All original fields unchanged except NLL/Brier/ECE10 -> name_raw and NLL_T/Brier_T/ECE10_T -> name_source_T. Participants are string identifiers.',
                 'contrasts':'For an input metric ending in _T, mean/lo/hi -> source_T_mean/source_T_lo/source_T_hi. Otherwise -> raw_mean/raw_lo/raw_hi. Empty scale is deliberately not computable from published cells. metric and sign counts unchanged.'},
      'columns_and_semantics':DESC,
      'boundaries':['Do not sum stage participant counts; the same 112 participants recur across tree stages, and 42 of them recur in neural. Rows, folds, seeds, shifts and windows are not independent participants.',
      'Stage 3 outer method predictions include exact reuse of fixed fits; an arm-shard count is not a new-fit count.',
      'Stage 2 NPZ lacks independent window identifiers. Agreement in person/label ordering does not exclude permuting windows within the same person and class.',
      'Source hashes authenticate these frozen scoring outputs; the integrator does not deserialize model weights, reopen outer logits, or audit temperature fitting independently.',
      'Source calibration is a student OOF evaluation transform in Stage 3 only. Distinguish it from temperatures used to form teacher training targets in the fixed neural check.',
      'The stage contrast intervals are descriptive, not multiplicity-adjusted equivalence or superiority tests. No stage-merged ranking is computed.'],
      'frozen_inputs':{},'stages':{},'tables':{},'indexed_in_place':{}}
    graph=['stage5_expected_matrix.csv','stage5_score.py','stage5_report.py','stage5_integrity.py','teacher_lock.csv','runs/performance/locks.csv','runs/performance/calibration_sources.csv']
    rec['frozen_inputs']={f:desc(root/f,root) for f in graph}
    need(rec['frozen_inputs']['stage5_expected_matrix.csv']['sha256']==MATRIX,'Matrix digest differs')
    for stage,(_,di,teacher,design,libs,sh,arms,people,wins) in STAGES.items():
        d=srct(root,stage,'audit.json');a=json.loads(d.read_text(encoding='utf-8'))
        need((a['stage'],a['shards'],a['fits'],a['people'],a['windows'],a['widths'],a['seeds'],a['source_oof_temperature'])==(stage,sh,arms,people,wins,[1,2],SEEDS,stage=='performance'),'Audit mismatch '+stage)
        need(a['matrix_sha256']==MATRIX and set(a['scorer_sha256'])==set(graph[1:4]) and all(rec['frozen_inputs'][nm]['sha256']==dig for nm,dig in a['scorer_sha256'].items()),'Scoring implementation/matrix mismatch')
        if stage!='neural':need(a['tree_lock_sha256']==rec['frozen_inputs']['teacher_lock.csv']['sha256'],'Tree recipe mismatch')
        if stage=='performance':
            need(a['source_manifest_sha256']==rec['frozen_inputs'][graph[-1]]['sha256'] and a['performance_lock_sha256']==rec['frozen_inputs'][graph[-2]]['sha256'],'Source/lock receipt mismatch')
        names=sorted(set(SPEC)|{k for k,v in IX.items() if stage in v[1]}|{'audit.json','pooled_confusion_counts.npz'})
        info={n:desc(srct(root,stage,n),root) for n in names}
        digest=hashlib.sha256(''.join(n+'\t'+info[n]['sha256']+'\n' for n in names).encode('utf-8')).hexdigest()
        need(digest==PIN[stage],'Source output snapshot changed: '+stage)
        rec['stages'][stage]={'teacher_family':teacher,'design':design,'ds':libs,'shards':sh,'arm_shards':arms,'unique_people':people,'unique_windows':wins,'source_oof_student_temperature_available':stage=='performance','audit':info['audit.json'],'pooled_counts_referenced_only':info['pooled_confusion_counts.npz'],'sorted_filename_and_digest_sha256':digest}
    return rec

def check_index(root,rec):
    for name,(keys,counts,meaning) in IX.items():
        for stage,n0 in counts.items():
            p=srct(root,stage,name);sk=keys.split();seen=set();per=Counter()
            with reading(p) as (h,rr):
                dt=types(h)
                for row in rr:
                    body_ok(row,h); k=tuple(row[c] for c in sk);need(k not in seen,'Duplicate indexed key: '+name);seen.add(k)
                    if name=='source_provenance.csv.gz':per[k[:4]]+=1
                need(len(seen)==n0,'Indexed row count mismatch: '+name)
                if per:need(len(per)==352 and set(per.values())=={9},'Incomplete source provenance')
                item={**desc(p,root),'stage':stage,'data_rows':n0,'native_primary_key':sk,'source_columns':h,'data_types':dt,'meaning':meaning}
            if name=='rotations.csv':
                published=root/'results/fixed/rotations.csv'
                if published.is_file():
                    need(sha(published)==item['sha256'],'Published rotations not identical')
                    item['existing_identical_project_view']=published.relative_to(root).as_posix()
            rec['indexed_in_place'][item['path']]=item

def plan(root,name):
    headers=[]
    for stage in STAGES:
        with reading(srct(root,stage,name)) as (h,_):headers.append(allowed_header(name,stage,h))
    oh=outheader(name,headers);return oh

def recover(k,name,out):
    if name=='contrasts.csv' and k in ('mean','lo','hi'):return out[('source_T_' if out['metric'] in P3 else 'raw_')+k]
    return out[renamed(k)]

def rows(root,name,fields,lk,tm,sources):
    sk=SPEC[name][0].split()
    for j,stage in enumerate(STAGES):
        p=srct(root,stage,name); origin=p.relative_to(root).as_posix()
        with reading(p) as (h,rr):
            allowed_header(name,stage,h); dtype=types(h); keys=set();i=0
            for i,row in enumerate(rr,1):
                body_ok(row,h); k=tuple(row[c] for c in sk);need(k not in keys,'Duplicate main key '+name+': '+repr(k));keys.add(k)
                out=transform(name,stage,row,i,origin,lk,tm,fields)
                # Explicit inverse test from output dictionaries over ALL original fields.
                need(all(recover(c,name,out)==row[c] for c in h),'Lossy projection '+origin+' row '+str(i))
                yield out
            need(len(keys)==i==SPEC[name][1][j],'Row denominator changed: '+origin)
            sources.append({**desc(p,root),'stage':stage,'data_rows':i,'source_columns':h,'source_types':dtype,'source_primary_key':sk})

def meta(root,folder,rec,lk,tm,mode):
    for name,(keys,counts,what) in SPEC.items():
        fields=plan(root,name); sources=[];out=folder/outname(name);n=0
        processed=rows(root,name,fields,lk,tm,sources)
        if mode=='build':
            with writing(out,fields) as w:
                for n,row in enumerate(processed,1):w.writerow(row)
        else:
            with reading(out) as (actual_header,rr):
                need(actual_header==fields,'Output header mismatch: '+out.name)
                for n,row in enumerate(processed,1):need(next(rr,None)==row,'Exact output/source mismatch in '+out.name+' data row '+str(n))
                need(next(rr,None) is None,'Extra output row in '+out.name)
        need(n==sum(counts),'Bad merged count: '+name)
        rec['tables'][out.name]={**desc(out,folder),'data_rows':n,'primary_key':['stage',*keys.split()],
           'row_identity_key':['source_file','source_data_row'],'data_types':types(fields),'output_columns':fields,
           'aggregation':what,'source_files':sources}

def manifest(root,d,mode):
    rec=preflight(root);check_index(root,rec);lk,tm=lookup(root)
    meta(root,d,rec,lk,tm,mode)
    rec['builder']={'file':'integrate_tables.py','sha256':sha(Path(__file__).resolve())}
    return json.dumps(rec,ensure_ascii=False,indent=2,sort_keys=False)+'\n'

def ensure_dest(d):
    need(d.is_relative_to(HERE) and d!=HERE,'Only a new output subdirectory beneath the integration script is allowed')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['build','verify'])
    ap.add_argument('--root',type=Path,default=HERE.parent,help='Existing validation root (read only)')
    ap.add_argument('--out',type=Path,default=HERE/'tables',help='Integrated output directory (strictly inside the script directory when building)')
    a=ap.parse_args();root=a.root.resolve();out=a.out.resolve()
    if a.action=='verify':
        canonical=manifest(root,out,'verify').encode('utf-8')
        need((out/'table_manifest.json').read_bytes()==canonical,'Stored table manifest or file hash differs')
        print('PASS: 10 merged table schemas, all scientific keys, every frozen input row and all stored output cell strings and SHA-256 digests.');return
    ensure_dest(out);need(not out.exists(),'Refusing to overwrite: '+str(out));need(out.parent.is_dir(),'Missing output parent')
    # Never update original tables, remove existing files, or publish a partial table set.
    work=Path(tempfile.mkdtemp(prefix='.pending-integrated-',dir=out.parent))
    built=manifest(root,work,'build').encode('utf-8')
    verified=manifest(root,work,'verify').encode('utf-8')
    need(built==verified,'Independent readback differs from table manifest')
    with (work/'table_manifest.json').open('xb') as f:f.write(built)
    need(not out.exists(),'Destination appeared during build')
    os.rename(work,out)  # Windows refuses if target exists
    print('WROTE',out,'; 10 tables incl. 55,296 subject-seed rows; all source cells verified; manifest:',sha(out/'table_manifest.json'))

if __name__=='__main__':main()
