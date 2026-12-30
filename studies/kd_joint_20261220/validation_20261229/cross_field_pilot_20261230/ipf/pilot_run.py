"""Source-only frozen 6.8K IPF/entropy pilot. No outer score/prediction file opened."""
import argparse, gc, hashlib, json, os, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from preflight import HERE, VAL, DATA, PAIRS, SEEDS, CTRL, inputs, math, pr, stamp, anchorpath, digest
NEW=('R63','R36','E33','E36')
def json_(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.json.pending');tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8');os.replace(tmp,p)
def checked_known(y,w,known):
    for name,P in known.items():
        if P.ndim!=2 or not (np.isfinite(P).all() and (P>=0).all() and abs(P.sum(1,dtype=float)-1).max()<1.3e-7):
            raise ValueError(('invalid native probability',name))
        if abs(P[np.arange(len(y)),y]-(1-.1*(1-1/P.shape[1]))).max()>1e-7:raise ValueError(name)
    return math.generate(y,w,known)
def pool(ds,p,d,raw,x,e):
    flag=d.fold.isin(p).to_numpy()
    t=d[flag].reset_index(drop=True);six=raw[flag];train=x[flag];key=20+10*p[0]+p[1];k=t.y.nunique()
    v=({1,2,3}-set(p)).pop();held=e[e.fold==v].reset_index(drop=True)
    assert not {0,v}&set(t.fold) and set(t.person).isdisjoint(held.person)
    sub=pr.vt.partition(ds,t); feats=pr.vt.ce.train.teacher_features(six)
    extra=pr.vt.view(six,train,k,key,24800)
    owner=pr.tc.groups(t.assign(fold=sub),feats[:,:32],DATA.index(ds))['Signal']
    with ThreadPoolExecutor(4) as thread:
        jobs={(j,a):thread.submit(pr.vt.fit_tree,t,sub,feats,extra,j,a) for j in range(4) for a in (32,64)}
        trees={k:v.result() for k,v in jobs.items()}
    for j in range(4):
        assert set(t.person[sub==j]).isdisjoint(t.person[sub!=j])
        for a in (32,64): np.testing.assert_array_equal(trees[j,a].classes_,np.arange(k))
    register=pr.ROOT/'pools'/f'{ds}_T{p[0]}{p[1]}_m1.csv'
    table=pd.DataFrame(dict(person=t.person,source_fold=t.fold,teacher_sub=sub)).drop_duplicates()
    pd.testing.assert_frame_equal(table.reset_index(drop=True),pd.read_csv(register))
    return t,six,train,key,sub,owner,trees,held

def design_targets(t,six,sub,owner,trees,key,s,full):
    e=pr.mech.score_stream(t,sub,trees,six,key,s,full)
    ix=full[1][0].cpu().numpy()
    pairs=[('LS',.1),('Prior3',.1),('Prior6',.1)]
    native=pr.obj.generalized_targets(t,ix,e,owner,pairs)
    known={'LS10':native['LS',.1],'Prior3':native['Prior3',.1],'Prior6':native['Prior6',.1]}
    f,w,one,_=pr.obj.rows(t,ix,e[6]); y=f.y.to_numpy()
    assert abs(w.reshape(-1,96).sum(1)-1).max()<1e-12 and (w>0).all()
    new,pi,mat,diag=checked_known(y,w,known)
    ls=((1-.1)*one+.1/len(pi)).astype('f');np.testing.assert_array_equal(ls,known['LS10'])
    return dict(e=e,ix=ix,y=y,w=w,known=known,new=new,pi=pi,mat=mat,diag=diag)
def cpu_real():
    pr.torch.set_num_threads(1); ds='AICOS';pair=(1,2);s=24101
    d,raw,x,ev,query=inputs(ds,pr);t,six,train,key,sub,owner,trees,held=pool(ds,pair,d,raw,x,ev)
    k=t.y.nunique();n=max(24,(len(t)+95)//96)
    b,vv,states=pr.vt.replay_inputs(train,key,s,n,k);net=pr.vt.Student('motion',k)
    full=net,(b,vv,None,None),states[0];spec=design_targets(t,six,sub,owner,trees,key,s,full)
    # Compare to the audited exact cloud adapter on a real, source-only training presentation stream.
    adapter=VAL/'cloud_20261230'/'code';sys.path.insert(0,str(adapter))
    from transfer import cross_prior
    q,diag=cross_prior(spec['y'],spec['w'],spec['known']['Prior3'],spec['known']['Prior6'])
    for name in NEW:
        if (name in q)!=(name in spec['new']):raise AssertionError(('cloud/method feasibility disagrees',name))
    # Independent implementation can differ at last rounding bit; canonical endpoints stay native.
    err={n:float(abs(q[n]-spec['new'][n]).max()) for n in NEW if n in q}
    assert err and max(err.values())<2e-8
    info={'status':'pass','ds':ds,'pair':pair,'seed':s,'batches_for_CPU_check_only':n,'outforms':list(err),'pi':spec['pi'].tolist(),
          'cloud_max_target_abs_error':err,'native_q33_q66_max_reround_diff':{j:spec['diag'][j]['anchor_reround_max'] for j in ('R33','R66')},
          'cloud_hashes':{f:digest(adapter/f) for f in ('factors.py','transfer.py','entropy_math.py')}}
    json_(HERE/'cpu_real.json',info);print(json.dumps(info),flush=True)

def run(ds,p,v,s,DD,code,settings):
    d,raw,x,ev,query=DD;name=f'{ds}_T{p[0]}{p[1]}_V{v}_s{s}'
    path=HERE/'shards'/(name+'.npz'); receipt=HERE/'shards'/(name+'.json')
    if path.exists() and receipt.exists():
        rr=json.loads(receipt.read_text(encoding='utf-8'))
        if rr['runner_digest']!=code or rr['file_sha256']!=digest(path): raise RuntimeError('Existing shard differs from frozen code/file')
        return
    t0=time.monotonic()
    t,six,train,key,sub,owner,trees,held=pool(ds,p,d,raw,x,ev)
    k=t.y.nunique(); full=pr.tc.streams(train,key,s,1200,k);sched=pr.schedule(full,1200)
    spec=design_targets(t,six,sub,owner,trees,key,s,full); del full
    # Stable unique query ID within each native original evaluation table (no access to held-h0 y).
    # Source-filtered row number is also sufficient paired with the full recording/time fields in the ledger.
    mask=ev.fold.eq(v).to_numpy(); ixev=np.flatnonzero(mask)
    Q=query[mask].cuda()
    source_rows=t.person.unique();val_rows=held.person.unique()
    assert not set(source_rows)&set(val_rows)
    hist={};hist_hash={}
    for arm,(a,val) in CTRL.items():
        sel=anchorpath(ds,p,v,s,arm)
        with np.load(sel,allow_pickle=False) as f:
            hist[arm]=pr.check_file(f,stamp(ds),ds,p,v,1,s,1,1200,a,val,held,k).copy()
        hist_hash[arm]=digest(sel)
    # As the stage3 stamp includes the README and has subsequently changed, replay a full P6 fit every lane.
    # Also re-fit all anchors if the raw logits differ by even a single bit. No outcome is used to select an arm.
    objectives={**spec['new'],'Prior6':spec['known']['Prior6']}
    z=pr.tc.solve(train,t,Q,key,s,1200,objectives,presentations=sched,width=1,criterion=pr.base.soft_ce)[1]
    replay=float(abs(z['Prior6']-hist['Prior6']).max()); bit=np.array_equal(z['Prior6'],hist['Prior6'])
    reuse={a:True for a in CTRL};reuse['Prior6']=False
    if not bit:
        print('anchor mismatch -> refitting three remaining controls',name,replay,flush=True)
        new_ctrl=pr.obj.solve_cases(train,t,Q,key,s,1200,1,sched,spec['e'],owner,
                                    {a:CTRL[a] for a in CTRL if a!='Prior6'})
        z.update(new_ctrl);reuse=dict.fromkeys(CTRL,False)
    for a in CTRL:
        if a not in z:z[a]=hist[a]
    np.testing.assert_equal(set(z),set(spec['new'])|set(CTRL))
    assert all(arr.shape==(len(held),k) and np.isfinite(arr).all() for arr in z.values())
    # table, arrays, audit: predictions first, commit JSON last, no metric computed during fitting
    tid=np.asarray(t.person.unique()).tolist()
    meta=dict(ds=ds,pair=p,v=v,seed=s,scope='h=0 excluded, source nested lane only',presentations=1200*96,
              train_people=tid,held_people=val_rows.tolist(),prior6_replay_absmax=replay,prior6_replay_bitwise=bool(bit),
              hist_file_sha256=hist_hash,controls_reused=reuse,new_arms=list(spec['new']),
              missing={a:spec['diag'].get(a) for a in NEW if a not in spec['new']},math=spec['diag'],
              pi=spec['pi'].tolist(),naive_window_pi=(np.bincount(t.y)/len(t)).tolist(),source_tables=['R33','R36','R63','R66'],
              schedule_ids_sha256=hashlib.sha256(spec['ix'].tobytes()).hexdigest(),runner_digest=code,
              teacher_recipe='m1; frozen stage1 outer-h0; additionally cross-fitted within each source training pair',
              torch=str(pr.torch.__version__),cuda=pr.torch.version.cuda,gpu=pr.torch.cuda.get_device_name(),seconds=round(time.monotonic()-t0,3))
    path.parent.mkdir(parents=True,exist_ok=True)
    pr.atomic_npz(path,ds=ds,pair=p,v=v,seed=s,person=held.person.to_numpy(),y=held.y.to_numpy(),window_index=ixev,**z)
    targetpath=HERE/'designs'/(name+'.npz');pr.atomic_npz(targetpath,pi=spec['pi'],**spec['mat'])
    meta['file_sha256']=digest(path);meta['design_sha256']=digest(targetpath)
    json_(receipt,meta);print('COMMIT',name,'arms',','.join(spec['new']),'prior6 exact',bit,'maxerr',replay,'seconds',meta['seconds'],flush=True)

def execute(args):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    pre=json.loads((HERE/'preflight.json').read_text(encoding='utf-8'));cpu=json.loads((HERE/'cpu_real.json').read_text(encoding='utf-8'))
    assert pre['historical_anchors']==96 and cpu['status']=='pass'
    code=pr.digest([HERE/f for f in ['PROTOCOL.md','pilot_run.py','design.py','source_only.py','preflight.py']])
    settings={'pilot_digest':code,'original_stamp_matches':pre['registered_code_same'],'torch':str(pr.torch.__version__),'native_code_hash':pr.code_id(),'seeds':SEEDS}
    old=HERE/'frozen_implementation.json'
    if old.exists():
        assert json.loads(old.read_text())['pilot_digest']==code
    else:json_(old,settings)
    pr.base.setup()
    with pr.torch.cuda.stream(pr.torch.cuda.Stream()):
        for s in args.seeds:
            assert s in SEEDS
            for ds in args.datasets:
                DD=inputs(ds,pr);print('loaded source-only',ds,s,flush=True)
                for p,v in PAIRS:
                    run(ds,p,v,s,DD,code,settings);gc.collect()
                del DD
            pr.torch.cuda.synchronize()
            print('SEALED SEED',s,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['cpu-real','fit']);p.add_argument('--execute-gpu',action='store_true')
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS))
    p.add_argument('--datasets',nargs='+',choices=DATA,default=list(DATA));args=p.parse_args()
    if args.mode=='cpu-real':cpu_real()
    elif args.execute_gpu:execute(args)
    else:p.error('Requires explicit --execute-gpu')
