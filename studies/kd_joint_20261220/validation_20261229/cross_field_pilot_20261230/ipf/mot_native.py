"""Pre-score correction; ONLY MotionSense original 6-axis storage layout in worker_args.
Initial diagnostic used no new accuracy/loss. Output goes into a separate, authoritative tree.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pilot_run as pilot
from preflight import HERE,SEEDS,PAIRS,pr
CORR=HERE/'corrections'/'MOT_native_layout'
def load_fixed():
    d,raw,x0,e,q0=pilot.inputs('MOT',pr)
    # Original tc.data passes raw SIX-AXIS array returned by trials(...,with_gyro=True)
    # directly to worker_args. Do not make a C-contiguous copy first: window-RMS summation order changes.
    x=pr.torch.from_numpy(pr.vt.ce.worker_args(d.assign(**{'eval':False}),raw,{})[0])
    # Independently reconstruct original 3-axis evaluation route from restricted local trials.
    G=pr.tc.data.__globals__['inputs'].__globals__;groups,v=G['pools'].trials('MOT',d,with_gyro=False)
    pd.testing.assert_frame_equal(groups,d[groups.columns])
    v=np.ascontiguousarray(v[:,:,:3])
    np.testing.assert_array_equal(v,raw[:,:,:3])
    ix=pd.MultiIndex.from_frame(groups).get_indexer(pd.MultiIndex.from_frame(e[groups.columns]))
    assert ix.min()>=0
    query=pr.torch.from_numpy(pr.vt.ce.worker_args(e.assign(**{'eval':False}),v[ix],{})[0])
    np.testing.assert_array_equal(q0.numpy(),query.numpy())
    diff=x.numpy()-x0.numpy()
    msg=dict(source_training_windows=len(d),source_evaluation_windows=len(e),source_people=d.person.nunique(),
             raw_shape=raw.shape,raw_byte_strides=raw.strides,raw_accel_storage_equal_to_separate_native_three_axis=True,
             query_exactly_matches_native_three_axis_path=True,maxabs_training_tensor_delta=float(abs(diff).max()),
             frac_training_tensor_elements_changed=float((diff!=0).mean()),meanabs_training_tensor_delta=float(abs(diff).mean()),
             endorsed='(raw, without ascontiguousarray) -> original ce.worker_args',no_held_h0_data=True)
    return (d,raw,x,e,query),msg
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['check','fit']);p.add_argument('--execute-gpu',action='store_true')
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS),choices=SEEDS);a=p.parse_args()
    dd,msg=load_fixed();pilot.json_(CORR/'source_native_layout.json',msg)
    if a.mode=='check': print(json.dumps(msg),flush=True);return
    if not a.execute_gpu:p.error('explicit GPU flag is required')
    assert (HERE/'cpu_real.json').exists() and (HERE/'preflight.json').exists()
    code=pr.digest([HERE/f for f in ['PROTOCOL.md','pilot_run.py','design.py','source_only.py','preflight.py','mot_native.py']])
    freeze=CORR/'frozen_implementation.json'
    if freeze.exists():assert json.loads(freeze.read_text())['pilot_digest']==code
    else:pilot.json_(freeze,dict(pilot_digest=code,supersedes_all_MOT_initial_shards=True,seeds=SEEDS,reason=msg))
    # Save under a disjoint namespace, preserving all attempted first-pass files.
    pilot.HERE=CORR
    pr.base.setup()
    with pr.torch.cuda.stream(pr.torch.cuda.Stream()):
        for seed in a.seeds:
            for pair,v in PAIRS:
                pilot.run('MOT',pair,v,seed,dd,code,{})
            pr.torch.cuda.synchronize()
            print('SEALED corrected MOT',seed,flush=True)
if __name__=='__main__':main()
