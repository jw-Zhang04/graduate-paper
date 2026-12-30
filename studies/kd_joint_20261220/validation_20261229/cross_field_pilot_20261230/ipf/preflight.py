from pathlib import Path
import sys, json, hashlib, os
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent; VAL=HERE.parent.parent
sys.path.insert(0,str(VAL.parent))
from validation_20261229 import perf3_run as pr
from source_only import inputs
import importlib.util
# Historical sys.path contains an unrelated module named design; import the pilot under a unique name.
spec=importlib.util.spec_from_file_location('ipf_math',HERE/'design.py')
math=importlib.util.module_from_spec(spec);spec.loader.exec_module(math)
DATA=('AICOS','KU','MOT','WISDM'); PAIRS=(((1,2),3),((1,3),2),((2,3),1))
SEEDS=(24101,24102);CTRL={'LS10':('LS',.1),'Prior3':('Prior3',.1),'Prior6':('Prior6',.1),'LowKD10':('LowKD',.1)}
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def anchorpath(ds,p,v,s,a):
    u,t=CTRL[a];return pr.inner_path(ds,p,v,1,s,1,1200,u,t)
def stamp(ds):
    c=json.loads((pr.ROOT/'contract'/f'{ds}.json').read_text())
    return c['code_sha256']+'|'+c['source_sha256']
def preflight():
    m=math.selftest(); now=pr.code_id()
    result=dict(math=m,code_id_now=now,source_loaders={},registered_code_same={},historical_anchors=0,outer_0_excluded=True)
    for ds in DATA:
        d,six,x,e,q=inputs(ds,pr);k=d.y.nunique()
        result['source_loaders'][ds]=dict(training_windows=len(d),evaluation_windows=len(e),people=d.person.nunique(),k=k)
        assert k==(5 if ds=='WISDM' else 6) and d.person.nunique()=={'AICOS':16,'KU':13,'MOT':18,'WISDM':36}[ds]
        result['registered_code_same'][ds]=stamp(ds).split('|')[0]==now
        for pair,v in PAIRS:
            t=d[d.fold.isin(pair)];e1=e[e.fold==v]
            assert set(t.person).isdisjoint(e1.person)
            for s in SEEDS:
                for a in CTRL:
                    path=anchorpath(ds,pair,v,s,a);u,w=CTRL[a]
                    with np.load(path,allow_pickle=False) as f:
                        pr.check_file(f,stamp(ds),ds,pair,v,1,s,1,1200,u,w,e1,k,read_logits=False)
                    result['historical_anchors']+=1
        print('preflight',ds,result['source_loaders'][ds],flush=True)
    (HERE/'preflight.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)
if __name__=='__main__':preflight()
