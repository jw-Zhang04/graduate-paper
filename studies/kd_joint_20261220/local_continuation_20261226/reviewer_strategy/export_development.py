"""Export *only* the already used body-view development arrays; no CUDA, no holdout path.
Run from anywhere. Export is private and must not be pushed to repositories."""
import argparse, ast, hashlib, io
from pathlib import Path
from zipfile import ZipFile
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
K = HERE.parent.parent
ROOT = K.parents[1]
SRC = K / "journal_20261226/matched_cnn/matched.py"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main(out):
    raw = SRC.read_text(encoding="utf-8-sig")
    node = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name=="dataset")
    # Only the reviewed development loader is evaluated; do not import CUDA machinery or the project main.
    ns = dict(np=np,pd=pd,ZipFile=ZipFile,DATA=ROOT/"data",K=K)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(SRC),"exec"), ns)
    pack = {}
    for ds in ("UCI","MOT"):
        d,x,ev=ns["dataset"](ds,"body")
        assert not d.duplicated(["row"]).any() and set(d.y)==set(range(6))
        for col in ("row","person","fold","y"):
            pack[ds+"_"+col] = d[col].to_numpy(dtype="int64")
        pack[ds+"_x"]=x
        pack[ds+"_eval"]=ev.astype("int64")
        if ds=="MOT":
            for col in ("trial","start"): pack[ds+"_"+col]=d[col].to_numpy(dtype="int64")
    if out.exists(): raise FileExistsError(out)
    with out.open("xb") as fp: np.savez_compressed(fp, **pack)
    print(sha(out),out.stat().st_size,out,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);main(p.parse_args().out)
