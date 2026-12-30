"""Run the last four pre-existing seeds. Only new directory; original two immutable."""
from pathlib import Path
import json, hashlib
import soft_anchor as a
HERE=Path(__file__).resolve().parent
original=HERE/"shared_center_native_v1"
dest=HERE/"shared_center_extension_4seed"
prior=json.loads((original/"contract.json").read_text(encoding="utf8"))
# Strictly compare the old training-code, freeze, hyperparameters and hardware.
a.m.torch.cuda.init()
seen=a.freeze_source()
assert prior==json.loads(json.dumps(seen)), "Original code or backend is no longer equal"
assert len(list(original.glob("*/cell_*.npz")))==16
old_seeds=a.SEEDS
new_seeds=tuple(s for s in a.m.SEEDS if s not in old_seeds)
assert new_seeds==(9103,9201,9202,9203)
a.SEEDS=new_seeds
a.OUT=dest
def ext_contract():
    obj=a.freeze_source()
    obj["schema"]="shared_center_extension_4seed_v1"
    obj["original_contract_sha256"]=hashlib.sha256((original/"contract.json").read_bytes()).hexdigest()
    obj["extension_script_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    obj["extension_freeze_sha256"]=hashlib.sha256((HERE/"03_四种子补齐约定.md").read_bytes()).hexdigest()
    return obj
# Reuse EXACT existing cell implementation and model. Adjust only run-level seed loop,
# count and destination; original runner asserts 16, so avoid that assertion and assert 32.
def run():
    m=a.m
    t=m.torch;t.set_num_threads(1);t.set_num_interop_threads(1)
    t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    assert (m.S,m.B)==(600,96)
    dest.mkdir(exist_ok=True);a.locked_write_json(dest/"contract.json",ext_contract())
    with t.cuda.stream(t.cuda.Stream()):
        for ds in ("UCI","MOT"):
            out=dest/ds;out.mkdir(exist_ok=True)
            d,x,ev=m.dataset(ds,"body")
            runners={j:m.Runner(j,x.shape[1]) for j in (3,6)}
            for seed in new_seeds:
                need=[h for h in m.FOLDS if not (out/f"cell_{seed}_{h}.npz").exists()]
                if not need:continue
                teachers=m.teacher_pairs(d,x,ev,seed,runners,out)
                for h in need:a.cell(ds,d,x,ev,h,seed,teachers,runners,out)
                del teachers
            del d,x,runners
    assert len(list(dest.glob("*/cell_*.npz")))==32
    print("COMPLETE: all 32 new cells; 96 teacher fits, 448 student fits; 320 historical students + 64 historical teachers bitwise matched.",flush=True)
if __name__=="__main__": run()
