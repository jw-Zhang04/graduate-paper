"""Compare three evaluation paths on the same saved weights and the same training-only BN views."""
import copy
import numpy as np
import pandas as pd
import torch

from source_audit import LOCAL, DATA
from regroup import OUT, read_corrected
from partitions import SEEDS, split_indices
from students import configure, Model, margin, refresh_bn, refresh_float32, predict, path_for
from collect import metrics


@torch.inference_mode()
def run():
    configure()
    d,table=read_corrected()
    rgb=np.load(DATA/"rlvs_full_rgb.npy",mmap_mode="r")
    rows=[]
    original=torch.backends.cudnn.allow_tf32,torch.backends.cuda.matmul.allow_tf32
    for f in range(4):
        tr,va=split_indices(d,table,"F",f)
        x,v=[torch.from_numpy(rgb[d["index"].to_numpy()[ix]]).cuda() for ix in (tr,va)]
        y=d.label.to_numpy()[va]
        def single(net):
            net.eval()
            return margin(torch.cat([net(b) for b in v.split(32)]))
        for stage in ("primary","strict"):
            for seed in SEEDS[:6]:
                for arm in ("ce","kd"):
                    folder=path_for(stage,"F",f,seed,arm,seed)
                    state=torch.load(folder/"states.pt",map_location="cpu",weights_only=True)[30]
                    net=Model(8).to(device="cuda",memory_format=torch.channels_last_3d)
                    net.load_state_dict(state)
                    torch.backends.cudnn.allow_tf32,torch.backends.cuda.matmul.allow_tf32=original
                    uncorrected=margin(predict(net,v))
                    refreshed=refresh_bn(copy.deepcopy(net),x)
                    base=margin(predict(refreshed,v))
                    # Switch both casting and TF32 off. First keep existing moments, then re-estimate.
                    torch.backends.cudnn.allow_tf32=False
                    torch.backends.cuda.matmul.allow_tf32=False
                    same_stats=single(refreshed)
                    strict_raw=single(net)
                    strict_stats=refresh_float32(copy.deepcopy(net),x)
                    strict=single(strict_stats)
                    with np.load(folder/"outputs.npz") as z:
                        np.testing.assert_array_equal(z["tr"],tr)
                        np.testing.assert_array_equal(z["va"],va)
                        np.testing.assert_array_equal(z["val"][-1],base if stage=="primary" else strict)
                        np.testing.assert_array_equal(z["raw"][-1],uncorrected if stage=="primary" else strict_raw)
                    paths={"bf16_raw":uncorrected,"bf16":base,"fp32_same_stats":same_stats,
                           "fp32_raw":strict_raw,"fp32":strict}
                    for case,m in paths.items():
                        scores=metrics(y,m[None,:])
                        rows.append(dict(fold=f,stage=stage,seed=seed,arm=arm,n=len(y),evaluation=case,
                            changed=int(((base>0)!=(m>0)).sum()),max_abs_margin_shift=abs(base-m).max(),
                            **{k:z[0] for k,z in scores.items()}))
            print("checked F",f,stage,flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==4*2*6*2*5
    df.to_csv(OUT/"inference_paths.csv",index=False)
    table=df.groupby(["stage","arm","evaluation"]).agg(f1=("f1","mean"),auc=("auc","mean"),
        nll=("nll","mean"),changed=("changed","sum"),n=("n","sum"))
    table.to_csv(OUT/"inference_path_means.csv")
    print(table.round(5).to_string())


if __name__=="__main__":
    run()
