"""Single already-cut 2 s accelerometer window to top-1, including transfer and synchronization."""
import ctypes as ct
import platform
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch

from cohorts import DS, OUT, ce, data, ku_windows, wisdm_accel
from model import predict, load

DRAWS = 512
BLOCKS = 5


class Meter:
    """Read the cumulative energy of the whole GPU, including any concurrent load."""
    def __init__(self):
        self.lib = ct.WinDLL(r"C:\Windows\System32\nvml.dll") if platform.system()=="Windows" else ct.CDLL("libnvidia-ml.so.1")
        self.handle = ct.c_void_p()
        if self.lib.nvmlInit_v2() or self.lib.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(self.handle)):
            raise RuntimeError("No NVML device 0")

    def read(self):
        value = ct.c_ulonglong()
        rc = self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle,ct.byref(value))
        if rc:
            raise RuntimeError(f"NVML energy query failed: {rc}")
        return value.value

    def close(self):
        self.lib.nvmlShutdown()


def signals(ds):
    if ds=="KU":
        d,x,_ = ku_windows(False)
    elif ds=="WISDM":
        d,x,_ = wisdm_accel.build()
    else:
        d,x,_,_ = data(ds)
        x = x[d.view=="other"]
        d = d[d.view=="other"].reset_index(drop=True)
    pd.testing.assert_frame_equal(d,pd.read_csv(OUT/ds/"evaluation.csv.gz").drop(columns="paired_row"))
    return d,torch.from_numpy(x)


@torch.inference_mode()
def check(ds,d,x):
    """Compare deployed RMS preprocessing against the paired evaluation on the whole cohort."""
    choices = pd.read_csv(OUT/ds/"choices.csv")
    for pick in choices[choices.policy!="without_E"].itertuples():
        test = x[d.fold.to_numpy()==pick.h]
        for seed in ce.SEEDS:
            folder = OUT/ds/f"fold{pick.h}_{seed}"
            net,meta = load(folder/(pick.arm+".pt"))
            assert meta["held"]==[pick.h] and meta["condition"]==pick.arm
            with np.load(folder/"scores.npz") as saved:
                old = saved[pick.arm]
            z = torch.cat([predict(net,v) for v in test.split(512)]).numpy()
            yield ds,pick.policy,pick.h,seed,pick.arm,len(test),float(abs(z-old).max()),int((z.argmax(1)!=old.argmax(1)).sum())


@torch.inference_mode()
def measure(ds,d,x,device,meter):
    # One predeclared model per menu. The same 512 test indices are used in both menus.
    choices = pd.read_csv(OUT/ds/"choices.csv")
    choices = choices[(choices.h==0)&choices.policy.isin(["baseline","teacher","mix"])]
    test = x[d.fold.to_numpy()==0]
    ix = np.random.default_rng(22122026).choice(len(test),DRAWS,replace=False)
    samples = test[ix].split(1)
    for pick in choices.itertuples():
        folder = OUT/ds/"fold0_9101"
        net,_ = load(folder/(pick.arm+".pt"))
        net.to(device)
        params = sum(p.numel() for p in net.parameters())
        size = sum(p.numel()*p.element_size() for p in net.state_dict().values())
        with np.load(folder/"scores.npz") as saved:
            old = saved[pick.arm][ix].argmax(1)

        def one(v):
            return predict(net,v.to(device)).argmax(1).item()

        for v in samples[:128]:
            one(v)
        for block in range(BLOCKS):
            times,labels = [], []
            if meter:
                start_energy = meter.read()
            for v in samples:
                start = perf_counter_ns()
                label = one(v)
                times.append((perf_counter_ns()-start)*1e-6)
                labels.append(label)
            energy = (meter.read()-start_energy)/DRAWS if meter else np.nan
            if meter:
                assert energy > 0
            yield (ds,pick.policy,pick.arm,device,block,params,size,DRAWS,
                   int((labels!=old).sum()),*np.percentile(times,[50,95]),energy)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cpu = platform.processor()
    gpu = torch.cuda.is_available()
    torch.backends.cudnn.allow_tf32 = False
    print("PyTorch",torch.__version__,cpu,torch.cuda.get_device_name(0) if gpu else "CPU only",flush=True)
    sets = {ds:signals(ds) for ds in DS}
    checks = pd.DataFrame([row for ds in DS for row in check(ds,*sets[ds])],
                          columns="ds policy h seed arm n max_logit_delta disagreements".split())
    checks.to_csv(OUT/"inference_check.csv",index=False)
    print(checks.groupby(["ds","policy"])[["n","disagreements"]].sum().to_string(),flush=True)
    rows = []
    for mode in (("cpu","cuda") if gpu else ("cpu",)):
        meter = None
        if mode=="cuda":
            try:
                meter = Meter()
                meter.read()
            except (OSError, RuntimeError) as err:
                if meter:
                    meter.close()
                meter = None
                print(err,"No GPU energy measurement",flush=True)
        try:
            for ds in DS:
                rows.extend(measure(ds,*sets[ds],mode,meter))
        finally:
            if meter:
                meter.close()
    bench = pd.DataFrame(rows,columns="ds policy arm device block params state_bytes n disagreements median_ms p95_ms gpu_mJ".split())
    bench.to_csv(OUT/"inference.csv",index=False)
    print(bench.groupby(["ds","policy","device"])[["median_ms","p95_ms","gpu_mJ"]].median().round(4).to_string())
