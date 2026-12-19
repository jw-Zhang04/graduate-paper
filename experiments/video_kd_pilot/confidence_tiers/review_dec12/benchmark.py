"""Single-thread CPU forward pass on cached development clips. Run on an idle machine."""
import json
import platform
import sys
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch

from targets import PILOT, RESULTS
sys.path.insert(0, str(PILOT))
from train import Model, DATA


def cpu_name():
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0]
    return platform.processor()


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    path = RESULTS / "kd_f0_train_bn.pt"
    model = Model(8).eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    val = pd.read_csv(PILOT / "grouped_v2/manifest.csv").query("dataset=='rlvs_full' and fold==0")
    source = np.load(DATA / "rlvs_full_rgb.npy", mmap_mode="r")
    batch = torch.from_numpy(source[val["index"].to_numpy()])
    assert batch.shape == (220, 8, 64, 64, 3) and batch.dtype == torch.uint8
    clips = batch.split(1)
    warmup, repeats = 100, 5
    for frames in clips[:warmup]:
        out = model(frames)
    assert out.shape == (1, 2) and torch.isfinite(out).all()
    times = []
    for _ in range(repeats):
        for frames in clips:
            start = perf_counter_ns()
            model(frames)
            times.append((perf_counter_ns() - start) / 1e6)
    record = dict(cpu=cpu_name(), os=platform.platform(), pytorch=str(torch.__version__),
                  checkpoint=path.name, parameters=sum(p.numel() for p in model.parameters()),
                  checkpoint_bytes=path.stat().st_size, threads=torch.get_num_threads(),
                  interop_threads=torch.get_num_interop_threads(), batch=1, precision="FP32",
                  input="uint8 RGB 8x64x64, tensor in memory", timed="model forward incl. normalization through logits",
                  excluded="file I/O, video decoding, frame sampling, resizing, tensor preparation, softmax",
                  warmup=warmup, distinct_clips=len(clips), repeats=repeats, calls=len(times),
                  median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))
    pd.DataFrame({"clip": val["clip"].tolist()*repeats, "pass": np.repeat(np.arange(1, repeats+1), len(clips)),
                  "ms": times}).to_csv(RESULTS / "cpu_latency.csv", index=False)
    (RESULTS / "cpu_latency.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(record)


if __name__ == "__main__":
    main()
