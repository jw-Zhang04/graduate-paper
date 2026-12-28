"""Static parameter and dense MAC accounting for 100-sample windows. See lightweight.md."""
from pathlib import Path
import csv
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "base_ce"))
from model import Student


def cnn(width, k):
    net = Student("motion", k, width=width).eval()
    counts = []

    def record(layer, inputs, output):
        counts.append(layer.weight.numel() * (output.shape[-1] if output.ndim == 3 else 1))

    for module in net.modules():
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            module.register_forward_hook(record)
    with torch.no_grad():
        assert net(torch.zeros(1, 3, 100)).shape == (1, k)
    return sum(p.numel() for p in net.parameters()), sum(counts)


def external(model, c, k):
    # Count the published default layers. Weight sharing reduces parameters only.
    params = mac = 0
    light = model == "LITEWAY Light"
    for i, (a, b) in enumerate([(1, 4), (4, 8)] + [(8, 8)] * 4):
        # Per-input depthwise kernel plus bias. Both stems also project the shortcut.
        n_proj = 2 if i < 2 else int(not light)
        weights = 5 * a + n_proj * a * b
        params += weights + a + (2 * b if light and i >= 2 else n_proj * b * (2 if light else 3))
        steps = ([50, 25] if light else [100, 50])[i] if i < 2 else 25
        mac += weights * steps * c
    f = 8 * c
    if light:
        params += f * (5 + 2 + 16)
        mac += 25 * f * (5 + 2 * 16)
    else:
        params += 2 * 3 * 16 * (f + 16 + 2)
        mac += 25 * 2 * 3 * 16 * (f + 16)
    params += 33 * (k + 1)
    mac += 32 * (25 + k)
    if light:
        assert (params, mac) == (439 + 184 * c + 33 * k, 14150 * c + 800 + 32 * k)
    else:
        assert (params, mac) == (2479 + 768 * c + 33 * k, 35100 * c + 39200 + 32 * k)
    return params, mac


if __name__ == "__main__":
    rows = []
    for k, folder in [(5, "WISDM"), (6, "")]:
        with (ROOT / "motion_kd/capacity/results" / folder / "models.csv").open() as stream:
            for row in csv.DictReader(stream):
                pair = cnn(float(row["factor"]), k)
                assert pair == (int(row["parameters"]), int(row["conv_head_MAC"]))
                rows.append(("CNN " + row["width"], 5, k, *pair, "local"))
        for name in ["TinierHAR", "LITEWAY Light"]:
            for c in (5, 3):
                rows.append((name, c, k, *external(name, c, k), "derived"))
    (HERE / "results").mkdir(exist_ok=True)
    with (HERE / "results/student_cost.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["model", "input_channels", "classes", "params", "MAC", "source"])
        writer.writerows(rows)
