"""Reconstruct UCI HAR seven-window groups from the local release; no modelling."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[2] / "journal_replay_20261212"
ARCHIVE = Path(r"D:\Work\毕业论文\data\UCI-HAR.zip")
SENSORS = ("total_acc", "body_acc", "body_gyro")
GROUPS = ("train", "test")


def reconstruct(archive, group):
    with ZipFile(archive) as outer, ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as inner:
        def read(stem):
            with inner.open(f"UCI HAR Dataset/{group}/{stem}_{group}.txt") as stream:
                return np.loadtxt(stream)
        subjects, labels = read("subject").astype(int), read("y").astype(int) - 1
        signals = {s: np.stack([read(f"Inertial Signals/{s}_{axis}") for axis in "xyz"], axis=-1)
                   for s in SENSORS}
    same = (np.diff(subjects) == 0) & (np.diff(labels) == 0)
    link = same.copy()
    for raw in signals.values():
        assert raw.shape == (len(labels), 128, 3) and np.isfinite(raw).all()
        link &= np.all(raw[:-1, 64:] == raw[1:, :64], axis=(1, 2))
    borders = np.r_[0, np.flatnonzero(~link) + 1, len(labels)]
    first = np.array([i for lo, hi in zip(borders[:-1], borders[1:]) for i in range(lo, hi - 6, 8)])
    rows = first[:, None] + np.arange(7)
    assert np.unique(rows).size == rows.size and link[rows[:, :-1]].all()
    assert (subjects[rows] == subjects[first, None]).all() and (labels[rows] == labels[first, None]).all()
    table = pd.DataFrame(dict(subject=subjects[first], label=labels[first], first_row=first, centre_row=first + 3))
    old = pd.read_csv(REFERENCE / "pro" / "results" / f"uci_{group}_panels.csv")
    pd.testing.assert_frame_equal(table.astype(np.int64), old)
    table.insert(0, "group", group)
    table.insert(1, "panel", np.arange(len(first)))
    table["chain"] = np.searchsorted(borders, first, side="right") - 1
    print(group, len(labels), "rows,", len(borders)-1, "chains,", len(first), "matching panels,",
          table.subject.nunique(), "people,", int(link.sum()), "exact links", flush=True)
    # Seven 128-point windows with a 64-point step reduce to 512 time positions.
    series = {}
    for sensor, raw in signals.items():
        full = np.concatenate((raw[rows, :64].reshape(len(rows), 448, 3), raw[rows[:, -1], 64:]), axis=1)
        for window in range(7):
            np.testing.assert_array_equal(full[:, 64*window:64*window+128], raw[first+window])
        series[sensor] = full
    return table, series


def audit(archive):
    panels, signals = zip(*(reconstruct(archive, group) for group in GROUPS))
    assert set(panels[0].subject).isdisjoint(panels[1].subject)
    table = pd.concat(panels, ignore_index=True)
    summary, supports = [], []
    affected = np.zeros(len(table), bool)
    for sensor in SENSORS:
        xyz = np.concatenate([data[sensor] for data in signals])
        # Unique by actual published xyz, with no rounding. Collapse repeats within a panel.
        _, codes = np.unique(xyz.reshape(-1, 3), axis=0, return_inverse=True)
        codes = codes.reshape(len(table), 512)
        distinct = np.unique(codes * len(table) + np.arange(len(table))[:, None])
        multiplicity = np.bincount(distinct // len(table))
        cross = multiplicity[codes] > 1
        affected |= cross.any(axis=1)
        for group in GROUPS:
            mask = (table.group == group).to_numpy()
            points = codes[mask]
            summary.append(dict(group=group, sensor=sensor, panels=len(points), positions=points.size,
                                unique_xyz=np.unique(points).size, cross_panel_xyz=np.unique(points[cross[mask]]).size,
                                panels_touching_others=int(cross[mask].any(axis=1).sum())))
            for train in (1, 5):
                if sensor == "body_gyro":
                    near = 2 if train == 1 else 4
                    pairs = [(p, op, w) for p in (0, 1) for op in (1, 0) for w in (near, 6 - near)]
                else:
                    pairs = [(0, 0, 3)]
                for parity, opposite, test in pairs:
                    step = 2 if sensor == "body_gyro" else 1
                    a = 64 * train + np.arange(parity, 128, step)
                    b = 64 * test + np.arange(parity ^ opposite, 128, step)
                    expected = np.intersect1d(a, b).size * len(points)
                    observed = np.intersect1d(points[:, a], points[:, b]).size
                    supports.append(dict(group=group, sensor=sensor, train_window=train, test_window=test,
                                         train_phase=parity, test_phase=parity ^ opposite, step=step,
                                         positions_per_side=len(a)*len(points), common_time_positions=expected,
                                         common_xyz=observed))
    table["cross_panel_xyz"] = affected
    for name, values in (("panels", table), ("panel_support", summary), ("fit_support", supports)):
        pd.DataFrame(values).to_csv(HERE / f"{name}.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    if not affected.any():
        assert all(row["common_time_positions"] == row["common_xyz"] for row in supports)
    print("Distinct panels touching another panel in any sensor:", int(affected.sum()))


if __name__ == "__main__":
    audit(ARCHIVE)
