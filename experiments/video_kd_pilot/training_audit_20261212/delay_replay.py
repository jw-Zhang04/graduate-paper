"""Independent, isolated replays of completed fits whose elapsed times include long pauses."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from source_audit import LOCAL, RESULTS, DATA, development


def compare(original,replay,outputs):
    pairs = []
    for folder in (original,replay):
        pairs.append(torch.load(folder/"states.pt",map_location="cpu",weights_only=True))
    lhs,rhs = pairs
    assert lhs.keys()==rhs.keys()
    count = 0
    for epoch in lhs:
        assert lhs[epoch].keys()==rhs[epoch].keys()
        for name,tensor in lhs[epoch].items():
            assert torch.equal(tensor,rhs[epoch][name]),(original,epoch,name)
            count += 1
    with np.load(original/outputs) as a, np.load(replay/outputs) as b:
        assert set(a.files)==set(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key],b[key])
        fields = len(a.files)
    return dict(checkpoints=len(lhs),identical_tensors=count,identical_arrays=fields)


def video(folder,out):
    import students
    from regroup import OUT, read_corrected
    current = json.loads((folder/"record.json").read_text(encoding="utf-8"))
    q = current["config"]
    stage,s,f,seed,arm,order = [q[k] for k in ("stage","scheme","fold","seed","arm","order")]
    assert stage in ("drop","cross","mechanism","hybrid","primary","fixed_time","jitter")
    if s in "ABCDE":
        d,table = development(),pd.read_csv(RESULTS/"partitions.csv")
        root = RESULTS
    else:
        d,table = read_corrected()
        root = OUT
    hints = pd.read_csv(root/"hints.csv.gz",float_precision="round_trip")
    pixels = np.load(DATA/"rlvs_full_rgb.npy",mmap_mode="r")
    data = students.fold_data(d,table,hints,pixels,s,f)
    if stage in ("fixed_time","jitter"):
        frames = np.load(LOCAL/"offset_frames.npy",mmap_mode="r")
        data["offsets"] = torch.from_numpy(frames[data["tr"]]).cuda()
    original = students.STORAGE
    students.STORAGE = out
    try:
        if stage=="jitter":
            from shutil import copyfile
            dst = students.path_for("fixed_time",s,f,seed,arm,order)
            dst.mkdir(parents=True)
            copyfile(original/dst.relative_to(out)/"outputs.npz",dst/"outputs.npz")
        record = students.fit(stage,s,f,seed,arm,order,data)
        assert record["config"]==q
        result = compare(folder,students.path_for(stage,s,f,seed,arm,order),"outputs.npz")
        return dict(original_seconds=current["seconds"],replay_seconds=record["seconds"],**result)
    finally:
        students.STORAGE = original


def sensor(folder,out):
    from uci_check import read_split,split,fit,ConvHAR,predict
    from uci_replication import rotation_input
    f,method,seed = folder.name.split("_")
    f,seed = int(f),int(seed)
    design = folder.parent.name[-1]
    assert design in ("A","B") and method in ("rotate","rot20","rot80")
    x,y,people = read_split("train")
    rng = np.random.default_rng(1121212 if design=="A" else 1121221)
    ids = np.array_split(rng.permutation(np.unique(people)),5)[f]
    tr,va,tx,vx,scale = split(x,people,ids)
    q = None
    if method in ("rot20","rot80"):
        path = LOCAL/("uci" if design=="A" else "uci_B")/f"{f}_teacher_20261120"
        teacher = ConvHAR(32)
        teacher.load_state_dict(torch.load(path/"states.pt",weights_only=True)[int(method[3:])])
        q = predict(teacher,tx)
    fit(f,8,method,seed,tx,y[tr],vx,y[va],people[va],q,cache=out,augment=rotation_input(x[tr],scale,seed))
    new = out/folder.name
    for key in ("scores.csv","subjects.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(folder/key),pd.read_csv(new/key),check_exact=True)
    return compare(folder,new,"predictions.npz")


def main(kind):
    if kind=="video":
        import students
        students.configure()
        folders = [f.parent for f in sorted((LOCAL/"fits").glob("*/*/*/record.json"))
                   if json.loads(f.read_text(encoding="utf-8"))["seconds"]>90]
        assert folders, "No delayed video model records found."
        replay = video
    else:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        folders = [LOCAL/"uci_A"/"0_rotate_12002",LOCAL/"uci_A"/"2_rotate_12002",
                   LOCAL/"uci_rotated_kd_A"/"4_rot20_12001"]
        replay = sensor
    csv = RESULTS/f"delay_replay_{kind}.csv"
    checked = pd.read_csv(csv).set_index("fit").to_dict("index") if csv.exists() else {}
    for folder in folders:
        key = folder.relative_to(LOCAL).as_posix()
        if key not in checked:
            with TemporaryDirectory(dir=LOCAL,prefix="replay_") as tmp:
                checked[key] = replay(folder,Path(tmp))
            print(key,checked[key],flush=True)
            pd.DataFrame.from_dict(checked,orient="index").rename_axis("fit").to_csv(csv)
    print("replays verified",len(checked),flush=True)


if __name__=="__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("kind",choices=("video","uci"))
    main(arg.parse_args().kind)
