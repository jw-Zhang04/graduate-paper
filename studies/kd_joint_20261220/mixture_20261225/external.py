"""One frozen comparison on Fordham WISDM Activity Prediction v1.1 (accelerometry only)."""
from io import BytesIO
import tarfile

from signals import HERE, ROOT, pd, np, torch, Student, sys
from wisdm import SEC, signal
from mix_fit import SEEDS, ARMS, PLAN

SOURCE = ROOT.parents[1]/"data/WISDM_ar_v1.1.tar.gz"
MAP = dict(Walking=0,Jogging=1,Sitting=2,Standing=3,Upstairs=4,Downstairs=4)


def build():
    with tarfile.open(SOURCE) as archive:
        blob = archive.extractfile("WISDM_ar_v1.1/WISDM_ar_v1.1_raw.txt").read()
    # Some lines contain two semicolon-separated records or an empty trailing field.
    df = pd.read_csv(BytesIO(blob.replace(b",;",b";").replace(b";",b"\n")),
                     names=["person","activity","time","x","y","z"])
    assert set(df.activity)==set(MAP) and set(df.person)==set(range(1,37))
    audit = dict(parsed=len(df))
    valid = df.time.gt(0) & np.isfinite(df[["x","y","z"]]).all(axis=1)
    t = df[valid].drop_duplicates()
    audit.update(invalid=sum(~valid),exact_duplicates=sum(valid)-len(t))
    ambiguous = t.duplicated(["person","time"],keep=False)
    audit["ambiguous"] = sum(ambiguous)
    t = t[~ambiguous]
    gap = t.time.diff()
    split = t.person.ne(t.person.shift()) | t.activity.ne(t.activity.shift()) | ~gap.between(1,150_000_000)
    rows, waves = [], []
    count = 0
    for _, s in t.groupby(split.cumsum(),sort=False):
        time = s.time.values
        xyz = s[["x","y","z"]].values
        for start in range(time[0],time[-1]-2*SEC+1,2*SEC):
            count += 1
            x = signal(time,xyz,start)
            if x is None:
                continue
            rows.append((s.person.iat[0],s.activity.iat[0],start))
            waves.append(x)
    index = pd.DataFrame(rows,columns=["person","activity","start"])
    index["action"] = index.activity.map(MAP)
    assert not index.duplicated().any()
    data = np.stack(waves).astype("float32")
    assert data.shape==(len(index),100,3) and np.isfinite(data).all()
    audit.update(segments=sum(split),possible=count,accepted=len(index),people=index.person.nunique(),
                 complete=sum(index.groupby("person").action.nunique()==5))
    print(audit,flush=True)
    print(pd.crosstab(index.person,index.action).gt(0).sum(),flush=True)
    index.to_csv(HERE/"external_index.csv.gz",index=False)
    pd.DataFrame([audit]).to_csv(HERE/"external_audit.csv",index=False)
    x = torch.tensor(data)
    scale = x.square().mean((1,2),keepdim=True).sqrt()
    assert scale.min()>0
    return index,(x/scale).transpose(1,2).contiguous()


@torch.no_grad()
def predict(x, count):
    # No ensemble, no fitting. Each source training replica is evaluated separately.
    model = Student("motion",5).eval()
    results = {}
    for h in range(4):
        for seed in SEEDS:
            stem = HERE/"runs"/f"f{h}_{seed}"
            assert stem.with_suffix(".npz").exists()
            states = torch.load(stem.with_suffix(".pt"),map_location="cpu",weights_only=True)
            assert set(states)=={c+"_"+a for c in PLAN for a in ARMS}
            for key,state in states.items():
                model.load_state_dict(state)
                z = torch.cat([model(b) for b in x.split(512)])
                assert z.shape==(count,5) and torch.isfinite(z).all()
                results[f"{h}_{seed}_{key}"] = z.argmax(1).numpy().astype("uint8")
        print("frozen inference",h,flush=True)
    assert len(results)==360
    np.savez_compressed(HERE/"external_classes.npz",**results)


if __name__=="__main__":
    torch.set_num_threads(1)
    index,x = build()
    if "--audit" not in sys.argv:
        predict(x,len(index))
