"""Read fixed checkpoints after training. No selection or tuning on target data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
OUT=Path(__file__).resolve().parent
M=OUT.parent
sys.path[:0]=[str(M),str(M/"placement_test"),str(M/"harth")]
from mix_score import np,pd,PAIRS,read
from paired_inputs import windows
import external
from signals import Student,torch
import pamap

def external_data(archive):
    # The prior Fordham reader writes two audit tables; redirect them for this read-only replay.
    original=external.HERE
    try:
        with TemporaryDirectory() as folder:
            external.HERE=Path(folder)
            ford,fx=external.build()
    finally:
        external.HERE=original
    pd.testing.assert_frame_equal(ford,pd.read_csv(M/"external_index.csv.gz"))
    with ZipFile(archive) as z:
        ha,hx=windows(z)
    pa,px=pamap.windows()
    pd.testing.assert_frame_equal(pa.astype("int64"),pd.read_csv(M/"placement_test/index.csv.gz"))
    data=[("Fordham","phone",ford,fx)]
    for ds,t,arr,sites in [("HARTH",ha,hx.reshape(len(hx),100,2,3).transpose(2,0,1,3),["back","thigh"]),
                            ("PAMAP2",pa,px,pamap.SITES)]:
        for site,x in zip(sites,arr):
            x=torch.tensor(x.transpose(0,2,1).copy())
            x=x/x.square().mean((1,2),keepdim=True).sqrt()
            data.append((ds,site,t,x))
    return data


def measure(records,ds,site,t,votes,h,s):
    sel=t.groupby("person").action.transform("nunique").eq(5).to_numpy()
    y=t.action.values[sel]
    g,people=pd.factorize(t.person.values[sel],sort=True)
    for arm,pred in votes.items():
        cm=np.bincount(g*25+5*y+pred[sel],minlength=len(people)*25).reshape(-1,5,5)
        assert (cm.sum(2)>0).all()
        row={"source":ds,"site":site,"person":people,"h":h,"seed":s,"arm":arm}
        for metric,a in [("F1",cm),("uniform",cm/cm.sum(2,keepdims=True))]:
            row[metric]=(200*a.diagonal(axis1=1,axis2=2)/(a.sum(1)+a.sum(2))).mean(1)
        records.append(pd.DataFrame(row))


@torch.inference_mode()
def evaluate(archive):
    torch.set_num_threads(1)
    test=read("evaluation")
    model=Student("motion",5).eval()
    data=external_data(archive)
    rows,diag,outputs=[],[],{}
    arms=["CE","LS10","P3","P6"]
    with np.load(M/"external_classes.npz") as fd,np.load(M/"harth/gates.npz") as ha, \
         np.load(M/"placement_test/classes.npz") as pa:
        for h,s in PAIRS:
            stem=f"f{h}_{s}"
            run=OUT/"runs"/stem
            diag.append(pd.read_csv(run.with_suffix(".csv")))
            with np.load(run.with_suffix(".npz")) as sh,np.load(M/"runs"/(stem+".npz")) as old:
                np.testing.assert_array_equal(sh["index"],old["index"])
                t=test.iloc[sh["index"]].reset_index(drop=True)
                votes={a:old["equal_"+a].argmax(1) for a in arms}
                votes["shuffle"]=sh["shuffle"].argmax(1)
                for d,ix in t.groupby("ds").indices.items():
                    measure(rows,d,"source",t.iloc[ix],{k:v[ix] for k,v in votes.items()},h,s)
            model.load_state_dict(torch.load(run.with_suffix(".pt"),map_location="cpu",weights_only=True))
            for j,(ds,site,t,x) in enumerate(data):
                p=torch.cat([model(b) for b in x.split(1024)])
                assert p.shape==(len(t),5) and torch.isfinite(p).all()
                v={"shuffle":p.argmax(1).numpy().astype("uint8")}
                outputs[f"{stem}_{site}"]=v["shuffle"]
                for a in arms:
                    if ds=="Fordham":
                        v[a]=fd[f"{h}_{s}_equal_{a}"]
                    elif ds=="HARTH":
                        c=ha[stem+"_equal_"+a][j-1]
                        v[a]=np.where(c>=5,0,c%5)
                    else:
                        v[a]=pa[stem+"_equal_"+a][j-3]
                measure(rows,ds,site,t,v,h,s)
    np.savez_compressed(OUT/"external_shuffle.npz",**outputs)
    diagnostics=pd.concat(diag,ignore_index=True)
    diagnostics.to_csv(OUT/"pairs_audit.csv",index=False)
    print(diagnostics.groupby(["ds","arm"])[["teacher","energy","unchanged_pct","mean_err"]].mean())
    records=pd.concat(rows,ignore_index=True)
    records.to_csv(OUT/"pair_people.csv.gz",index=False)
    return records


def summarize(records):
    out=[]
    for metric in ["F1","uniform"]:
        group=records.pivot(index=["source","site","person","h","seed"],columns="arm",values=metric)
        assert not group.isna().any().any()
        by=group.groupby(level=["source","person","h","seed"]).mean()
        for ds,t in list(by.groupby(level=0))+[(d+"_"+s,g) for (d,s),g in group.groupby(level=[0,1]) if d in ["HARTH","PAMAP2"]]:
            diff=t.P6-t.shuffle
            people=diff.groupby(level="person").mean()
            out.append(dict(metric=metric,source=ds,**t.mean(),paired=diff.mean(),vs_P3=(t.P6-t.P3).mean(),
                            vs_LS10=(t.P6-t.LS10).mean(),n=len(people),better=(people>1e-9).sum(),
                            positive_folds=(diff.groupby(level="h").mean()>1e-9).sum(),
                            positive_seeds=(diff.groupby(level="seed").mean()>1e-9).sum()))
    result=pd.DataFrame(out)
    a=result.query("metric=='F1'").set_index("source")
    old=pd.read_csv(M/"target_shift/scenarios.csv").query("metric=='person' and action=='observed'").set_index("source")
    names=["KU","MOT","WISDM","AICOS","Fordham","HARTH"]
    cols=["P6","LS10","CE","P3"]
    np.testing.assert_allclose(a.loc[names,cols],old.loc[names,cols],rtol=0,atol=1e-7)
    assert a.loc["PAMAP2","n"]==4
    result.to_csv(OUT/"pair_scores.csv",index=False)
    print(a.round(4).to_string())


if __name__=="__main__":
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/"Downloads/HAR_Mixture_Audit_addce464.zip"
    summarize(evaluate(path))
