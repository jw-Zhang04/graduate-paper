"""Stage 5 tests on toy arrays only. Never read real experiment predictions."""
import tempfile
import json
from pathlib import Path
from unittest import TestCase, main, mock

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss

import stage5_score as sc
import stage5_integrity as iv
from stage5_report import scores, report


class ScoreChecks(TestCase):
    def test_raw_metrics_and_tie_policy(self):
        z=np.array([[8,2,3],[2,3,4],[1,4,9],[1,0,0],[0,1,9],[1,7,5]],float)
        y=np.array([0,1,2,0,1,2])
        m,cm=scores(y,z)
        from scipy.special import softmax
        p=softmax(z,axis=1)
        np.testing.assert_allclose(m["F1"],100*f1_score(y,z.argmax(1),average="macro"),rtol=0,atol=1e-12)
        self.assertAlmostEqual(m["NLL"],log_loss(y,p,labels=[0,1,2]),places=12)
        self.assertAlmostEqual(m["acc"],100*accuracy_score(y,z.argmax(1)),places=12)
        self.assertAlmostEqual(m["Brier"],np.sum((p-np.eye(3)[y])**2,axis=1).mean(),places=12)
        self.assertEqual(cm.sum(),len(y))
        # Native label roster, not observed-only: third class absent from both y and predictions.
        zn=np.array([[4.,1.,0.],[1.,4.,0.]])
        absent,_=scores(np.array([0,1]),zn)
        self.assertAlmostEqual(absent["F1"],100*f1_score([0,1],[0,1],labels=[0,1,2],average="macro",zero_division=0))
        # Ties at top-2 boundary count all tied truths; ties for top-1 use first native class.
        tied,tc=scores(np.array([2]),np.array([[3.,2.,2.]]))
        self.assertEqual(tied["top2"],100.)
        self.assertEqual(tied["acc"],0.)
        np.testing.assert_array_equal(tc[2],[1,0,0])
        # Repeated windows must not change an individual metric.
        rep,_=scores(np.repeat(y,7),np.repeat(z,7,axis=0))
        np.testing.assert_allclose(list(rep.values()),list(m.values()),atol=1e-12,rtol=0)
        np.testing.assert_allclose(list(scores(y,z+322)[0].values()),list(m.values()),rtol=0,atol=1e-12)
        equal,_=scores(np.array([0,1]),np.log([[.5,.5],[.5,.5]]))
        self.assertEqual(equal["ECE10"],0)
        self.assertAlmostEqual(equal["Brier"],.5)
        self.assertEqual(equal["top2"],100)
        bad,_=scores(np.array([0,1]),np.log([[.75,.25],[.75,.25]]))
        self.assertAlmostEqual(bad["ECE10"],.25,places=12)
        with self.assertRaises(ValueError):scores(y,z*np.nan)

    def test_inventory_and_schema_reject_partial(self):
        self.assertEqual(len(list(sc.matrix("fixed"))),384)
        self.assertEqual(len(list(sc.matrix("performance"))),192)
        self.assertEqual(len(list(sc.matrix("neural"))),192)
        with tempfile.TemporaryDirectory() as td:
            miss=list(sc.matrix("fixed",Path(td)))
            with self.assertRaisesRegex(ValueError,"384/384"):
                sc.completeness(miss)
            f=Path(td)/"file.npz";np.savez(f,x=np.ones(2));sc.completeness([("id",f)])

    def test_shard_alignment_and_rotations(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);file=root/"toy.npz"
            y=np.tile(np.arange(sc.K["KU"]),2)
            ev=pd.DataFrame(dict(person=np.repeat([1,2],6),fold=0,y=y))
            arms=(*sc.TREEARMS,"Rot1","Rot2","Rot3","Rot4")
            bank={a:np.eye(6)[y].astype("float32") for a in arms}
            np.savez(file,person=ev.person,y=y,mixed=1,**bank)
            locks=pd.DataFrame([dict(ds="KU",h=0,use_extra=1)]).set_index(["ds","h"])
            with mock.patch.object(sc,"HERE",root):
                flat,mats,proof=sc.collect("fixed",[("KU",0,9101,1,1200,file)],{"KU":ev},teacher_locks=locks)
                self.assertEqual(len(flat),2*len(arms))
                self.assertTrue(flat.F1.eq(100).all())
                self.assertTrue(all(m.sum()==len(ev) for m in mats.values()))
                self.assertEqual(proof[0]["arms"],11)
                with self.assertRaises(AssertionError):
                    sc.collect("fixed",[("KU",0,9101,1,1200,file)],{"KU":ev.iloc[::-1]},teacher_locks=locks)

    def test_balancing_interaction_leaveone_bootstrap(self):
        # Unequal subject counts and window counts; pooled and subject-macro need not coincide.
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); nboot=128; records=[]; cmaps={}
            arms=("CE","LS10","Prior3","Prior6","SFixed3","SFixed6","Rot1","Rot2")
            rng=np.random.default_rng(753)
            for di,(ds,N) in enumerate([("KU",2),("MOT",3)]):
                for person in range(N):
                    k=4; n=(1+person+3*di)*4
                    y=np.tile(np.arange(k),n//k)
                    for seed in (9101,9102):
                        for ai,arm in enumerate(arms):
                            z=rng.normal(size=(n,k))
                            # Different per-person baseline yields distinct weighting checks.
                            if ai==3:z[np.arange(n),y] += (1 if person else -1)*1.1
                            m,cm=scores(y,z)
                            records.append(dict(ds=ds,fold=person,seed=seed,width=1,budget=1200,
                                                arm=arm,person=person,windows=n,**m))
                            key=(1,1200,ds,seed,arm)
                            cmaps[key]=cmaps.get(key,np.zeros_like(cm))+cm
            table=pd.DataFrame(records)
            report(table,cmaps,root,"fixed",nboot)
            pp=table.groupby(["ds","person","arm"]).F1.mean().unstack()
            vals=pp.Prior6-pp.LS10
            e=vals.groupby(level="ds").mean().mean()
            self.assertNotAlmostEqual(e,vals.mean(),places=5)
            pair=pd.read_csv(root/"contrasts.csv").query("ds=='All' and metric=='F1'").set_index("contrast")
            self.assertAlmostEqual(pair.loc["Prior6-LS10","mean"],e,places=8)
            gyro=(pp.SFixed6-pp.Prior6)-(pp.SFixed3-pp.Prior3)
            self.assertAlmostEqual(pair.loc["Delta_gyro","mean"],gyro.groupby(level="ds").mean().mean(),places=8)
            rot=pp.Prior6-(pp.Rot1+pp.Rot2)/2
            self.assertAlmostEqual(pair.loc["Prior6-RotMean","mean"],rot.groupby(level="ds").mean().mean(),places=8)
            rr=pd.read_csv(root/"rotations.csv").query("ds=='All'").set_index("prior6_minus")
            self.assertAlmostEqual(rr.loc["RotMean","F1"],rot.groupby(level="ds").mean().mean(),places=8)
            all_lib=[(pp.Prior6-pp.Rot1).groupby(level="ds").mean(),(pp.Prior6-pp.Rot2).groupby(level="ds").mean()]
            self.assertAlmostEqual(rr.loc["min_native_offset_product","F1"],pd.concat(all_lib,axis=1).min(1).mean(),places=8)
            self.assertEqual(rr.loc["RotMean","shifts"],4)
            loo=pd.read_csv(root/"omit_one_person.csv.gz").query("contrast=='Prior6-LS10'")
            for row in loo.itertuples():
                self.assertAlmostEqual(row.F1,vals.drop((row.omitted_ds,row.omitted_person)).groupby(level="ds").mean().mean(),places=8)
            ll=pd.read_csv(root/"omit_one_library.csv").query("contrast=='Prior6-LS10'")
            for row in ll.itertuples():
                self.assertAlmostEqual(row.F1,vals[vals.index.get_level_values("ds")!=row.omit].mean(),places=8)
            level=pd.read_csv(root/"levels.csv").query("ds=='All' and arm=='Prior6'").iloc[0]
            self.assertEqual(level.below_CE_count,int((pp.Prior6<pp.CE-1e-9).sum()))
            self.assertAlmostEqual(level.downside_F1_pp,(pp.CE-pp.Prior6).clip(lower=0).groupby(level="ds").mean().mean(),places=8)
            pooled=pd.read_csv(root/"pooled_confusion_F1_by_seed.csv").query("ds=='KU' and arm=='Prior6' and seed==9101").iloc[0]
            cm=cmaps[1,1200,"KU",9101,"Prior6"]
            manual=(200*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
            self.assertAlmostEqual(pooled.pooled_F1,manual,places=8)
            self.assertGreaterEqual(pair.loc["Prior6-LS10","hi"],pair.loc["Prior6-LS10","lo"])
            # Reproduce stratified person bootstrap, not a bootstrap over windows, training fits or folds.
            b=[]
            for ds in ["KU","MOT"]:
                v=vals.xs(ds).sort_index().to_numpy()
                rr=np.random.default_rng([20261229,5,sc.DATA.index(ds)])
                w=rr.multinomial(len(v),[1./len(v)]*len(v),size=nboot)
                b.append((w*v).sum(axis=1)/len(v))
            self.assertAlmostEqual(pair.loc["Prior6-LS10","lo"],np.quantile(np.mean(b,axis=0),.025),places=8)

    def test_temperature_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            here=Path(td); run=here/"runs"; data=run/"performance"/"inner";data.mkdir(parents=True)
            dest=here/"out";dest.mkdir()
            reg=run/"performance"/"contract";reg.mkdir()
            sig=dict(ds="KU",source_sha256="a"*64,code_sha256="test-"+"b"*64,version="test")
            (reg/"KU.json").write_text(json.dumps(sig),encoding="utf-8")
            stamp=sig["code_sha256"]+"|"+sig["source_sha256"]
            tree=pd.DataFrame([dict(ds="KU",h=0,use_extra=1)]).set_index(["ds","h"])
            fixture={}
            parts=[];rows=[]
            for f in range(4):
                y=np.tile(np.arange(6),2);p=np.repeat(10+f,len(y))
                parts.append(pd.DataFrame(dict(person=p,y=y,fold=f)))
                if not f:continue
                for s in sc.ISEEDS:
                    pth=data/f"f{f}_{s}.npz"
                    z=np.eye(6)[y].astype(float)
                    pair=sorted(set(range(4))-{0,f})
                    fixture[pth]=dict(stamp=stamp,ds="KU",case="LSv0100",meta=np.array([*pair,f,1,s,1,1200]),person=p,y=y,z=z)
                    np.savez(pth,**fixture[pth])
                    rows.append(dict(ds="KU",h=0,width=1,arm="LS",value=.1,steps=1200,
                                     inner_validation_fold=f,inner_seed=s,file=str(pth.relative_to(here)),logit_key="z"))
            vfile=here/"index.csv";pd.DataFrame(rows).to_csv(vfile,index=False)
            refs={"KU":pd.concat(parts,ignore_index=True)}
            locks=pd.DataFrame([dict(ds="KU",h=0,width=1,arm="LS",value=.1,steps=1200)]).set_index(["ds","h","width","arm"])
            with mock.patch.object(sc,"HERE",here),mock.patch.object(sc,"RUN",run):
                t=sc.calibrated(vfile,locks,refs,dest,tree)
                self.assertEqual(t["KU",0,1,"LS"],.25)
                # Swap one held source roster to outer target people: must fail before temperature fitting.
                q=rows[0];bad=parts[0]
                path=here/q["file"];m=dict(fixture[path])
                m["person"]=bad.person.to_numpy();m["y"]=bad.y.to_numpy();np.savez(path,**m)
                with self.assertRaises(AssertionError):
                    sc.calibrated(vfile,locks,refs,dest,tree)

                # Correct held roster but a training pair containing the target fold is also invalid.
                m=dict(fixture[path]);m["meta"]=m["meta"].copy();m["meta"][0]=0;np.savez(path,**m)
                with self.assertRaises(AssertionError):
                    sc.calibrated(vfile,locks,refs,dest,tree)

    def test_real_producer_identity_schemas_on_synthetic_data(self):
        with tempfile.TemporaryDirectory() as td:
            here=Path(td);run=here/"runs";pr=run/"performance";nr=run/"neural";pdir=pr/"contract"
            pdir.mkdir(parents=True);sdir=pr/"selection";sdir.mkdir();nf=nr/"fixed";nf.mkdir(parents=True)
            sig=dict(ds="KU",source_sha256="b"*64,code_sha256="p3-"+"c"*64,version="p3")
            (pdir/"KU.json").write_text(json.dumps(sig),encoding="utf8")
            lock=pd.DataFrame([dict(ds="KU",h=0,width=1,arm="LS",value=.1,steps=1200)]).set_index(["ds","h","width","arm"])
            prefix=dict(ds="KU",h=0,width=1,arm="LS")
            strength=[dict(**prefix,value=x,steps=1200,source_F1=f,selected=x==.1)
                      for x,f in ((.1,80.),(.05,80.06),(.2,80.03))]
            length=[dict(**prefix,value=.1,steps=x,source_F1=f,selected=x==1200)
                    for x,f in ((600,79.9),(1200,80.),(2400,80.02))]
            pd.DataFrame(strength).to_csv(sdir/"KU_strength_candidates.csv",index=False)
            pd.DataFrame(length).to_csv(sdir/"KU_length_candidates.csv",index=False)
            selected=iv.validate_selected(run,lock,sc.GRID)
            self.assertEqual(selected[0]["steps"],1200)
            # Exact 0.1pp is not a tie.
            self.assertEqual(iv.priority_score(pd.DataFrame({"value":[0.,1.],"source_F1":[80,80.1]}),"value",(0.,1.)),1.)
            fixture=dict(stamp=sig["code_sha256"]+"|"+sig["source_sha256"],ds="KU",meta=[0,1,9101,1],mixed=1,
                         lock_arms=["LS"],lock_steps=[1200],lock_values=[.1],completed=["LS"],sources=["stage3:train"])
            p=here/"p.npz";np.savez(p,**fixture)
            with np.load(p) as d:
                self.assertEqual(iv.performance_shard(d,run,"KU",0,9101,1,("LS",),lock,1,p)["trained_selected_arms"],1)
            fixture["lock_steps"]=[600];np.savez(p,**fixture)
            with np.load(p) as d,self.assertRaises(AssertionError):iv.performance_shard(d,run,"KU",0,9101,1,("LS",),lock,1,p)
            # Fake neural source models contain no executable contents; statistical audit only reads provenance.
            root=nr/"teachers"/"toy";root.mkdir(parents=True);ids=["21","22","23","24"];fp="d"*64
            src=dict(ds="KU",fingerprint=fp,folds=[1,2,3],people=ids,n=24)
            (root/"source.json").write_text(json.dumps(src),encoding="utf8")
            oa=dict(source_row=np.arange(24),sub=np.repeat(np.arange(4),6),y=np.tile(np.arange(6),4))
            subs={}
            for i in range(4):
                subs[str(i)]={"scored_people":[ids[i]],"fit_people":sorted(set(ids)-{ids[i]}),"3":{"T":1},"6":{"T":1}}
                (root/f"exclude_{i}.pt").write_bytes(b"toy")
                for j in range(i+1,4):
                    (root/f"exclude_{i}{j}.pt").write_bytes(b"toy")
                    for held in (i,j):
                        for a in (3,6):oa[f"drop{i}{j}_v{held}_a{a}"]=np.eye(6)
            np.savez(root/"cal_oof.npz",**oa)
            cal=dict(fingerprint=fp,subfolds=subs,oof_digest=iv.archive_digest(oa))
            (root/"temperatures.json").write_text(json.dumps(cal),encoding="utf8")
            f=nf/"KU_0_9101_1200_w1.npz"
            ndata=dict(row=np.arange(6),person=np.repeat(99,6),y=np.arange(6))
            ndata.update({a:np.eye(6) for a in sc.NEURAL})
            np.savez(f,**ndata)
            m=dict(ds="KU",h=0,seed=9101,steps=1200,width=1,n=6,arms=list(sc.NEURAL),input_error_max=0.,
                   runner_fingerprint="e"*64,output_digest=iv.archive_digest(ndata),teacher_dir=root.relative_to(here).as_posix(),
                   source_fingerprint=fp,baseline_anchor=dict(source="retrained_same_student",stage2_checked=False))
            f.with_suffix(".json").write_text(json.dumps(m))
            with np.load(f) as d:
                out=iv.neural_shard(d,here,run,"KU",0,9101,1,1200,sc.NEURAL,ndata["y"],ids,f)
                self.assertEqual(out["neural_teacher_id"],fp)
                self.assertFalse(out["anchor_matched_now"])
            # Any tampered payload must be rejected even when y/person/shape are preserved.
            ndata["Prior6"][0,0]=2.;np.savez(f,**ndata)
            with np.load(f) as d,self.assertRaisesRegex(ValueError,"hash"):
                iv.neural_shard(d,here,run,"KU",0,9101,1,1200,sc.NEURAL,ndata["y"],ids,f)


if __name__=="__main__":
    main()
