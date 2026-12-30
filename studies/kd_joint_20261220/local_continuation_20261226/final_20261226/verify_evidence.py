"""Read-only evidence extraction and frozen-package audit. No model evaluation or new data."""
from pathlib import Path
import hashlib,json,zipfile
import pandas as pd, numpy as np
HERE=Path(__file__).resolve().parent
P=HERE.parent; K=P.parent
records=[]
def row(tag,ds,src,sel,cols,scale=1,expected=None,base=P):
    f=base/src;d=pd.read_csv(f)
    for k,v in sel.items():d=d[d[k]==v]
    assert len(d)==1,(src,sel,len(d))
    v=[float(d.iloc[0][c])*scale for c in cols]
    if expected is not None:np.testing.assert_allclose(v[0],expected,atol=.015,rtol=0)
    records.append(dict(claim=tag,dataset=ds,point=v[0],lo=v[1] if len(v)>1 else "",hi=v[2] if len(v)>2 else "",source=str(f.relative_to(K)).replace("\\","/"),selector=json.dumps(sel,ensure_ascii=False),columns=",".join(cols),scale=scale))
def main():
    for ds in ("UCI","MOT"):
        k=(ds=="MOT")
        def dsrow(tag,src,filter,cols=("mean","lo","hi"),expected=None,scale=1):
            row(tag,ds,src,filter,cols,expected=expected,scale=scale)
        for contrast,point in (("Tcnn6-Tcnn3",[6.355,6.459][k]),("direct-ls",[5.019,6.884][k]),("cnn6-cnn3",[.146,.047][k]),("cnn6-ls",[-.224,.074][k])):
            dsrow("matched_"+contrast,"outputs/matched_effects.csv",dict(dataset=ds,view="body",contrast=contrast),expected=point)
        for contrast,point in (("target_s3",[.055,2.343][k]),("s3t6_vs_ls",[-.97,-4.17][k])):
            dsrow("pure_"+contrast,"outputs/matched_access_effects.csv",dict(dataset=ds,view="body",contrast=contrast),expected=point)
        for m,point in (("gain_s3",[-1.0,4.2][k]),("gain_s6",[85.8,79.3][k]),("gain_sd",[-.5,2.6][k])):
            dsrow("stable_within_"+m,"outputs/geometry_summary.csv",dict(dataset=ds,weighting="window",pairing="cross",component="within",metric=m),cols=("value","lo","hi"),scale=100)
        for contrast,point in (("I_pure",[5.449,3.212][k]),("H_same_dose_soft50_minus_hard50",[2.784,.932][k]),("D_same_midpoint_pure_minus_soft50",[1.810,1.306][k]),("T_pure_minus_hard50",[4.594,2.238][k])):
            dsrow("shared_"+contrast,"reviewer_strategy/shared_center_summary_6seed/contrast_summary.csv",dict(dataset=ds,group="all6",contrast=contrast),cols=("point","lo95_person_seed","hi95_person_seed"),expected=point)
        dsrow("commonquota_input_interaction","math_ot_audit/outputs/common_quota_summary.csv",dict(dataset=ds,anchor="ls",mode="logit",metric="s6_minus_sd"),expected=[3.103,1.241][k])
        dsrow("family_CNN_within","teacher_family_probe/outputs/family_summary.csv",dict(ds=ds,pair="CNN_to_CNN",weight="class",component="within",style="cross",metric="gain"),cols=("mean","person_seed_lo","person_seed_hi"),expected=[-12.58,-4.55][k],scale=100)
        dsrow("OAID_clean_LS","reviewer_strategy/results/paired_average.csv",dict(dataset=ds,arm_vs_LS10="OAID"),cols=("mean","lo95_fixedfold","hi95_fixedfold"),expected=[-.003,.248][k])
        for arm,point in (("OAID",[20.59,16.67][k]),("KD6",[47.06,34.72][k])):
            dsrow(arm+"_single_seed_loss_over1_pct","reviewer_strategy/results/seed_coupling.csv",dict(dataset=ds,arm_vs_LS10=arm,comparison="paired_run"),cols=("pct_loss_over1",),expected=point)
        for arm,point in (("OAID",[-.001,-.023][k]),("AuxPhysics",[.025,-.013][k])):
            dsrow("rotation20_degradation_"+arm,"robustness_frozen_probe/outputs/comparisons.csv",dict(ds=ds,angle=20,arm=arm,control="LS10",metric="macro",estimand="degradation_difference"),cols=("mean","lo98_75","hi98_75"),expected=point)
        dsrow("direction_probe_arrow_even","hard_pair_mechanism/summary.csv",dict(ds=ds,metric="hard_only_macro",a="arrow",b="even"),cols=("delta","lo","hi"),expected=[3.27,3.17][k])
        dsrow("direction_gate_arrow_LS","hard_pair_mechanism/summary.csv",dict(ds=ds,metric="hard",a="plus_arrow",b="LS10"),cols=("delta","lo","hi"),expected=[-8.86,-2.69][k])
    row("within_actual_recording_energy_share","MOT","outputs/trial_summary.csv",dict(subset="all",component="within_trial",metric="share_of_within"),("value","lo","hi"),scale=100,expected=94.34)
    f=K/"journal_20261226/delivery/external_validation/HAR_InclusiveHAR_28套LS_KDplus冻结源权重及联合外验合同.zip"
    with zipfile.ZipFile(f) as z:
        j=json.loads(z.read("PACKAGE_SHA256SUMS.json"))
        assert set(j)==set(z.namelist())-{"PACKAGE_SHA256SUMS.json"} and all(hashlib.sha256(z.read(p)).hexdigest()==v for p,v in j.items())
        nls=sum(s.endswith(".pt") and s.startswith("source_ls/") for s in z.namelist())
        nkd=sum(s.endswith(".pt") and s.startswith("source_kd/") for s in z.namelist())
        assert (nls,nkd)==(12,16)
        schema=json.loads(z.read("code/TARGET_SCHEMA_UNVERIFIED_TEMPLATE.json"))
        for k in ("research_history_confirmed_unused","user_authorized_local_file","schema_verified_against_author_documentation","axis_order_verified_same_as_motion_sense"):assert schema[k] is False
        assert schema["columns"]["recording"]==[] and schema["columns"]["timestamp"] is None
        c=z.read("code/target_external.py").decode()
        assert "K=4;T=100;HOP=50" in c and "MIN_PEOPLE=8;MIN_WINDOWS=5" in c
        assert "Verified actual recording/session/segment identifier required" in c
    assert "MHEALTH" in (K/"history/joint_review.md").read_text("utf8")
    result=dict(archive=str(f.relative_to(K)).replace("\\","/"),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),manifest_members=len(j),ls_weights=nls,kd_weights=nkd,schema_unverified=True,history_mhealth_used=True,target_executed=False)
    with (HERE/"verified_numeric_anchors.csv").open("x",encoding="utf8",newline="") as fp:pd.DataFrame(records).to_csv(fp,index=False,float_format="%.9f")
    with (HERE/"external_package_audit.json").open("x",encoding="utf8") as fp:json.dump(result,fp,ensure_ascii=False,indent=2)
    print("Anchors checked",len(records),result)
if __name__=="__main__":main()
