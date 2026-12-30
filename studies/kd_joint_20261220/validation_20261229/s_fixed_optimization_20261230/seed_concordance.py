"""Post-hoc within-person seed direction counts, complete pairs only. Not external participants."""
from pathlib import Path
import numpy as np,pandas as pd,json
D=Path(__file__).resolve().parent;R=D/'results_full'
def main():
 assert json.loads((R/'scope.json').read_text())['complete']
 u=pd.read_csv(R/'paired_person_seed.csv'); p=u.pivot(index=['ds','lane','person','pair'],columns='seed',values='F1_pp').reset_index();assert set(p.columns)=={'ds','lane','person','pair',25101,25102} and not p.isna().any().any()
 a,b=[np.sign(p[k].mask(p[k].abs()<=1.e-8,0.)) for k in [25101,25102]]
 p['category']=np.select([(a==1)&(b==1),(a==-1)&(b==-1),a*b<0],['both_positive','both_negative','reversal'],default='one_or_both_ties')
 p.to_csv(R/'seed_sign_people.csv',index=False,float_format='%.12g')
 c=p.groupby(['ds','pair','category']).size().unstack(fill_value=0).reset_index();c.to_csv(R/'seed_sign_by_dataset.csv',index=False)
 return p.groupby(['pair','category']).size().unstack(fill_value=0)
if __name__=='__main__': print(main())
