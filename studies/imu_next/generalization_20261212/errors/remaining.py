"""Count remaining original labels without extracting or scoring any new sensor samples."""
from pathlib import Path
import sys
from zipfile import ZipFile

E=Path(__file__).resolve().parent
sys.path.insert(0,str(E.parent))
from intake import CACHE,ROOT,members,combinations,MAG,MFCC,label_context,np,pd
old=pd.concat([pd.read_csv(x,usecols=['person','timestamp','bout'])for x in [ROOT/'exclusions.csv',ROOT/'fresh'/'candidates.csv',ROOT/'followup'/'candidates.csv']])
assert len(old)==5088 and not old.duplicated(['person','timestamp']).any()
mapping=combinations(CACHE)
out=[]
with ZipFile(CACHE/'features.zip') as a, ZipFile(CACHE/'original_labels.zip') as b, ZipFile(CACHE/'locations.zip') as c:
    sig,lab,gps=map(members,(a,b,c))
    for p,uid in enumerate(sorted(sig),1):
        if uid not in gps: continue
        s=pd.read_csv(a.open(sig[uid]),compression='gzip',usecols=['timestamp',MAG,MFCC])
        r=pd.read_csv(b.open(lab[uid]),compression='gzip')
        r.columns=r.columns.str.removeprefix('original_label:')
        t=label_context(r,mapping)[['timestamp','mapped','bout','multi_rule']]
        g=pd.read_csv(c.open(gps[uid]),compression='gzip',usecols=['timestamp','latitude'])
        d=t.merge(s,validate='1:1').merge(g,validate='1:1').dropna().sort_values('timestamp')
        pres=old[old.person==p]
        blocked=np.sort(pres.timestamp.to_numpy())
        np.testing.assert_array_equal(t.set_index('timestamp').loc[pres.timestamp,'bout'],pres.bout)
        v=d.timestamp.to_numpy()
        ok=np.searchsorted(blocked,v-600,side='right')==np.searchsorted(blocked,v+600)
        d=d.assign(p=p,free=~d.bout.isin(pres.bout),guard=ok)
        out.append(d)
meta=pd.concat(out,ignore_index=True)

rows=[]
for name,x in [('original',meta),('other_bouts',meta[meta.free]),('time_only',meta[meta.guard]),
               ('both',meta[meta.guard&meta.free])]:
    for label in sorted(mapping.values()):
        sub=x[x.mapped==label]
        rows.append([name,label,sub.p.nunique(),len(sub),len(sub.drop_duplicates(['p','bout']))])
    rows.append([name,'ALL',x.p.nunique(),len(x),len(x.drop_duplicates(['p','bout']))])
table=pd.DataFrame(rows,columns='rule label people rows bouts'.split())
table.to_csv(E/'remaining.csv',index=False)
print(table.query("rule=='both'").to_string(index=False))
