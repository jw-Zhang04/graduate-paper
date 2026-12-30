#!/usr/bin/env python3
"""Recompute the within-person training-seed reproducibility probe (no training)."""
import argparse, collections, csv, gzip, hashlib, io, json, math, pathlib, statistics, urllib.request
REF='eb088521ff6c8e66fca0f6b0b15b7c3f4aba9294'
BASE='https://raw.githubusercontent.com/jw-Zhang04/graduate-paper/'+REF+'/studies/kd_joint_20261220/validation_20261229/'
FILES=['integrated_20261230/tables/scores_person.csv.gz','student_check/people2027.csv']
LIBS=['AICOS','MOT','WISDM']
CONTRASTS=[(2,'SFixed6','Prior3'),(2,'SFixed6','Prior6'),(1,'Prior6','Prior3'),(2,'Prior3','CE'),(1,'Prior6','CE')]
EPS=1e-7

def load(path, root):
    p=pathlib.Path(root,path) if root else None
    raw=p.read_bytes() if p else urllib.request.urlopen(BASE+path,timeout=90).read()
    opened=gzip.decompress(raw) if path.endswith('.gz') else raw
    return list(csv.DictReader(io.StringIO(opened.decode('utf-8-sig')))), dict(path=path,url=BASE+path,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))

def putcsv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def sign(x): return 1 if x>EPS else -1 if x<-EPS else 0

def pearson(xs,ys):
    if not xs:return float('nan')
    mx,my=statistics.mean(xs),statistics.mean(ys)
    dx,dy=[x-mx for x in xs],[y-my for y in ys]
    den=math.sqrt(sum(x*x for x in dx)*sum(y*y for y in dy))
    return sum(x*y for x,y in zip(dx,dy))/den if den else float('nan')

def rank(x):
    a=sorted(range(len(x)),key=lambda i:x[i]);r=[0.]*len(a);i=0
    while i<len(a):
        j=i+1
        while j<len(a) and x[a[j]]==x[a[i]]: j+=1
        for k in a[i:j]:r[k]=(i+j+1)/2
        i=j
    return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',help='Optional local validation_20261229 directory');ap.add_argument('--out',default='results');args=ap.parse_args()
    out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
    (old,m0),(new,m1)=[load(p,args.root) for p in FILES]; oldmap=collections.defaultdict(dict); folds={}
    for row in old:
        if row['stage']!='performance' or row['ds'] not in LIBS:continue
        k=(row['ds'],row['person'],int(row['width']))
        assert row['arm'] not in oldmap[k]
        assert int(row['seed_n'])==6
        assert k not in folds or folds[k]==row['fold']
        folds[k]=row['fold'];oldmap[k][row['arm']]=float(row['F1'])
    newmap={}
    for row in new:
        if row['ds'] not in LIBS:continue
        k=(row['ds'],row['person'],int(row['width']))
        assert row['seed']=='2027' and k not in newmap
        newmap[k]=row
    assert set(oldmap)==set(newmap) and len(oldmap)==188
    people=[];summary=[]
    for w,a,b in CONTRASTS:
        current=[];groups=collections.defaultdict(list)
        for k in sorted(oldmap):
            ds,person,width=k
            if width!=w:continue
            o,n=oldmap[k],newmap[k]
            x=o[a]-o[b];y=float(n[a])-float(n[b]); f=folds[k]
            r=dict(width=w,arm=a,reference=b,ds=ds,fold=f,person=person,delta_six_pp=x,delta_2027_pp=y,sign_six=sign(x),sign_2027=sign(y))
            groups[(ds,f)].append(r);current.append(r)
        assert len(current)==94 and len(groups)==12
        for g in groups.values():
            mx=statistics.mean(r['delta_six_pp'] for r in g);my=statistics.mean(r['delta_2027_pp'] for r in g)
            for r in g:
                r.update(centered_delta_six_pp=r['delta_six_pp']-mx,centered_delta_2027_pp=r['delta_2027_pp']-my)
        people.extend(current)
        for ds in LIBS+['ALL_POOLED']:
            g=[r for r in current if ds=='ALL_POOLED' or r['ds']==ds]
            x=[r['centered_delta_six_pp'] for r in g];y=[r['centered_delta_2027_pp'] for r in g]
            sig=collections.Counter((r['sign_six'],r['sign_2027']) for r in g)
            summary.append(dict(width=w,arm=a,reference=b,ds=ds,n=len(g),r_fold_centered=pearson(x,y),spearman_fold_centered=pearson(rank(x),rank(y)),both_pos=sig[1,1],both_neg=sig[-1,-1],pos_then_neg=sig[1,-1],neg_then_pos=sig[-1,1],old_zero_new_pos=sig[0,1],old_zero_new_neg=sig[0,-1],old_pos_new_zero=sig[1,0],old_neg_new_zero=sig[-1,0],both_zero=sig[0,0]))
    assert len(people)==470 and len(summary)==20
    putcsv(out/'per_person_deltas.csv',people);putcsv(out/'summary_by_library.csv',summary)
    (out/'source_manifest.json').write_text(json.dumps(dict(commit=REF,inputs=[m0,m1]),indent=2)+'\n')
if __name__=='__main__':main()
