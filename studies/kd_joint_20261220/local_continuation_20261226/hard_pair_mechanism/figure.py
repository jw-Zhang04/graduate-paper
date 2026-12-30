"""Generate the evidence plot from frozen summaries without model fitting, using only the Python standard library."""
from pathlib import Path
from xml.sax.saxutils import escape
import csv
D=Path(__file__).resolve().parent
def load(n): 
    with (D/n).open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))
def get(records,**terms):return next(r for r in records if all(r[k]==v for k,v in terms.items()))
ss=load("summary.csv"); ns=load("nested_outer_summary.csv")
xs=lambda num:340+(float(num)+16)*540/22
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="493" viewBox="0 0 1020 493" role="img" aria-labelledby="title desc"><title id="title">时间方向对于统计探针和原CNN的增量不同</title><desc id="desc">同一证据相对偶特征能改善简单步态探针；直接加到LS10反而下降，训练人员校准后也无困难类收益。所有区间为逐人配对重抽。</desc><rect width="100%" height="100%" fill="#fafaf8"/><g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" fill="#1c2c2c">']
def txt(x,y,t,size=14,weight=400,fill="#173832",anchor="start"):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(str(t))}</text>')
def ln(x1,x2,y1,y2,col="#bbcac5",w=1,extra=""):out.append(f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{col}" stroke-width="{w}" {extra}/>')
txt(28,42,"步态的时间方向：能分辨，不等于能纠错",26,700)
txt(28,69,"点：相对各自基线的困难三类宏 F1 差（百分点）；线：95% 逐人配对重抽区间。",15,400,"#425653")
for z in (-16,-12,-8,-4,0,4):
    xx=xs(z);ln(xx,xx,98,389,"#42665f" if z==0 else "#dee5df",1.8 if z==0 else 1,'stroke-dasharray="4 3"' if z==0 else "")
    txt(xx,409,str(z),13,400,"#435e59","middle")
rows=[("A　简单探针","相对仅偶特征（E）",lambda ds:get(ss,ds=ds,metric="hard_only_macro",a="arrow",b="even")),
      ("B　固定权重叠加","相对 matched LS10",lambda ds:get(ss,ds=ds,metric="hard",a="plus_arrow",b="LS10")),
      ("C　训练人员校准","相对 matched LS10",lambda ds:get(ns,ds=ds,family="matched_LS",metric="hard",method="cal_arrow"))]
for i,(title,sub,fn) in enumerate(rows):
    yy=122+94*i;txt(30,yy+7,title,18,700);txt(30,yy+30,sub,14,400,"#526661")
    for j,(ds,name,col) in enumerate([("MOT","MotionSense","#02786e"),("UCI","UCI HAR","#ab4d19")]):
        r=fn(ds); y=yy+j*29; delta,lo,hi=map(float,[r["delta"],r["lo"],r["hi"]]); x,l,h=map(xs,[delta,lo,hi])
        txt(206,y+4,name,14,600,col);ln(l,h,y,y,col,3);ln(l,l,y-5,y+5,col,1.5);ln(h,h,y-5,y+5,col,1.5)
        out.append(f'<circle cx="{x}" cy="{y}" r="4.5" fill="{col}"/>')
        txt(925,y+5,f"{delta:+.2f}",15,700,col,"middle")
    if i!=2:ln(30,984,yy+56,yy+56,"#d1dcd5")
txt(28,454,"A 只评估已知属于步态的窗口；B、C 从六类中预测，仅在原冠军是步态时重排。三行回答的问题不同。",14)
txt(28,478,"MotionSense 24 人；UCI 17 名开发人员。两库独立拟合；均未用于全新外部验证。",13,400,"#526661")
out.append("</g></svg>");(D/'evidence.svg').write_text('\n'.join(out),encoding='utf-8')
