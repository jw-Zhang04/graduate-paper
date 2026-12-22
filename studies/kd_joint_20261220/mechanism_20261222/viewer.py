"""Offline paired evidence viewer. All text and numerical data travel in index.html."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
MOTION = HERE/"motion_teacher"
GROUPS = [("MOT","MotionSense · 树",24),("MOT","MotionSense · 深度",24),
          ("WISDM","WISDM · 树",48),("deep","WISDM · 深度",48),("KU","KU-HAR · 树",18)]


def content():
    data = []
    for i,(panel,name,n) in enumerate(GROUPS):
        base = MOTION/"path" if i==1 else HERE/"path/results"
        results = MOTION/"results" if i==1 else HERE/"results"
        def read(stem):
            x = pd.read_csv(base/(stem+".csv"))
            return x[x.panel==panel].copy()
        test,ref,train = (read(a) for a in ("test","reference","training"))
        stats = read("test_summary")
        contrast = pd.read_csv(results/"contrasts.csv")
        mean = contrast[(contrast.panel==panel)&(contrast.metric=="F1")].set_index("pair")["mean"]
        chain = mean.loc[["E-V","V-R","R-A","A-P"]]
        assert abs(chain.sum()-mean["E-P"])<1e-9
        each = dict(name=name,n=n,trial=panel=="MOT",terms=chain.round(7).tolist())
        for pair in ("V-R","E-P"):
            for mode in ("head","encoder","full"):
                def select(df):
                    return df[(df.pair==pair)&(df["mode"]==mode)]
                def aggregate(df):
                    rows = select(df).groupby("person")
                    assert rows.size().eq(6).all()
                    return rows.mean(numeric_only=True)
                a,b = aggregate(test),aggregate(ref)
                t = select(train).B
                assert len(t)==24 and len(a)==n
                assert set(a.index)-set(b.index)==({1} if panel=="MOT" else set())
                summary = stats[(stats.pair==pair)&(stats.comparison==mode)&(stats.metric=="F1")].iloc[0]
                assert abs(a.F1.mean()-summary["mean"])<1e-10
                if mode=="full":
                    assert abs(a.F1.mean()-mean[pair])<1e-10
                df = a.join(b[["B_score","D_top"]],how="inner")
                by = df[["B_score","D_top","F1","fix","harm","stairs","walk"]].reset_index()
                record = dict(B=t.mean()*1000,Bn=int((t>1e-9).sum()),size=len(b),rows=by.round(10).values.tolist(),
                              Bs=b.B_score.mean()*1000,Bsn=int((b.B_score>1e-9).sum()),
                              D=b.D_top.mean()*1000,Dn=int((b.D_top>1e-9).sum()),
                              **{k:float(summary[k]) for k in ("mean","down","low","high","folds_down","seeds_down")})
                each.setdefault(pair,{})[mode] = record
        data.append(each)
    return json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))


HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>学生学到的分数，能换来多少正确判决？</title>
<style>
:root{--ink:#162f39;--sub:#50656c;--bg:#f3f4f0;--paper:#fff;--rule:#d9e1de;--rust:#ab4024;--sea:#0c7260;--cool:#224d77;--soft:#e5f2ec}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.63 "Microsoft YaHei",system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1110px;padding:22px 28px 32px;margin:auto}
header,.flex,nav,.controls,.metric,.axis,.row,.path,.links{display:flex;align-items:center;gap:10px}
header,.flex,.controls,.axis,.links{justify-content:space-between}
header{border-bottom:1px solid #bfcfca;padding-bottom:13px;color:var(--sub);font-size:13px}
header strong{letter-spacing:.07em;color:var(--sea)}
h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,3.25vw,37px);margin-top:21px;line-height:1.36;letter-spacing:-.025em}
h2{font-size:19px}h3{font-size:15px}p,small,footer{color:var(--sub)}
.intro{font-size:15px;margin:7px 0 18px}.flex,.controls,nav,.links{flex-wrap:wrap}
button,select,summary{font:inherit;cursor:pointer;color:inherit}
button,select{border:1px solid #cad6d3;background:white;font-size:14px;border-radius:8px;padding:7px 12px}
button:hover,select:hover{background:#e9f0ee;border-color:#5c8980}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #5988ca;outline-offset:3px}
nav{gap:6px}nav button[aria-pressed=true]{background:var(--ink);color:white;border-color:var(--ink)}
#pairs button[aria-pressed=true]{background:var(--sea);border-color:var(--sea)}
#caption{margin:10px 0 12px;font-size:14px}article,section{background:white;border:1px solid var(--rule);border-radius:14px;padding:19px 22px;margin:13px 0}
.hint{font-size:13px}.n{font-weight:650;font-family:"Segoe UI",system-ui,sans-serif}
#paths{display:grid;grid-template-columns:1.25fr repeat(3,1fr) 1.7fr;align-items:stretch;margin:14px 0 8px}
.label{font-size:12.5px;color:var(--sub);padding:0 7px 9px;border-bottom:1px solid var(--rule)}
.label:first-child{padding-left:12px}
.path{display:grid;grid-column:1/-1;grid-template-columns:subgrid;gap:0;padding:0;color:var(--ink);border-radius:0;border:0;border-bottom:1px solid var(--rule);text-align:left;position:relative}
.path[aria-pressed=true]{background:#ecf5f1;box-shadow:inset 4px 0 var(--sea)}
.path:hover{background:#f1f6f5}
.path>span{padding:10px 7px;align-self:center;min-width:0}.path>span:first-child{padding-left:12px}
.path small{display:block;font-size:12px}.path .n{font-size:17px}.path [data-col]:before{display:none}
.path .f1{display:grid;grid-template-columns:minmax(50px,64px) 1fr;gap:0 7px;align-items:center}.f1 small{grid-column:1/-1}
.meter{height:16px;background:linear-gradient(90deg,transparent 49.5%,#94aaa9 49.5% 50.5%,transparent 50.5%);position:relative;border-bottom:1px solid #dbe3e0}
.meter i,.meter em{position:absolute;top:7px;height:2px;background:currentColor}.meter em{top:3px;width:10px;height:10px;border-radius:50%;transform:translateX(-50%)}
.neg{color:var(--rust)}.pos{color:var(--sea)}
#compare{font-size:14px;font-weight:600;color:var(--ink);margin-top:11px}
#scope{font-size:13px;margin-top:4px}.case{display:grid;grid-template-columns:minmax(0,1.72fr) minmax(252px,1fr);gap:22px;margin:15px 0 4px}
.scatter{margin:7px 16px 24px 47px;position:relative;height:240px;background:linear-gradient(to bottom,#f3f9f6 0 var(--zero),#fcf6f3 var(--zero) 100%);border:1px solid var(--rule)}
.scatter>i{display:block;position:absolute;background:#96ada9}.scatter .dot{position:absolute;transform:translate(-50%,-50%);background:transparent;border:0;width:24px;height:24px;padding:0;display:grid;place-items:center}
.dot:after,.symbol:before{content:"";display:inline-block;width:10px;height:10px;background:currentColor;border:1px solid white;border-radius:50%}
.dot[aria-pressed=true],.dot:hover{z-index:3}.dot[aria-pressed=true]:after,.dot:hover:after{outline:2px solid currentColor;outline-offset:2px}
.tick{font-style:normal;position:absolute;font-size:11px;color:var(--sub);white-space:nowrap}
aside{border-left:1px solid var(--rule);padding-left:20px}aside p{font-size:13px;margin-top:8px}#person{width:95px;padding:4px 9px}
#personStats{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:10px 0}
#personStats .n{display:block;font-size:21px;line-height:1.25}.symbol{font-size:13px}.symbol:before{margin-right:5px;vertical-align:middle}
#scope,#personStats small,.hint,.symbol{line-height:1.55}#reading{border-top:1px solid var(--rule);padding-top:6px}
#chain{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:14px 0}
#chain div{padding:10px 12px;background:#f5f7f6;border-radius:7px}#chain div:last-child{background:#e8f1f1}#chain .n{font-size:20px;display:block}
details{margin-top:15px;font-size:14px}summary{color:var(--cool);font-weight:600}details p{margin:6px 0}footer{font-size:13px;padding-top:5px}a{color:var(--cool)}.links{justify-content:flex-start;gap:7px 17px}
@media(max-width:920px){main{padding:14px 18px}article,section{padding:16px}.case{grid-template-columns:1.3fr 1fr}#chain{grid-template-columns:repeat(3,1fr)}}
@media(max-width:710px){main{padding:13px 12px 22px}header{font-size:11px;gap:4px}h1{text-wrap:balance}.intro{font-size:14px}.case{display:block}aside{border:0;border-top:1px solid var(--rule);padding:12px 0 0;margin-top:18px}
article,section{padding:14px}nav{gap:5px}nav button{padding:6px 8px;font-size:13px}.label{display:none}
#paths{display:block;margin:10px 0}.path{width:100%;grid-template-columns:repeat(3,minmax(0,1fr));padding:6px 3px 7px;gap:1px}
.path>span{padding:3px 5px}.path>span:first-child,.path .f1{grid-column:1/-1}.path>span:first-child{padding-left:5px}
.path>span:first-child small{display:inline;margin-left:12px}.path small{font-size:11.5px}
.path [data-col]:before{content:attr(data-col);display:block;font-size:11px;font-weight:400;color:var(--sub)}
.path .f1{grid-template-columns:60px 56px 1fr;gap:0 5px}.path .n{font-size:16px}.path .f1 small{margin-top:2px}
#chain{grid-template-columns:1fr 1fr;gap:6px}#chain div:last-child{grid-column:span 2}#chain div{padding:7px 9px}.scatter{height:215px;margin-right:15px;margin-left:37px}h2{font-size:17px}.symbol{font-size:12px}}
</style></head><body><main>
<header><strong>轻量 HAR　/　蒸馏机制</strong><span>三库 · 90 人 · 六个配对种子</span></header>
<h1>学生学到的分数，<wbr>能换来多少正确判决？</h1>
<p class="intro">教师看六轴，轻量学生看三轴。固定每次增强后的真类概率，改变其余概率在不同人、不同动作间的分配。</p>
<div class="controls"><nav id="groups" aria-label="数据与教师"></nav>
<nav id="pairs" aria-label="监督对照"><button data-v="V-R">实配 − 重排</button><button data-v="E-P">完整 − 投影</button></nav></div>
<p id="caption"></p>
<article><div class="flex"><h2>一项干预，三条参数路径</h2><span class="hint">点选一行可查看逐人结果</span></div>
<div id="paths"></div>
<p class="hint">前三列内积均乘以 1,000。正值表示同向，不能直接比较三列的大小。宏 F1 单位为点，线段为 95% 描述区间，中线是零。</p>
<p id="compare" aria-live="polite"></p><p id="scope"></p></article>
<section><div class="flex"><h2 id="plotTitle"></h2><div class="flex"><span class="symbol pos">宏 F1 提高</span><span class="symbol neg">宏 F1 下降</span></div></div>
<div class="case"><div><small>↑ 宏 F1 差（点）</small><div id="plot" class="scatter" role="group" aria-label="点击圆点选人"></div>
<div class="axis hint"><span>每点一人</span><span>分数对齐 B* × 1,000 →</span></div></div>
<aside><div class="flex"><label for="person"><strong>选人看改判</strong></label><select id="person"></select></div>
<div id="detail" aria-live="polite"></div></aside></div>
<p class="hint" id="joint"></p>
</section>
<section><div class="flex"><h2>完整蒸馏和投影为什么有差距？</h2><span class="hint">固定为共同训练 · 全部受试者</span></div>
<div id="chain"></div>
<p class="hint">前四项按原始精度相加等于总分差。它们依赖这条比较顺序，不能换算成因果占比。绿色表示前一条件的宏 F1 更高。</p>
<details><summary>读懂指标与实验边界</summary>
<p><b>训练 B</b> 用每个人每种动作的教师概率偏移，与学生相对投影基准的分数变化做内积。实配和每份重排分别算，再相减。24 格来自 4 折 × 6 种子。</p>
<p><b>新人 B* 和 D*</b> 只在评估时用留出人标签定义教师方向。分别取学生分数差、预测类别的独热向量差与其做内积。最高分没变化时，B* 仍可能不为零。D* 同向也可能包含改对、改错和错换错。</p>
<p><b>参数限制</b> 每个训练步骤都强制受限部分与同步训练的投影学生相同。只有指定部分可偏离。三条路径从相同起点训练，不能将两条单独路径相加预言共同训练。</p>
<p><b>分差链</b> E 为完整教师。V 把人员平均偏移缩到人人都能接收的可行幅度。R 对同样一组偏移在同一评分教师内均衡重排，每份都训练。A 先对逐次目标求平均再训练。P 用行列缩放共享非真类的组均比例，仍保留同人各窗间的赔率变化。</p>
<p><b>人数</b> 每人先平均种子，主表按人等权。按人、种子配对重抽 25,000 次，固定原人员划分与模型。两个教师使用同批参与者。这里展示同步、温度 2、软监督权重 0.50 的同预算试验。</p>
</details></section>
<footer class="links"><a href="README.md">总报告</a><a href="path/README.md">参数路径</a><a href="transfer/score.md">真实误判</a><a href="motion_teacher/README.md">强教师复核</a><a href="motion_teacher/choice/README.md">各自选步</a><a href="reproduce.md">数据与复算</a></footer>
</main>
<script>
"use strict";
const data=__DATA__, $=id=>document.getElementById(id);
let group=0, pair="V-R",mode="full",person=18;
const labels={head:["只放开分类头","编码器沿投影学生更新"],encoder:["只放开编码器","线性头沿投影学生更新"],full:["共同训练","两部分都能自由变化"]};
const text=(a,n=3)=>Math.abs(a)<.5*10**-n?(0).toFixed(n):(a>0?"+":"−")+Math.abs(a).toFixed(n);
const tone=a=>a>1e-9?"pos":a< -1e-9?"neg":"";
const html=(id,s)=>$(id).innerHTML=s;
const press=(b,t)=>b.setAttribute("aria-pressed",String(t));
html("groups",data.map((d,i)=>`<button data-v="${i}">${d.name}</button>`).join(""));
function render(){
 const d=data[group],all=d[pair], vr=pair==="V-R";
 for(const [box,key] of [["groups",group],["pairs",pair]])for(const b of $(box).children){
   press(b,b.dataset.v===String(key)); b.onclick=()=>{if(box==="groups")group=+b.dataset.v;else pair=b.dataset.v; render()};
 }
 $("caption").textContent=vr?"两边收到同一套人员平均偏移。V 配给本人，R 在同一教师的评分组内按整人重排，每份重排独立训练后取平均。":"完整蒸馏 E 相对投影 P，恢复训练人之间的平均混淆差异。负数表示恢复后宏 F1 较低。";
 const fields=["参数路径","训练响应 B","新人分数 B*","实际改判 D*","宏 F1 差　·　"+d.n+" 人"];
 let out=fields.map(x=>`<div class="label">${x}</div>`).join("");
 const pct=a=>50+a/6*100;
 for(const k of Object.keys(labels)){
  const x=all[k],clr=tone(x.mean);
  out+=`<button class="path" data-mode="${k}" aria-pressed="${mode===k}"><span><b>${labels[k][0]}</b><small>${labels[k][1]}</small></span>`;
  for(const [index,a,b,n] of [[1,x.B,x.Bn,24],[2,x.Bs,x.Bsn,x.size],[3,x.D,x.Dn,x.size]]){
   out+=`<span data-col="${fields[index]}"><span class="n">${text(a)}</span><small>${b}/${n} ${index===1?"格":"人"}同向</small></span>`;
  }
  out+=`<span class="f1" data-col="宏 F1 差"><span class="n ${clr}">${text(x.mean)}</span><span class="meter ${clr}"><i style="left:${pct(x.low)}%;width:${pct(x.high)-pct(x.low)}%"></i><em style="left:${pct(x.mean)}%"></em></span><small>${text(x.low,2)} 至 ${text(x.high,2)}　${x.down}/${d.n} 人下降</small></span></button>`;
 }
 html("paths",out);
 for(const b of document.querySelectorAll(".path"))b.onclick=()=>{mode=b.dataset.mode;render();document.querySelector('.path[aria-pressed=true]').focus({preventScroll:true})};
 const x=all[mode];
 $("compare").textContent=`${d.name}　${labels[mode][0]}时，宏 F1 平均差 ${text(x.mean)} 点。${x.folds_down}/4 折、${x.seeds_down}/6 种子下降。`;
 $("scope").textContent=d.trial?"主表宏 F1 保留全部 24 人。B*、D* 和下图按另一试次核对，剔除有重复录制的 1 号，剩 23 人。":"参照与评分可能使用同一窗口。B*、D* 可以反映共同难度，不能当作跨试次证据。";
 const names=["E−V　恢复幅度","V−R　配给本人","R−A　分别训练","A−P　平均目标差","E−P　总分差"];
 html("chain",[...d.terms,d["E-P"].full.mean].map((a,i)=>`<div><small>${names[i]}</small><span class="n ${tone(a)}">${text(a)}</span></div>`).join(""));
 plot(x.rows);
}
function plot(rows){
 const xmin=Math.min(0,...rows.map(x=>x[1]*1000)), xmax=Math.max(0,...rows.map(x=>x[1]*1000));
 const ymin=Math.min(0,...rows.map(x=>x[3])), ymax=Math.max(0,...rows.map(x=>x[3]));
 const xs=n=>6+88*(n-xmin)/(xmax-xmin||1),ys=n=>94-88*(n-ymin)/(ymax-ymin||1);
 const zeroX=xs(0),zeroY=ys(0);
 $("plotTitle").textContent=labels[mode][0]+"时，哪些人得分变了？";
 $("plot").style.setProperty("--zero",zeroY+"%");
 let body=`<i style="width:1px;height:100%;left:${zeroX}%"></i><i style="width:100%;height:1px;top:${zeroY}%"></i>`;
 for(const r of [xmin,xmax,...(zeroX>22&&zeroX<78?[0]:[])])body+=`<span class="tick" style="left:${xs(r)}%;top:calc(100% + 1px);transform:translateX(-50%)">${text(r,1)}</span>`;
 for(const r of [ymin,ymax,...(zeroY>20&&zeroY<80?[0]:[])])body+=`<span class="tick" style="top:${ys(r)}%;right:calc(100% + 4px);transform:translateY(-50%)">${text(r,1)}</span>`;
 for(const [who,b,d,f] of rows){
   const tip=`${who} 号　分数对齐 ${text(1000*b)}　宏 F1 差 ${text(f)}`;
   body+=`<button type="button" class="dot ${tone(f)}" data-p="${who}" title="${tip}" aria-label="${tip}" style="left:${xs(1000*b)}%;top:${ys(f)}%"></button>`;
 }
 html("plot",body);
 if(!rows.some(row=>row[0]===person))person=rows[0][0];
 html("person",rows.map(x=>`<option value="${x[0]}">${x[0]} 号</option>`).join(""));
 const dots=[...document.querySelectorAll(".dot")];
 $("plot").onclick=e=>{
  if(e.detail===0&&e.target.dataset.p)person=+e.target.dataset.p;
  else{
   const ranked=dots.map(el=>{
    const r=el.getBoundingClientRect();
    return [Math.hypot(e.clientX-r.x-r.width/2,e.clientY-r.y-r.height/2),+el.dataset.p];
   }).sort((a,b)=>a[0]-b[0]);
   if(ranked[0][0]>17)return;
   const near=ranked.filter(a=>a[0]-ranked[0][0]<1).map(a=>a[1]);
   person=near[(near.indexOf(person)+1)%near.length];
  }
  show(rows);
 };
 $("person").onchange=e=>{person=+e.target.value;show(rows)};
 const b=rows.filter(x=>x[1]>1e-9), down=b.filter(x=>x[3]<-1e-9).length, up=b.filter(x=>x[3]>1e-9).length;
 $("joint").textContent=`图中 ${rows.length} 人，${b.length} 人的分数变化与参照同向，其中 ${down} 人宏 F1 下降，${up} 人提高，${b.length-down-up} 人不变。坐标范围按当前组调整。重叠圆点可从选人菜单切换。`;
 show(rows);
}
function show(rows){
 const [who,b,d,f,fix,harm,stairs,walk]=rows.find(x=>x[0]===person);
 $("person").value=String(who);
 for(const k of document.querySelectorAll(".dot"))press(k,+k.dataset.p===who);
 const cards=[["分数 B* × 1,000",b*1000],["改判 D* × 1,000",d*1000],["宏 F1 差",f],["净改对窗次",fix-harm]];
 html("detail",`<div id="personStats">${cards.map(([key,x],i)=>`<div><small>${key}</small><b class="n ${i>=2?tone(x):""}">${text(x,i===3?2:3)}</b></div>`).join("")}</div>
 <p id="reading">平均每次改对 ${fix.toFixed(2)} 窗，改错 ${harm.toFixed(2)} 窗。按同一种子配对，再对种子取均值。</p>
 <p>宏 F1 差按真实动作分摊，楼梯 ${text(stairs)}，走路 ${text(walk)}，其余动作合计 ${text(f-stairs-walk)} 点。</p>`);
}
render();
</script></body></html>"""


if __name__=="__main__":
    source = HTML.replace("__DATA__",content())
    (HERE/"index.html").write_text(source,encoding="utf-8")
    print(len(source),"characters")
