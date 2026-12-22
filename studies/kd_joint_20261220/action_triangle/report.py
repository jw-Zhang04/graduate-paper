"""Build a self-contained local view from the stored person-weighted tables."""
from pathlib import Path
import json
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE / "results"


def data():
    def table(name):
        return pd.read_csv(R / (name + ".csv"))

    def records(t):
        return json.loads(t.to_json(orient="records", double_precision=5, force_ascii=False))

    population = table("actions").query("arm=='five'")
    levels = table("trajectories").query("arm=='five' and point!='original' and split!='seen'")
    by = pd.read_csv(R / "subject_curves.csv.gz").query("arm=='five' and point=='600' and split=='held'")
    p = {}
    for (ds, a), t in by.groupby(["ds", "action"]):
        p[ds + a] = sorted(t.recall.round(2).tolist())
    assert len(population) == 15 and len(levels) == 120 and len(p) == 15
    nll = table("late").query("arm=='five' and start==300 and metric=='NLL'")
    people = table("boundary_people").query("trial=='AB' and prior_WS>50")
    diagnosis = people.query("arm=='fixed'").merge(
        people.query("arm=='person'")[["person", "walk", "stairs", "balanced"]],
        on="person",
        suffixes=("", "_cal"),
        validate="one_to_one",
    )
    assert set(diagnosis.person) == {18, 19, 21}
    walk = table("walk_people")
    weak = walk[walk["600"] < 50]
    assert len(walk) == 90 and len(weak) == 15 and (weak["300"] < 50).sum() == 14
    return json.dumps(
        dict(
            main=records(population),
            diagnosis=records(diagnosis),
            weak=records(weak),
            curves=records(levels),
            people=p,
            errors=records(nll),
            switch=records(table("transfer")),
        ),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>换一批人，换一套录制｜五个动作的三库对照</title>
<style>
:root{--ink:#102d32;--dim:#476168;--teal:#006c63;--gold:#a95320;--rule:#d3dfdb;--soft:#f1f6f3;--ivory:#fbfbf7}
*{box-sizing:border-box} body{margin:0;background:var(--ivory);color:var(--ink);font:15px/1.65 'Microsoft YaHei UI','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1160px;margin:auto;padding:0 32px 56px}
header{display:flex;align-items:center;justify-content:space-between;font-size:13px;letter-spacing:.05em;padding:20px 0;border-bottom:1px solid var(--ink)}
header a{color:var(--teal);text-underline-offset:4px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(27px,3.3vw,41px);line-height:1.35;letter-spacing:-.02em;margin:30px 0 8px}h2{font-size:21px;line-height:1.4;margin:0 0 6px}h3{font-size:17px}
p,.sub,small{color:var(--dim)}small{font-size:13px}
.controls{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;margin:23px 0}
nav{display:flex;gap:7px;flex-wrap:wrap}button{cursor:pointer;font:inherit;font-weight:600;padding:8px 23px;border:1px solid #a2bcb7;background:none;color:var(--teal);border-radius:5px}
button[aria-pressed=true]{background:var(--teal);color:white;border-color:var(--teal)}
button:focus-visible{outline:3px solid #ce8c5d;outline-offset:2px}
section{margin-top:30px;padding-top:20px;border-top:1px solid var(--rule)}
section:first-child{margin-top:0;border-top:0;padding-top:0} .cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-top:15px}
article{border:1px solid var(--rule);border-radius:9px;padding:17px 20px;background:white}
.head{display:flex;justify-content:space-between;align-items:center;gap:6px}
strong{color:var(--teal)} .score{font:600 35px/1.4 Arial;color:var(--teal);margin:6px 0}
.score span{font-size:18px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:6px 0 12px}
.pair b{display:block;font-size:19px} .strip{display:flex;height:37px;align-items:flex-end;gap:2px;margin:10px 0 3px;border-bottom:1px solid var(--rule)}
.strip div{flex:1;min-height:1px;background:#3b837d;border-radius:1px 1px 0 0}.strip div:hover{background:#b96130}
.note{font-size:13px;color:var(--dim);margin:10px 0 0}.sub{font-size:14px}.scroll{overflow:auto;margin:15px 0 0} table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{text-align:right;border-bottom:1px solid var(--rule);padding:10px 15px}
th{font-weight:600;background:var(--soft)}tr>:first-child{text-align:left}td em{font-style:normal;font-size:13px;color:var(--dim)}
.hot{color:var(--gold)}.key{display:inline-block;width:.8em;height:.8em;margin-right:6px;border-radius:50%;vertical-align:baseline}
.legend{display:flex;gap:19px;flex-wrap:wrap;font-size:14px;margin-top:12px}svg{width:100%;display:block}
details{margin-top:15px}summary{cursor:pointer;font-weight:600;color:var(--teal)}.foot{font-size:13px;border-top:1px solid var(--rule);margin-top:30px;padding-top:18px;color:var(--dim)}
a{color:var(--teal)}.split{display:grid;grid-template-columns:1fr 1fr;gap:18px;align-items:start}.split table{font-size:14px}
#view{min-height:300px}.box{background:var(--soft);padding:12px 16px;margin-top:16px;font-size:14px;border-left:3px solid var(--teal)}
@media(max-width:920px){.cards,.split{grid-template-columns:1fr}.score{font-size:30px}svg{max-width:450px;margin:auto}.strip{height:54px}main{padding:0 18px 36px}button{padding:6px 14px}.head{flex-wrap:wrap}}
@media(max-width:550px){header{font-size:11px}button{font-size:14px;padding:6px 10px}th,td{padding:8px}h2{font-size:18px}p{font-size:14px}header span{letter-spacing:0}article{padding:14px}}
@media print{nav,header a{display:none}.cards{grid-template-columns:repeat(3,1fr)}main{padding:0}.cards,article,table,section{break-inside:avoid}*{print-color-adjust:exact}}
</style></head><body><main>
<header><span>轻量人体活动识别　 /　2026.12.22</span><a href="../action_review/index.html">原始动作与切换分析 ↗</a></header>
<h1>同一动作，换人和换库后还认得准吗？</h1>
<p>统一为五类，三库分别训练相同的三轴学生。固定 600 步，四折按人留出，六个种子。选择一个动作，在同一口径下比较。</p>
<div class="controls"><nav aria-label="选择动作" id="nav"></nav><small>人员等权　·　硬标签训练</small></div>
<div id="view" aria-live="polite"></div>
<div class="foot">上下楼合并。KU-HAR 记录跑步，另两库记录慢跑。三库的人员、设备、重力处理与样本量不同。区间按人员和配对种子重抽，条件于固定划分与拟合。外库只做冻结推理。<br>助手运行的先导研究　·　<a href="results/actions.csv">各动作原表</a>　<a href="results/late.csv">训练后段</a>　<a href="results/transfer.csv">换库明细</a>　<a href="README.md">研究报告</a>　<a href="mechanism.md">蒸馏与动作误报</a></div>
</main>
<script>
const db=__PAYLOAD__;
const datasets={KU:'KU-HAR',MOT:'MotionSense',WISDM:'WISDM 手机'},actions={walk:'走路',stairs:'楼梯',run:'跑步 / 慢跑',sit:'坐',stand:'站'};
const ds=Object.keys(datasets),num=(v,n=2)=>Number(v).toFixed(n),sgn=(v,n=2)=>(v>0?'+':'')+num(v,n);
const view=document.getElementById('view'),nav=document.getElementById('nav');
const table=(heads,rows)=>'<div class="scroll"><table><thead><tr>'+heads.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
function chart(d,a,max){
const x=i=>36+79*i,y=v=>123-105*v/max;
let lines=[0,.5,1].map(k=>`<path d="M36 ${y(k*max)}H284" stroke="#d7e3df"/><text x="30" y="${y(k*max)+4}" text-anchor="end">${num(k*max,2)}</text>`).join('');
const traces=['train','held'].map((s,j)=>{
const color=['#006c63','#a95320'][j],post=db.curves.filter(v=>v.action===a&&v.ds===d&&v.split===s).sort((a,b)=>Number(a.point)-Number(b.point));
return `<polyline stroke="${color}" fill="none" stroke-width="2.5" points="${post.map((v,i)=>x(i)+','+y(v.NLL)).join(' ')}"/>`+post.map((v,i)=>`<circle cx="${x(i)}" cy="${y(v.NLL)}" r="4" fill="${color}"><title>${j?'留出人':'训练人'} 第 ${v.point} 步，NLL ${num(v.NLL,4)}</title></circle>${j?`<text x="${x(i)}" y="142" text-anchor="middle">${v.point}</text>`:''}`).join('');
}).join('');
return `<svg viewBox="0 0 298 151" role="img" aria-label="${datasets[d]}训练与留出人的负对数似然随训练步数变化" fill="#516568" font-size="11">${lines}${traces}</svg>`;
}
function render(a){
for(let btn of nav.children)btn.setAttribute('aria-pressed',btn.dataset.a===a?'true':'false');
const get=d=>db.main.find(v=>v.ds===d&&v.action===a);
const ymax=Math.max(.05,Math.ceil(10*Math.max(...db.curves.filter(v=>v.action===a).map(v=>v.NLL)))/10);
const first=ds.map(d=>{
 const v=get(d),bars=db.people[d+a];
 return `<article><div class="head"><h3>${datasets[d]}</h3><small>${v.people} 人</small></div>
 <div class="score">${num(v.mean)}<span>%</span></div><div class="sub">召回率　95% 区间 ${num(v.low)}–${num(v.high)}</div>
 <div class="pair"><div><small>精确率</small><b>${num(v.precision)}%</b></div><div><small>F1</small><b>${num(v.F1)}</b></div></div>
 <div>最常误报为 <b>${actions[v.mistake]}</b>　${num(v.rate)}%</div>
 <div class="strip" aria-label="每人的召回率从低到高">${bars.map(n=>`<div title="召回率 ${num(n)}%" style="height:${n}%"></div>`).join('')}</div>
 <small>每条一人，按召回排序　中位数 ${num(v.median)}%</small></article>`
}).join('');
const learning=ds.map(d=>{
 const v=get(d),m=db.errors.find(v=>v.ds===d&&v.action===a);
 return `<article><h3>${datasets[d]}</h3>${chart(d,a,ymax)}
 <div class="sub">300 → 600 步 · 留出人</div>
 <div>召回率　${num(v.recall300)} → ${num(v.mean)}%</div>
 <div>损失　　${num(v.nll300,3)} → ${num(v.NLL,3)}</div>
 <div class="note">训练损失变化 ${sgn(m.train,3)}，留出损失变化 <b class="${m.mean>0?'hot':''}">${sgn(m.mean,3)}</b>。留出损失上升的折有 ${m.folds_up}/4，种子有 ${m.seeds_up}/6。</div></article>`
}).join('');
const comparison=ds.map(d=>{let v=get(d);return [datasets[d],num(v.train),num(v.seen),num(v.mean),sgn(v.seen-v.mean)]});
const trans=ds.map(s=>[datasets[s],...ds.map(t=>{
 const v=db.switch.find(x=>x.source===s&&x.target===t&&x.action===a);
 return s===t?`<strong>${num(v.recall)}%</strong> <em>本库</em>`:`${num(v.recall)}% <em>（${sgn(v.mean)}）</em>`
})]);
const miss=ds.map(s=>[datasets[s],...ds.map(t=>{
 const v=db.switch.find(x=>x.source===s&&x.target===t&&x.action===a);
 return v.rate<=.005?'—':actions[v.mistake]+' '+num(v.rate)+'%'
})]);
view.innerHTML=`<section><h2>01　${actions[a]}，各库留出人表现</h2>
 <p>召回率以真实动作作分母，精确率以报出该动作作分母。先在每人每种子计算，再取平均。</p>
 <div class="cards">${first}</div></section>
 <section><h2>02　同一个人，被模型见过和没见过时</h2><p>固定评分窗，比较训练时见过这个人的三个折与完全排除这个人的一个折。</p>
 ${table(['数据集','训练人原窗 %','见过此人的评分窗 %','未见此人的评分窗 %','差距（百分点）'],comparison)}
 <p class="note">见过这个人的模型可能还见过原窗或重叠窗。这列只用来观察拟合差距。训练人和留出人有差距，不足以单独证明训练过久。</p></section>
 ${['walk','stairs'].includes(a)?`<section><h2>走路反复报成楼梯，改判决界限能解决吗？</h2>
 <p>MotionSense 有三人在试次组 A 把超过一半的走路窗报成楼梯。用 A 的本人真标签定界限，再看试次组 B。排序率表示从 B 中各取一个走路和楼梯窗，模型把楼梯排在更像楼梯一侧的概率。</p>
 ${table(['人员','A 走路报楼梯 %','B 排序率 %','走路召回 %','楼梯召回 %','两类平均 %'],db.diagnosis.map(d=>[d.person+' 号',num(d.prior_WS),num(d.AUC),...['walk','stairs','balanced'].map(k=>num(d[k])+' → '+num(d[k+'_cal']))]))}
 <div class="box">21 号的走路召回大幅改善，楼梯仍全对。19 号的走路召回也上升，但楼梯召回损失超过一半。只看走路一列会漏掉这项代价。</div>
 <p class="note">箭头前后均在 B 组评分。全体 24 人中，18 人两类平均召回上升，4 人下降，2 人持平。交换两组后只有 11 人上升。这是有标签的事后诊断，不能计入未见用户成绩。<a href="results/boundary_people.csv">逐人结果</a></p></section>`:''}
 <section><h2>03　继续训练，留出人的错误会更严重吗？</h2>
 <p>负对数似然（NLL）越低越好。训练损失下降、留出损失上升时，需结合识别率和各折变化判断过拟合风险。</p>
 <div class="legend"><span><i class="key" style="background:#006c63"></i>训练人原窗</span><span><i class="key" style="background:#a95320"></i>留出人</span><span>横轴为更新步数　·　同动作三库共用纵轴</span></div>
 <div class="cards">${learning}</div>
 ${a==='walk'?`<div class="box">训练到第 600 步时，走路召回不到一半的 15 人中，有 14 人在第 300 步已经低于一半。例外是 WISDM 的 1626 号。按终点回看只作描述。</div>
 <details><summary>查看这 15 人的训练过程和走路与楼梯的排序率</summary>
 <p class="note">左侧三列是各步的五类走路召回率。右侧四列是同一批走路与楼梯窗的排序率，合并各段录制，限制到传感器对齐窗。用原输出分数或按相同方法从学生特征、三轴和六轴摘要中读出，均以百分比表示。每人取六个种子的均值。</p>
 ${table(['库与人员','150 步','300 步','600 步','原输出','学生特征','三轴摘要','六轴摘要'],db.weak.map(v=>[datasets[v.ds]+' '+v.person,...['150','300','600','AUC_output','AUC_hidden','AUC_A','AUC_X'].map(k=>num(v[k]))]))}
 <p class="note">19 号的两次录制合在一起时还包含跨试次配对，所以这里的排序率和上面只看 B 组的结果不同。<a href="results/walk_people.csv">完整 90 人数据</a></p></details>`:''}</section>
 <section><h2>04　换一套录制，还能认出${actions[a]}吗？</h2>
 <p>行是训练库，列是评分库。每列都是同一批人。括号为相对该列本库模型的召回率变化，单位为百分点。</p>
 ${table(['训练库 ↓　评分库 →',...Object.values(datasets)],trans)}
 <div style="margin-top:20px"><b>最常误报的动作及误报率</b></div>
 ${table(['训练库 ↓　评分库 →',...Object.values(datasets)],miss)}
 <div class="box">只看召回率可能把“总是报这个动作”误当成迁移成功。外库的精确率和 F1 需一起看。</div>
 ${table(['精确率 / F1',...Object.values(datasets)],ds.map(s=>[datasets[s],...ds.map(t=>{let v=db.switch.find(x=>x.source===s&&x.target===t&&x.action===a);return num(v.precision)+' / '+num(v.F1)})]))}</section>`;
}
for(const a of Object.keys(actions)){
 const b=document.createElement('button');b.textContent=actions[a];b.dataset.a=a;b.type='button';b.onclick=()=>{history.replaceState(null,'','#'+a);render(a)};nav.append(b)
}
render(Object.hasOwn(actions,location.hash.slice(1))?location.hash.slice(1):'walk');
</script></body></html>"""

if __name__ == "__main__":
    (HERE / "index.html").write_text(PAGE.replace("__PAYLOAD__", data()), encoding="utf-8")
