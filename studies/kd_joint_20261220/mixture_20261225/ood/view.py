"""Standalone local explorer. Run distribution.py first."""
from pathlib import Path
import pandas as pd

p=Path(__file__).resolve().parent
data=pd.read_csv(p/"cell_distribution.csv")
split=pd.read_csv(p/"splits.csv")
assert len(data)==4*5*20 and len(split)==16
page="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>四库五动作 · 训练分布</title>
<style>
*{box-sizing:border-box} body{background:#f4f6f4;color:#172e32;margin:0;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1060px;margin:auto;padding:32px 20px 44px} header{display:flex;align-items:baseline;gap:18px;flex-wrap:wrap}
h1{font-size:26px;margin:6px 0} h2{font-size:17px;margin:0 0 10px} p{margin:7px 0 12px;color:#495e62}
label,button,select{font:inherit}select,button{color:#12474a;background:white;cursor:pointer;border:1px solid #bbcacc;border-radius:7px;padding:7px 11px}
button[aria-pressed=true]{background:#115856;color:#fff;border-color:#115856}
nav{display:flex;gap:7px;flex-wrap:wrap;margin:12px 0}section{background:white;border:1px solid #dce2e0;border-radius:12px;padding:17px;margin:14px 0}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap}
th,td{padding:9px 12px;border:2px solid white}th{font-size:14px;background:#f1f4f3}th:first-child{text-align:left}
td{font-size:17px;font-weight:600}small{display:block;font-weight:400;font-size:13px;color:#435963}
tr:last-child,td:last-child{background:#edf1ee}#remark{min-height:32px}#cohort td{font-weight:400;font-size:14px;border-bottom:1px solid #e2e8e4}
a{color:#126861}#tabs{margin:15px 0}strong{color:#0c625d}@media(max-width:720px){main{padding:15px 9px}section{padding:10px}h1{font-size:22px}td,th{padding:8px}}
</style>
<main>
<header><h1>四库五动作 · 训练分布</h1><span>112 人　41,423 个双流候选窗</span></header>
<p>每折整人留出，轮流使用另外三折训练。选择外折和训练方式，再切换要看的数量。</p>
<nav>
<label>外折 <select id="fold"><option>0</option><option>1</option><option>2</option><option>3</option></select></label>
<label>训练方式 <select id="mode"><option value="weight/equal">全量遍历 · 均衡损失</option><option value="sample/equal">实际抽样 · 均衡配额</option><option value="weight/walk80">全量遍历 · 走路损失 80%</option><option value="sample/walk80">实际抽样 · 走路配额 80%</option><option value="weight/WISDM80">全量遍历 · WISDM 损失 80%</option></select></label>
</nav>
<section><h2 id="status"></h2><nav id="tabs"></nav>
<div class="scroll"><table id="counts"></table></div>
<p id="remark" aria-live="polite"></p>
<small>大数字为次数或份额，下方是占全表的比例。颜色越深，该格的份额越大。切换到损失时，下方改为与实际呈现份额的差，单位为百分点。</small>
</section>
<section><h2>这一折的人员和窗口</h2><div class="scroll"><table id="cohort"></table></div>
<p>库内训练占比的分母为该库符合条件的全部双流候选窗。外测使用独立的加速度评估索引，不能把训练窗和外测窗相加作分母。</p></section>
<p>每个动作窗为两秒。跑步含慢跑，楼梯合并上下楼。抽样允许同一个原窗多次出现。各随机种子使用相同的格内总配额。</p>
<a href="README.md">口径和结论</a>　<a href="cell_distribution.csv">下载全部格子</a>　<a href="sample_coverage.csv">分种子覆盖率</a>
</main>
<script>
const data=DATASET, splits=SPLITS, el=id=>document.getElementById(id);
const ds=['KU','MOT','WISDM','AICOS'], names=['KU-HAR','MotionSense','WISDM','AICOS-HAR'];
const act=['walk','run','sit','stand','stairs'], labels=['走路','跑步','坐','站','楼梯'];
const modes={eligible:'全库候选窗',train:'本折训练原窗',presentations:'六遍呈现次数',loss:'训练损失份额',held_out:'本折外测窗'};
const sum=(r,k)=>r.reduce((n,a)=>n+a[k],0), num=x=>x.toLocaleString('en-US'), pct=x=>(100*x).toFixed(2)+'%';
const head=a=>'<tr>'+a.map(x=>'<th>'+x+'</th>').join('')+'</tr>';
let key='train';
function render(){
 const h=Number(el('fold').value), mode=el('mode').value;
 const t=data.filter(a=>a.h===h && a.method+'/'+a.case===mode), sp=splits.filter(a=>a.h===h);
 const total=sum(t,key), max=Math.max(...t.map(a=>a[key])), loss=key==='loss';
 el('status').textContent='外折 '+h+'　训练 '+sum(sp,'train_people')+' 人 · '+num(sum(sp,'train_windows'))+' 窗　外测 '+sum(sp,'test_people')+' 人 · '+num(sum(sp,'test_windows'))+' 窗';
 for (const b of el('tabs').children) b.setAttribute('aria-pressed',b.value===key);
 function cell(r,plain){
   const n=sum(r,key),delta=100*(n-sum(r,'exposure'));
   const val=loss?pct(n):num(n);
   const note=loss?(delta>0.005?'+':'')+(Math.abs(delta)<0.005?0:delta).toFixed(2)+' 点':pct(n/total);
   return '<td style="background:'+(plain?'#edf1ee':'rgba(21,154,137,'+(.03+.29*n/max)+')')+'">'+val+'<small>'+note+'</small></td>'
 }
 el('counts').innerHTML=head([modes[key],...labels,'总计'])+[...ds,''].map((d,i)=>{
    const r=d?t.filter(a=>a.source===d):t;
    return '<tr><th>'+(names[i]||'总计')+'</th>'+act.map(a=>cell(r.filter(x=>x.action===a),!d)).join('')+cell(r,true)+'</tr>'
 }).join('');
 el('cohort').innerHTML=head(['库','训练人数 / 纳入','训练占比','外测人数','训练窗 / 候选窗','库内训练占比','外测窗'])+sp.map((a,i)=>'<tr><th>'+names[i]+'</th>'+[a.train_people+' / '+a.people,pct(a.train_people/a.people),a.test_people,num(a.train_windows)+' / '+num(a.pool_windows),pct(a.train_windows/a.pool_windows),num(a.test_windows)].map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('');
 const w=t.filter(x=>x.source==='WISDM'),walk=t.filter(x=>x.action==='walk');
 el('remark').textContent='当前训练中，WISDM 占呈现 '+pct(sum(w,'exposure'))+'、占损失 '+pct(sum(w,'loss'))+'。走路占呈现 '+pct(sum(walk,'exposure'))+'、占损失 '+pct(sum(walk,'loss'))+'。';
}
for(const [k,v] of Object.entries(modes)){
 const b=document.createElement('button');b.textContent=v;b.value=k;b.onclick=()=>{key=k;render()};el('tabs').append(b);
}
el('fold').onchange=el('mode').onchange=render;render();
</script></html>"""
fields=["h","source","action","method","case","eligible","train","presentations","exposure","loss","held_out"]
page=page.replace("DATASET",data[fields].to_json(orient="records")).replace("SPLITS",split.to_json(orient="records"))
(p/"distribution.html").write_text(page,encoding="utf-8")
