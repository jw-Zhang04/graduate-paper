"""Offline reading copy of the three-classification studies and event counts."""
from pathlib import Path
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
CN = dict(walk="走路",run="跑步",jog="慢跑",stairs="楼梯",up="上楼",down="下楼",sit="坐",
          stand="站",lie="躺",stand_sit="反复站坐",lie_stand="反复躺站",talk_stand="站立或走动交谈",
          talk_sit="坐着交谈",pick="捡物",jump="跳跃",pushup="俯卧撑",situp="仰卧起坐",
          backward="倒走",circle="绕圈走",pingpong="乒乓球",typing="打字",teeth="刷牙",
          soup="喝汤",chips="吃薯片",pasta="吃意面",drinking="饮水",sandwich="吃三明治",
          kicking="踢球",catch="接球",dribbling="运球",writing="写字",clapping="拍手",folding="叠衣")
DS = dict(KU="KU-HAR",MOT="MotionSense",WISDM="WISDM 手机",Wrist="WISDM 腕表")
names = ["walk","run","stairs","sit","stand"]
fam = {**CN,"run":"跑／慢跑"}


def read(file):
    return pd.read_csv(OUT/(file+".csv"))


def start(headers):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'


def row(items):
    return '<tr>'+''.join('<td>'+str(x)+'</td>' for x in items)+'</tr>\n'


end = '</tbody></table></div>'
def bar(x):
    return f'<span class="bar" style="--width:{x:.2f}%">{x:.1f}%</span>'


def build():
    a = read("recognition").query("arm=='CE'")
    er = read("mistakes").query("arm=='CE'")
    main = read("common").query("arm=='CE'").set_index("activity")
    edges = read("common_mistakes").query("arm=='CE'").set_index(["activity","pred"])
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>哪些动作容易认错？</title><style>
*{box-sizing:border-box}body{font:16px/1.65 "Microsoft YaHei",sans-serif;color:#183445;background:#f3f6f6;margin:0}
main{max-width:1020px;margin:auto;padding:32px 16px 72px}h1,h2,h3{line-height:1.35}h2{margin-top:44px}
h1{font-size:clamp(26px,5vw,40px)}p{max-width:860px}a,summary,b{color:#0a685f}nav{display:flex;gap:22px;flex-wrap:wrap}
.scroll{overflow:auto;border:1px solid #dce5e4;border-radius:10px;margin:14px 0;background:white}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:15px;white-space:nowrap}
td,th{padding:10px 14px;text-align:right;border-bottom:1px solid #e7eded}th{color:#556a76;background:#eaf1f2}
td:first-child,th:first-child{text-align:left;font-weight:bold;position:sticky;left:0;background:white}
.bar{display:block;min-width:88px;padding:2px 5px;background:linear-gradient(to right,#d3eee6 var(--width),transparent var(--width))}
details{margin:15px 0;padding:12px 14px;background:white;border-radius:10px}
summary{cursor:pointer;font-size:17px;font-weight:bold}small{color:#4c6673}strong{color:#934219}
</style><main><small>轻量人体活动识别　/　动作分析</small>
<h1>哪些动作容易认错？</h1>
<nav><a href="#core">五类对齐</a><a href="#full">各库全部动作</a><a href="#wear">手机与腕表</a><a href="#time">真实切换</a></nav>
<h2 id="core">01　把三个库的同类动作放在一起</h2>
<p>原硬标签学生的留人预测。先在人内平均六个种子，再按人、按库等权。合并上下楼和跑步家族时同步改写真值与预测。下表为每种真实动作的判对率，合并后的楼梯不计上下方向错误。</p>"""
    html += start(["真实动作","KU-HAR","MotionSense","WISDM 手机","三库等权"])
    for y in names:
        sub = a[(a.source=="common")&(a.activity==y)].set_index("ds")
        html += row([fam[y]]+[bar(sub.loc[d,"recall"]) for d in ("KU","MOT","WISDM")]+[bar(main.loc[y,"recall"])])
    html += end+'<h3>错误流向</h3><p>每行合计 100%（舍入前）。绿色表示判对，橙色越深表示该方向的误判越多。</p>'
    html += start(["真实 ↓　预测 →"]+[fam[y] for y in names])
    for y in names:
        cells = []
        for p in names:
            x = main.loc[y,"recall"] if y==p else edges.loc[(y,p),"error"]
            color = "#c9ebe1" if y==p else f"rgba(235,143,77,{min(.7,x/28):.3f})"
            cells.append(f'<td style="background:{color}">{x:.2f}%</td>')
        html += f'<tr><td>{fam[y]}</td>'+''.join(cells)+'</tr>'
    html += end+"""<h2 id="full">02　扩展到原库的全部动作</h2>
<p>独立重训硬标签学生，按原标签评分。点开各库，按判对率从低到高查看。最常见的错法也以该真实动作的全部窗口为分母。不同活动的可用人数可能不同。</p>"""
    for ds,label in DS.items():
        sub = a[(a.source=="full")&(a.ds==ds)].sort_values("recall")
        html += f'<details open><summary>{label}　·　{len(sub)} 类</summary>'
        html += start(["动作","人数","窗口","判对率","个人中位数","第一误判方向","第二误判方向"])
        for r in sub.itertuples():
            top = er[(er.ds==ds)&(er.source=="full")&(er.activity==r.activity)].nlargest(2,"error")
            html += row([CN[r.activity],r.people,f"{int(r.windows):,}",bar(r.recall),f"{r.median:.1f}%"]+
                        [f"{CN[i.pred]} {i.error:.1f}%" if i.error else "—" for i in top.itertuples()])
        html += end+'</details>'
    html += """<h2 id="wear">03　同一个人做同一动作，换个采集位置</h2>
<p>WISDM 仅配对两端都有记录的人员与动作。两端分别训练，按人比较，未对齐单窗时刻。差值为腕表减手机，单位为百分点。</p>"""
    html += start(["动作","配对人数","手机","腕表","差值","腕表更高人数"])
    for r in read("sensors").sort_values("delta",ascending=False).itertuples():
        html += row([CN[r.activity],r.people,bar(r.phone),bar(r.watch),f"{r.delta:+.1f}",r.watch_better])
    html += end+"""<h2 id="time">04　动作真的发生切换时</h2>
<p>独立的 OPPORTUNITY 三人先导研究。硬标签模型连续三次报出新类算确认，到下一次切换或 5 秒时停止。提前报出指边界前一秒内已确认过新类，可与漏检重合。小样本方向仅供查看。</p>"""
    html += start(["标注方向","人数","事件","1 秒内确认","漏检","提前报出"])
    events = read("transitions_all").query("method=='ce_end'").sort_values("events",ascending=False)
    for r in events.itertuples():
        html += row([CN[r.old]+" → "+CN[r.new],int(r.people),int(r.events),bar(r.by_one_second),f"{r.missed:.1f}%",f"{r.early:.1f}%"])
    html += end+'<p><small>事件数按唯一事件计，比例平均三次训练。前三库的误判方向不代表真实动作切换。</small></p></main></html>'
    assert html.count("<table>")==8 and html.count("</table>")==8 and "nan%" not in html
    (HERE/"index.html").write_text(html,encoding="utf-8")


if __name__=="__main__":
    build()
