"""从排水板真空联合堆载和水泥搅拌桩加密断面的正式计算结果重建离线查看器。
运行 python build_viewer.py，仅依赖 NumPy。界面和差分编码沿用同报告
biot 查看器。CSV 保存精确时程，NPZ 场按 0.001 mm 和 0.001 kPa 四舍五入。
"""
import base64
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def pack(a, scale):
    v = np.rint(a.astype(float) * scale).astype(np.int64)
    d = np.diff(v, axis=0, prepend=np.zeros_like(v[:1])).ravel()
    u = (2 * d) ^ (d >> 63)
    b = bytearray()
    for n in u.tolist():
        while n > 127:
            b.append(128 | (n & 127))
            n >>= 7
        b.append(n)
    return dict(rows=a.shape[1], cols=a.shape[2], scale=scale,
                data=base64.b64encode(b).decode("ascii"))



COLUMNS={
    'day':'开工后天数','month':'开工后月数','jump':'瞬时加载后标志','height_m':'名义填高（m）',
    'q0_kPa':'路中竖向荷载（kPa）','total_kN_m':'全断面外载（kN/m）','vacuum_kPa':'等效真空度（kPa）',
    's0_mm':'路中地表累计沉降（mm）','s18_mm':'路肩地表累计沉降（mm）',
    'p10_kPa':'路中深10m超孔压（kPa）','p19_kPa':'路中深19m超孔压（kPa）','ux_toe_mm':'坡脚水平位移（mm）',
    'center_post_mm':'路中地表工后增量（mm）','edge_post_mm':'路肩地表工后增量（mm）',
    'max_post_mm':'路面范围内地表工后最大增量（mm）','xmax_m':'最大增量横距（m）','min_post_mm':'路面范围内地表工后最小增量（mm）'}
FILES={'pvd':(ROOT.parent/'equal'/'vac_time','方案一  排水板真空联合堆载与轻质填筑'),
       'mix':(ROOT/'fe_mix_final','方案二  水泥搅拌桩 1.50 m 桩距')}
# Keep both models at the same daily construction anchors, plus all actual load jumps.
DAYS=set(range(0,731,7))|set(range(365,566,8))|set(range(170,235,8))|{
    12,32,70,160,170,234,383,414,445,481,505,585,614,623,624,634,654,685,699,700,716,717,725,730}
DAYS.update(round(365*m/12) for m in range(1,25))
def read_case(name,export):
    path,caption=FILES[name]
    with path.with_suffix('.csv').open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    for i,r in enumerate(rows):
        before=float(r['month'])<24
        phase='通车前' if r['month']=='24.0' and r['jump']=='0' else (
            '通车后' if r['month']=='24.0' else '突加后' if int(r['jump']) else
            '突加前' if i+1<len(rows) and r['month']==rows[i+1]['month'] else '常规步')
        export.append([caption,phase]+['' if before and (k.endswith('_post_mm') or k=='xmax_m')
            else r.get(k,'') for k in COLUMNS])
    cols = {"m": "month", "p": "p10_kPa", "s": "s0_mm", "edge": "s18_mm",
            "post": "max_post_mm", "xpost": "xmax_m", "height": "height_m",
            "q": "q0_kPa", "jump": "jump", "lo": "min_post_mm",
            "cp": "center_post_mm", "ep": "edge_post_mm"}
    cols["day"]="day"
    if name=="pvd":cols["v"]="vacuum_kPa"
    result = {k: [float(r[c]) for r in rows] for k, c in cols.items()}
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        t, jump = data["month"], data["jump"]
        assert np.array_equal(t, result["m"]) and np.array_equal(jump, result["jump"])
        assert t[0]==0 and t[-1]==144 and np.all(np.diff(t)>=0)
        assert np.array_equal(jump[1:], np.diff(t) == 0)
        assert np.array_equal(data["x"], np.arange(0, 75.5, .5))
        assert np.array_equal(data["z"], np.arange(0, 20.5, .5))
        pres, soil = data["p"], data["settlement_mm"]
        assert np.all(np.isfinite(pres)) and np.all(np.isfinite(soil))
        assert pres.shape == (len(t), 21, 76) and soil.shape == (len(t), 41, 151)
        ref, = np.flatnonzero((t == 24) & (jump == 0))
        surf = soil[:, 0, :37].astype(float)
        change = surf[ref:] - surf[ref]
        for field, values in ((surf[:, 0], result["s"]), (surf[:, -1], result["edge"]),
                              (pres[:, 10, 0], result["p"]),
                              (change.max(axis=1), result["post"][ref:]),
                              (change.min(axis=1), result["lo"][ref:])):
            np.testing.assert_allclose(field, values, atol=.00015, rtol=0)
        selected = np.flatnonzero([(round(day) in DAYS or month>=24 or abs(day-round(day))>1e-6)
                                   for day,month in zip(result['day'],t)])
        assert set(np.flatnonzero(jump))<=set(selected)
        result={k:[values[n] for n in selected] for k,values in result.items()}
        result['day']=[round(v,6) for v in result['day']]
        result['m']=[round(v,9) for v in result['m']]
        result["z0"]=0
        result["ref"]=int(np.flatnonzero(selected==ref)[0])
        result["pressure"]=pack(pres[selected],1000)
        result["settlement"]=pack(soil[selected],1000)
    return result


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">
<title>排水板与搅拌桩 · 等效地基固结时程</title>
<style>
:root{--ink:#173744;--mute:#55717b;--green:#056b64;--orange:#ad531f;--line:#d6e0df;--paper:#fff;--ground:#f1f5f4}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--ground);font:14px/1.55 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{color:#fff;background:linear-gradient(110deg,#12343e,#154e50)}
.wrap{width:min(1220px,94%);margin:auto}
header .wrap,.row,.btns,.control,.keys,.charthead,.legend,.headnote{display:flex;align-items:center;gap:12px}
header .wrap,.row,.charthead{justify-content:space-between;flex-wrap:wrap}
header .wrap{padding:23px 0 25px}
h1,h2,p{margin:0}
h1{font-size:clamp(23px,2.3vw,32px);font-weight:630;letter-spacing:.02em}
h2{font-size:17px;font-weight:650}
.headnote{color:#b3d9d7;font-size:12px;font-weight:500;letter-spacing:.1em;margin-bottom:4px}
.brand{display:flex;align-items:center;gap:17px}
.switch{display:flex;align-items:stretch;padding:3px;border-radius:10px;background:#edf3f3;gap:3px}
header .switch{background:#092d3690;box-shadow:0 0 0 1px #fff2}
button,select{font:inherit;line-height:1.4;white-space:nowrap;cursor:pointer;color:var(--ink);border-radius:7px;background:#fff;border:1px solid #cfdcda;padding:7px 12px}
button:hover,select:hover{background:#e6f1f0;border-color:#8fbcb6}
button:disabled{opacity:.42;cursor:default}
:focus-visible{outline:3px solid #cc7729;outline-offset:2px}
.switch button{background:none;border:0;color:#43606c;font-weight:550;padding:7px 17px}
.switch button[aria-pressed=true]{background:#fff;color:var(--green);box-shadow:0 1px 4px #17374420}
header .switch button{color:#cae2df;padding:10px 12px}
header .switch button[aria-pressed=true]{background:#e0f3ed;color:#16483e}
main{padding:16px 0}
.panel{background:var(--paper);border:1px solid var(--line);border-radius:13px;padding:18px 23px;box-shadow:0 2px 4px #112f3503}
.stats{display:grid;grid-template-columns:repeat(4,1fr);padding:0 0 16px;border-bottom:1px solid var(--line)}
.stat{padding:0 8%}
.stat:first-child{padding-left:0}
.stat:last-child{padding-right:0}
.stat+.stat{border-left:1px solid var(--line)}
.stat span,.muted,.keys,.charthead small,footer,.note{font-size:13px;color:var(--mute)}
.stat strong{display:inline-block;font-size:clamp(24px,2.3vw,32px);line-height:1.4;font-weight:620;letter-spacing:-.03em}
.stat small{margin-left:6px;color:var(--mute);font:500 13px/1.4 system-ui}
.stat .val{white-space:nowrap}
.stat .detail{font-size:12px;color:var(--mute)}
.teal{color:var(--green)}.rust{color:var(--orange)}
.control{margin-top:16px;gap:16px}
.btns{gap:5px}
.btns button{padding:7px 11px;height:36px}
#play{display:flex;justify-content:center;align-items:center;gap:5px;background:var(--green);border-color:var(--green);color:#fff;min-width:78px}
#play:hover{background:#004f4a}
#stamp{min-width:170px;line-height:1.5}
#stamp b{font-size:16px}
#stage{color:var(--green);font-size:12px}
.slider{flex:1;min-width:145px;display:flex;flex-direction:column;justify-content:center}
input[type=range]{width:100%;margin:0;cursor:pointer;accent-color:var(--green);height:20px}
.range-labels{display:flex;justify-content:space-between;font-size:11px;color:var(--mute)}
.keys{margin-top:12px;gap:6px;flex-wrap:wrap}
.keys button{padding:4px 10px;color:var(--mute);font-size:12px}
.keys button[aria-pressed=true]{color:#06594f;background:#e6f3ef;border-color:#72b1a7}
.hint{margin-left:auto;font-size:12px;color:var(--mute)}
.map,.charts,.footnotes{margin-top:14px}
.map{padding-bottom:14px}
.map h2{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
.map h2 span{font-weight:400;font-size:13px;color:var(--mute)}
canvas{width:100%;height:216px;display:block;cursor:crosshair}
#section{height:clamp(275px,31vw,410px);margin:5px 0}
.legend{flex-wrap:wrap;justify-content:space-between;gap:8px}
.colorblock{display:flex;gap:16px;align-items:center;flex:1;min-width:235px}
#unit{font-size:12px}
#scale{width:min(400px,70%)}
#ramp{height:9px;border-radius:2px}
#ticks{position:relative;height:18px;font-size:11px;color:var(--mute)}
#ticks span{position:absolute;transform:translateX(-50%);white-space:nowrap}
#read{font-size:13px;background:#f0f5f4;padding:5px 11px;border-radius:5px}
.note{line-height:1.7;margin-top:10px;font-size:12px}
.charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.charthead{gap:5px}
.charthead strong{font:600 17px system-ui;white-space:nowrap}
.charthead h2{font-size:16px}
.charts .panel{padding-bottom:10px}
.footnotes{font-size:13px;color:#385865;line-height:1.8;padding:14px 19px;background:#e3edeb;border-radius:10px}
.footnotes p+p{margin-top:4px}
#caution{color:#8c421b}
footer{padding:0 0 20px;font-size:12px}
@media(max-width:860px){
 .stats{grid-template-columns:1fr 1fr;gap:12px 0}.stat:nth-child(3){padding-left:0;border-left:0}
 .control{flex-wrap:wrap;gap:10px}.slider{order:5;flex-basis:100%}#stamp{flex:1;min-width:115px}
 .hint{flex-basis:100%;margin-top:3px}.charts{grid-template-columns:1fr}.panel{padding:15px}
 .legend{display:block}#read{margin-top:8px}.brand{gap:8px}header .wrap{padding:18px 0}.brand svg{width:42px}
 #section{height:clamp(255px,42vw,335px)}.map h2 span{font-size:12px}.charthead h2{font-size:15px}
}
@media(max-width:520px){
 .headnote{font-size:11px}.brand svg{display:none}.wrap{width:94%}main{padding-top:10px}
 .panel{padding:12px}.stat{padding:0 4%}.stat .detail{font-size:11px}.stat span,.stat small{font-size:12px}
 button,select{padding:7px 8px}.btns button{padding:6px 8px}#play{min-width:61px}.control{gap:6px}#stamp{flex-basis:100%;display:flex;align-items:center;gap:10px}select{margin-left:auto}
 .keys{gap:4px}.keys button{padding:4px 7px}.note{font-size:12px}
 .switch button{padding:7px 9px}header .switch button{font-size:12px;padding:8px 6px}header .switch{flex-wrap:wrap}.map .switch{flex-wrap:wrap}.colorblock{gap:22px}#scale{width:65%}
 .footnotes{padding:11px 14px}.charts .panel{padding-bottom:4px}#read{font-size:12px}
}
@media print{body{background:white}.panel{break-inside:avoid;box-shadow:none}header{print-color-adjust:exact}.keys,.btns,.slider,select{display:none}.charts{grid-template-columns:1fr 1fr}}
</style>
</head>
<body>
<header>
<div class="wrap">
 <div class="brand">
 <svg width="60" height="54" viewBox="0 0 60 54" fill="none" stroke="#b4dcd5" stroke-width="1.8" aria-hidden="true">
 <path d="M3 19h54M10 18 21 8h18l11 10M8 23h44M13 24v21m11-21v21m12-21v21m11-21v21M3 45h54"/>
 <path d="M5 32h50M5 37h50" stroke="#85bcb2" stroke-dasharray="3 3"/><path d="M20 5h20" stroke="#f1bd7d" stroke-width="3"/></svg>
 <div><div class="headnote">高等基础工程学　/　高速公路地基处理初步设计</div><h1>地基沉降与超孔隙水压力</h1></div>
 </div>
 <div class="switch" role="group" aria-label="选择地基方案">
 <button id="pvd" aria-pressed="true">方案一　排水板联合预压</button><button id="mix" aria-pressed="false">方案二　水泥搅拌桩</button>
 </div>
</div>
</header>
<noscript><p>请在支持 JavaScript 的浏览器中打开此离线文件。</p></noscript>
<main class="wrap">
<section class="panel" aria-label="当前时步">
 <p id="caution" style="padding:0 0 12px;font-size:13px"></p>
 <div class="stats">
  <div class="stat"><span id="centerLabel">路中地表累计沉降</span><div class="val"><strong id="center" class="teal"></strong><small>mm</small></div><div class="detail" id="soilDetail"></div></div>
  <div class="stat"><span id="postLabel">地表工后最大增量</span><div class="val"><strong id="post" class="teal"></strong><small>mm</small></div><div class="detail" id="postDetail"></div></div>
  <div class="stat"><span>路中 10 m 深超孔压</span><div class="val"><strong class="rust" id="p10"></strong><small>kPa</small></div><div class="detail">相对静水压力，吸力为负</div></div>
  <div class="stat"><span>路中竖向总荷载</span><div class="val"><strong id="sumLoad"></strong><small>kPa</small></div><div class="detail" id="loads"></div></div>
 </div>
 <div class="control">
   <div id="stamp"><b id="time"></b><div id="stage"></div></div>
   <div class="btns"><button id="prev" aria-label="上一个计算时步" title="上一步">◀</button><button id="play">▶ 播放</button><button id="next" aria-label="下一个计算时步" title="下一步">▶</button></div>
   <div class="slider">
    <input type="range" min="0" step="1" id="step" aria-label="计算时步">
    <div class="range-labels"><span>开工</span><span id="count"></span><span>第 144 月</span></div>
   </div>
   <select id="speed" aria-label="播放速度"><option value="360">慢速</option><option value="175" selected>常速</option><option value="70">快速</option></select>
 </div>
 <nav class="keys" aria-label="跳至关键时刻">
   <button data-m="0">开工</button>
   <button data-d="32" data-case="pvd">垫层完成</button><button data-d="70" data-case="pvd">启泵</button>
   <button data-d="160" data-case="pvd">真空达标</button><button data-d="234" data-case="pvd">持载开始</button>
   <button data-d="445" data-case="pvd">卸载前</button><button data-d="481" data-case="pvd">卸载完成</button>
   <button data-d="505" data-case="pvd">补高完成</button><button data-d="585" data-case="pvd">轻质填筑完成</button>
   <button data-d="634" data-case="pvd">基层完成</button><button data-d="725" data-case="pvd">面层完成</button>
   <button data-d="365" data-j="1" data-case="mix">首层垫层</button><button data-d="373" data-j="1" data-case="mix">垫层完成</button>
   <button data-d="565" data-j="1" data-case="mix">填筑完成</button><button data-m="20.5" data-j="1" data-case="mix">补高</button>
   <button data-m="23" data-j="1" data-case="mix">铺面</button>
   <button data-m="24">通车前</button><button data-m="24" data-j="1">通车后</button>
   <button data-m="36">运营 1 年</button><button data-m="84">运营 5 年</button><button data-m="144">运营 10 年</button>
   <span class="hint">滑块按帧排列。施工按周及关键日取帧，运营每半月一帧。</span>
 </nav>
</section>
<section class="map panel">
 <div class="row">
 <h2>右半幅土体剖面 <span id="extent"></span></h2>
 <div class="switch" role="group" aria-label="切换场量"><button id="pressure" aria-pressed="true">超孔压</button><button id="settlement" aria-pressed="false">累计沉降</button><button id="delta" aria-pressed="false">工后沉降差值</button></div>
 </div>
 <canvas id="section" role="img" aria-label="软土地基剖面场。移动指针或轻触以读取指定位置的数值。"></canvas>
 <div class="legend">
 <div class="colorblock"><b id="unit"></b><div id="scale"><div id="ramp"></div><div id="ticks"></div></div></div>
 <div id="read"></div>
 </div>
 <p id="mapNote" class="note"></p>
</section>
<div class="charts">
 <section class="panel"><div class="charthead"><h2 id="traceTitle"></h2><strong class="teal" id="sBadge"></strong></div><canvas id="sPlot" role="img" aria-label="路中累计沉降随时间变化"></canvas></section>
 <section class="panel"><div class="charthead"><h2>路中 10 m 深超孔压</h2><strong class="rust" id="pBadge"></strong></div><canvas id="pPlot" role="img" aria-label="路中十米深超孔隙水压力随时间变化"></canvas></section>
</div>
<div class="footnotes">
 <p><b>读图方法　</b>曲线横轴为开工后实际月数，浅色区为施工期。切换方案时保留同一时刻，无对应时刻则定位相邻计算日。点击曲线可定位时步。工后增量以第 24 月加车载前为零点，在路床宽度内（距路中 0～18 m）逐点相减后取地表最大值，包含通车瞬间的跳变。</p>

 <p><b>模型范围　</b>二维平面应变，按对称面取右半幅，软土厚 20 m。采用 Kratos GeoMechanics 的位移与孔压耦合单元，自编程序组装和时步求解。沉降向下为正，负值代表隆起。剖面按节点双线性插值，填土为轮廓示意。地基响应未叠加次固结、填料压密等分项，完整验算见报告。</p>
</div>
</main>
<footer class="wrap row"><span>课程设计　·　Biot 固结计算　·　基本网格 75 × 20 单元</span><span>场量已内嵌，逐步记录见等效地基时程表</span></footer>
<script id="data" type="application/json">__FIELD_DATA__</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const all=JSON.parse($('data').textContent);
const keys=Array.from(document.querySelectorAll('[data-m],[data-d]'));
const format=(x,n=2)=>(Math.abs(Number(x))<.5*10**(-n)?0:Number(x)).toFixed(n);
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
function phase(a,i){
  const m=a.m[i],d=a.day[i],after=a.jump[i],before=m===a.m[i+1];
  if(m===0)return '开工基准';
  if(m===24)return after?'施加车辆荷载后':'施加车辆荷载前';
  if(m>24)return '运营第 '+(m-24)+' 个月';
  if(scenario==='pvd'){
    for(const [end,stage] of [[11,'准备'],[32,'砂垫层施工'],[69,'排水板打设与密封'],[159,'逐级抽真空'],
      [169,'稳压观测'],[233,'真空下分级堆载'],[445,'真空联合堆载持压'],[480,'卸土并解除真空'],
      [505,'卸载后补高'],[585,'轻质填筑'],[613,'养护'],[634,'铺筑基层'],[716,'铺面前观测'],[725,'铺筑面层'],[730,'通车准备']])
        if(d<=end)return stage;
  }
  if(after||before){
    const step=Math.round((d-365)/8)+1;
    const event=m===20.5?'补高':m===23?'铺面':step<=2?'第 '+step+' 层垫层':'第 '+(step-2)+' 层填筑';
    return event+(after?'后':'前');
  }
  return d<365?'成桩与检测':d<381?'垫层施工':d<565?'分层填筑':m<20.5?'填筑后观测':m<23?'补高后观测':'通车准备';
}
const palette={
  pressure:['#f5f8ef','#bce0de','#6cb6bc','#3381a0','#19476e'],
  settlement:['#fbf8e9','#f5d690','#e89d5a','#c65e3a','#87353a']
};
const scales={
  mix:{pressure:[-10,0,10,20,30,40],settlement:[-50,0,25,50,75,100],delta:[-6,0,6,12,18,24]},
  pvd:{pressure:[-70,-50,-30,-10,0,10],settlement:[-300,0,300,600,900,1200],delta:[-16,0,8,16,24,32]}
};
let scenario='pvd',kind='delta',model=all.pvd,index=model.m.length-1,timer=0,probe=[0,10];
const charts={}, raster=document.createElement('canvas');
let box, colors, scaleKey, requestedTime;
function unpack(field){
  if(field.arr)return;
  const s=atob(field.data), size=field.rows*field.cols, out=new Int32Array(size*model.m.length);
  let pos=0;
  for(let i=0;i<out.length;i++){
    let u=0,shift=0,c;
    do{
      if(pos>=s.length||shift>28)throw Error('场量数据不完整');
      c=s.charCodeAt(pos++);u|=(c&127)<<shift;shift+=7;
    }while(c&128);
    out[i]=(i>=size?out[i-size]:0)+((u>>>1)^-(u&1));
  }
  if(pos!==s.length)throw Error('场量长度与时步不符');
  field.arr=out;
}
function setScale(){
  const ticks=scales[scenario][kind];
  const tone=palette[kind==='delta'?'settlement':kind].slice();
  if(ticks[0]<0)tone.unshift(kind==='pressure'?'#bd5e33':'#497ba2');
  if(kind==='pressure'&&scenario==='pvd')tone.splice(0,tone.length,'#9e4030','#d17d48','#e5ad72','#f6e0be','#f5f8ef','#20788c');
  const pct=n=>(n-ticks[0])/(ticks.at(-1)-ticks[0])*100;
  $('ramp').style.background='linear-gradient(to right,'+tone.map((c,i)=>c+' '+pct(ticks[i])+'%').join(',')+')';
  $('ticks').innerHTML=ticks.map(v=>'<span style="left:'+pct(v)+'%">'+v+'</span>').join('');
  $('unit').textContent=kind==='pressure'?'超孔压 / kPa':kind==='delta'?'工后 / mm':'沉降 / mm';
  const rgb=tone.map(c=>[1,3,5].map(i=>parseInt(c.slice(i,i+2),16)));
  colors=Array.from({length:1025},(_,i)=>{
    const v=i/1024*100;
    let j=0;while(j<ticks.length-2&&v>pct(ticks[j+1]))j++;
    const w=(v-pct(ticks[j]))/(pct(ticks[j+1])-pct(ticks[j]));
    return rgb[j].map((x,k)=>Math.round(x*(1-w)+rgb[j+1][k]*w));
  });
}
function value(x,z){
  const f=model[kind==='delta'?'settlement':kind], w=f.cols,h=f.rows;
  const X=clamp(x/75,0,1)*(w-1),Y=clamp((z-model.z0)/(20-model.z0),0,1)*(h-1);
  const j=Math.min(w-2, Math.floor(X)),i=Math.min(h-2,Math.floor(Y));
  const u=X-j,v=Y-i,k=(index*h+i)*w+j,d=f.arr;
  function sample(n){return (1-v)*((1-u)*d[n]+u*d[n+1])+v*((1-u)*d[n+w]+u*d[n+w+1])}
  return (sample(k)-(kind==='delta'?sample(k+(model.ref-index)*w*h):0))/f.scale;
}
function setCanvas(id){
  const el=$(id),ctx=el.getContext('2d'),W=el.clientWidth,H=el.clientHeight;
  const dpr=Math.min(2,window.devicePixelRatio||1);
  el.width=Math.round(W*dpr);el.height=Math.round(H*dpr);
  ctx.setTransform(dpr,0,0,dpr,0,0);
  function label(str,x,y,align='center',color='#48636e',size=12,bold=400){
    ctx.font=bold+' '+size+'px system-ui,"PingFang SC","Microsoft YaHei",sans-serif';
    ctx.fillStyle=color;ctx.textAlign=align;ctx.textBaseline='middle';ctx.fillText(str,x,y);
  }
  function line(x,y,u,v,c='#d1ddde',dash=[],width=1){
    ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.strokeStyle=c;ctx.lineWidth=width;
    ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);
  }
  return {ctx,W,H,label,line};
}
function paintField(){
  const ticks=scales[scenario][kind];
  const w=raster.width=700,h=raster.height=200;
  const c=raster.getContext('2d'),image=c.createImageData(w,h),rgba=image.data;
  const min=ticks[0],scale=1024/(ticks.at(-1)-min);
  for(let i=0,k=0;i<h;i++){
    const z=model.z0+(20-model.z0)*(i+.5)/h;
    for(let j=0;j<w;j++){
      const val=value(75*(j+.5)/w,z),color=colors[clamp(Math.round((val-min)*scale),0,1024)];
      rgba[k++]=color[0];rgba[k++]=color[1];rgba[k++]=color[2];rgba[k++]=255;
    }
  }
  c.putImageData(image,0,0);
}
function readProbe(){
  const n=kind==='pressure'?3:2;
  $('read').textContent='距路中 '+format(probe[0],1)+' m　深 '+format(probe[1],1)+' m　'+format(value(...probe),n)+(kind==='pressure'?' kPa':' mm');
}
function section(){
  const {ctx:g,W,H,line,label}=setCanvas('section');
  const mobile=W<600, left=mobile?29:48,right=W-(mobile?10:22),top=mobile?60:Math.round(H*.213),base=H-58;
  const X=x=>left+(right-left)*x/75,Y=z=>top+(base-top)*z/20, pvd=scenario==='pvd';
  box={left,right,top,base};
  const m=model.m[index],j=model.jump[index];
  const z0=model.z0;
  g.drawImage(raster,left,Y(z0),right-left,base-Y(z0));
  g.fillStyle='#e1dfd7';g.fillRect(left,base,right-left,23);
  for(let x=left;x<right-11;x+=11)line(x,base+19,x+10,base+4,'#c2c2b6');
  g.fillStyle='#e1dfd7';g.fillRect(X(51)-19,base+1,38,21);
  label('基岩',X(51),base+12,'center','#5c5b55',11,600);
  for(let z=0;z<=20;z+=5){
    line(left-4,Y(z),left,Y(z),'#8a9ea3');label(z,left-8,Y(z),'right','#526d71',11);
    if(z>0&&z<20)line(left,Y(z),right,Y(z),'#284b542e',[3,5]);
  }
  label('深度 / m',0,12,'left','#55717b',11);
  for(const x of [0,15,30,45,60,75]){
    line(X(x),base+23,X(x),base+27,'#80979a');
    label(x,X(x),base+35,'center','#526d71',11);
  }
  label('距路中横向距离 / m',(left+right)/2,H-6,'center','#55717b',11);
  line(left,top,left,base,'#2a494f');line(left,base,right,base,'#566769');
  const h=model.height[index];
  const rimY=top-(top-22)*h/8;
  if(h>0){
    g.beginPath();g.moveTo(left,top);g.lineTo(left,rimY);g.lineTo(X(30-2*h),rimY);
    g.lineTo(X(30),top);g.closePath();g.fillStyle='#e6d1ab';g.fill();g.strokeStyle='#9e794f';g.lineWidth=1;g.stroke();
    if(h>=(mobile?5:4))label(mobile?format(h,1)+' m':'填高  '+format(h,2)+' m',X(7),(top+rimY)/2,'center','#66492e',11,600);
  }
  if(pvd?model.day[index]>=614:(m>23||(m===23&&j)))line(left,rimY,X(18),rimY,'#455861',[],4);
  if(m>24||(m===24&&j)){
    for(let x=1.5;x<18;x+=3){
      if(X(x)<49)continue;
      const u=X(x);line(u,rimY-14,u,rimY-4,'#b75922',[],1.4);
      line(u-2.5,rimY-7,u,rimY-4,'#b75922',[],1.4);line(u+2.5,rimY-7,u,rimY-4,'#b75922',[],1.4);
    }
  }
  if(h>0){
    if(h===6)label(mobile?'路肩':'路肩 18 m',X(18)+8,rimY-7,'left','#83603a',11);
    if(!mobile)label('坡脚 30 m',X(30),top-15,'center','#83603a',11);
  }
  const bound=pvd?36:32.25;
  line(X(bound),top,X(bound),base,'#1a444b',[5,3]);
  label(mobile?'处理边界':('处理边界 '+bound+' m'),X(bound)+6,top+13,'left','#193f47',11,600);
  line(left,top,right,top,'#068b83',[5,3],2);
  if(pvd&&model.v[index]>0)line(left,top,X(bound),top,'#ab5128',[],2.8);
  label(pvd&&model.v[index]>0?'真空边界 '+format(model.v[index],1)+' kPa':'地表排水',X(61),top-13,'center','#056b64',11,600);
  const u=X(probe[0]),v=Y(probe[1]);
  g.beginPath();g.arc(u,v,4,0,Math.PI*2);g.fillStyle='#132f3c';g.fill();g.lineWidth=2;g.strokeStyle='#fff';g.stroke();
  readProbe();
}
function drawChart(id,series,top,c,low=0){
  const {ctx:g,W,H,line,label}=setCanvas(id);
  const l=38,r=W-15,t=27,b=H-34;
  const X=x=>l+(r-l)*x/144,Y=y=>b-(b-t)*(y-low)/(top-low);
  charts[id]={l,r,t,b,top,series,low};
  g.fillStyle='#edf3f3';g.fillRect(l,t,X(24)-l,b-t);
  for(let i=0;i<=4;i++){
    const v=low+i*(top-low)/4,y=Y(v);line(l,y,r,y,'#dce5e5');label(+v.toFixed(2),l-6,y,'right','#56727a',11);
  }
  for(let m=0;m<=144;m+=24)label(m,X(m),b+13,'center','#56727a',11);
  label('施工',X(12),13,'center','#627b82',11);
  label('运营',X(84),13,'center','#627b82',11);
  label('开工后月数',(l+r)/2,H-5,'center','#56727a',11);
  line(X(24),t,X(24),b,'#8da1a8',[4,3]);
  const a=model[series];
  function path(end){g.beginPath();g.moveTo(l,Y(a[0]));for(let i=1;i<=end;i++)g.lineTo(X(model.m[i]),Y(a[i]));}
  path(a.length-1);g.lineWidth=1.5;g.strokeStyle=c+'70';g.stroke();
  path(index);g.strokeStyle=c;g.lineWidth=2;g.stroke();
  const x=X(model.m[index]),y=Y(a[index]);
  g.lineTo(x,Y(0));g.lineTo(l,Y(0));g.closePath();g.fillStyle=c+'13';g.fill();
  line(x,t,x,b,c,[3,3]);g.beginPath();g.arc(x,y,4.5,0,Math.PI*2);g.fillStyle=c;g.fill();g.strokeStyle='#fff';g.lineWidth=1.5;g.stroke();
}
function draw(){
  section();
  drawChart('sPlot','s',scenario==='mix'?100:1200,'#046b63');
  drawChart('pPlot','p',scenario==='mix'?20:10,'#ad531f',scenario==='mix'?0:-70);
}
function render(){
  const pvd=scenario==='pvd',a=model,i=index,m=a.m[i],j=a.jump[i],pre=m===a.m[i+1];
  const last=a.m.length-1;
  if(kind==='delta'&&i<a.ref)kind='settlement';
  ['mix','pvd','pressure','settlement','delta'].forEach(x=>$(x).setAttribute('aria-pressed',String(x===kind||x===scenario)));
  if(scaleKey!==scenario+kind){setScale();scaleKey=scenario+kind}
  $('traceTitle').textContent='路中地表累计沉降';
  $('center').textContent=format(a.s[i]);
  $('sBadge').textContent=format(a.s[i])+' mm';
  $('soilDetail').textContent='路肩累计 '+format(a.edge[i])+' mm';
  $('post').textContent=i<a.ref?'—':format(a.post[i]);
  $('postDetail').textContent=i<a.ref?'尚未通车':i===a.ref?'工后沉降基准时刻':'距路中 '+format(a.xpost[i],2)+' m';
  $('p10').textContent=format(a.p[i],3);
  $('pBadge').textContent=format(a.p[i],3)+' kPa';
  $('sumLoad').textContent=format(a.q[i]);
  $('loads').textContent='名义高 '+format(a.height[i])+' m · '+(pvd?'负压幅值 '+format(a.v[i],1)+' kPa':(m>24||m===24&&j?'含车辆':m>23||m===23&&j?'含路面':m>20.5||m===20.5&&j?'含补高':'分层加载'));
  $('time').textContent=m<24?'第 '+Number(a.day[i].toFixed(2))+' 天':('第 '+m+' 月'+(m===24?(j?' · 通车后':' · 通车前'):''));
  $('stage').textContent=phase(a,i);
  $('step').max=last;$('step').value=i;
  $('step').setAttribute('aria-valuetext',$('time').textContent+' '+$('stage').textContent);
  $('count').textContent='第 '+(i+1)+' / '+(last+1)+' 帧';
  $('prev').disabled=i===0;$('next').disabled=i===last;
  keys.forEach(b=>{
    b.hidden=!!b.dataset.case&&b.dataset.case!==scenario;
    b.setAttribute('aria-pressed',String(!b.hidden&&keyIndex(b)===i));
  });
  $('extent').textContent=pvd?'排水板真空联合堆载与轻质路堤':'水泥搅拌桩 · 桩距 1.50 m';
  $('mapNote').textContent='移动指针或轻触剖面读数。'+(i<a.ref?'选择工后沉降差值将跳至通车后。':'工后差值以第 24 月通车前为基准。路中 '+format(a.cp[i])+' mm，路肩 '+format(a.ep[i])+' mm。')+(kind==='pressure'?'橙色表示负超孔压。':'蓝色表示隆起。');
  $('caution').textContent=(pvd?'排水板间距 1.00 m，等效真空度 65 kPa。负压单独作用于排水边界，竖向荷载仅计重力及车载。':'桩径 0.80 m，桩距 1.50 m。分两层铺垫层、24 层填筑，另计 1.90 kPa 补高。')+' 这里只显示地基响应，路面总沉降另计附加项。';
  $('caution').style.color='#45646e';
  unpack(kind==='delta'?a.settlement:a[kind]);paintField();draw();
}
function stop(){
  clearInterval(timer);timer=0;$('play').textContent='▶ 播放';
}
function start(){
  requestedTime=null;
  if(index===model.m.length-1){index=0;render()}
  $('play').textContent='Ⅱ 暂停';
  timer=setInterval(()=>{
    if(index<model.m.length-1){index++;render()}
    if(index===model.m.length-1)stop();
  },+$('speed').value);
}
function seek(i){stop();requestedTime=null;index=clamp(i,0,model.m.length-1);render()}
function findFrame(m,j){
  let best=0;
  for(let i=1;i<model.m.length;i++){
    const u=Math.abs(model.m[i]-m),v=Math.abs(model.m[best]-m);
    if(u<v-1e-8||(Math.abs(u-v)<1e-8&&model.jump[i]===j))best=i;
  }
  return best;
}
function keyIndex(b){return findFrame(b.dataset.d?+b.dataset.d*12/365:+b.dataset.m,+(b.dataset.j||0))}
function pick(name,switchCase){
  stop();
  if(switchCase){
    if(!requestedTime)requestedTime=[model.m[index],model.jump[index]];
    const [m,jump]=requestedTime;
    scenario=name;model=all[name];index=Math.max(0,findFrame(m,jump));
    probe[1]=Math.max(model.z0,probe[1]);
  }else{
    kind=name;
    if(kind==='delta'&&index<model.ref){requestedTime=null;index=model.ref+1}
  }
  render();
}
['pvd','mix'].forEach(x=>$(x).onclick=()=>pick(x,true));
['pressure','settlement','delta'].forEach(x=>$(x).onclick=()=>pick(x,false));
keys.forEach(b=>b.onclick=()=>seek(keyIndex(b)));
$('play').onclick=()=>timer?stop():start();
$('speed').onchange=()=>{if(timer){stop();start()}};
$('prev').onclick=()=>seek(index-1);$('next').onclick=()=>seek(index+1);
$('step').oninput=e=>seek(+e.target.value);
function pointer(e){
  const rect=$('section').getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top;
  if(x<box.left||x>box.right||y<box.top||y>box.base)return;
  probe=[75*(x-box.left)/(box.right-box.left),Math.max(model.z0,20*(y-box.top)/(box.base-box.top))];
  section();
}
$('section').onpointermove=pointer;$('section').onpointerdown=pointer;
$('section').onpointerleave=()=>{probe=[0,10];section()};
['sPlot','pPlot'].forEach(id=>$(id).onclick=e=>{
  const c=charts[id],rect=$(id).getBoundingClientRect();
  const target=clamp((e.clientX-rect.left-c.l)/(c.r-c.l)*144,0,144);
  const y=c.low+(c.b-e.clientY+rect.top)*(c.top-c.low)/(c.b-c.t);
  let best=0;
  for(let k=1;k<model.m.length;k++){
    const now=Math.abs(model.m[k]-target),prev=Math.abs(model.m[best]-target);
    if(now<prev||(now===prev&&Math.abs(model[c.series][k]-y)<Math.abs(model[c.series][best]-y)))best=k;
  }
  seek(best);
});
window.addEventListener('resize',draw);render();
</script>
</body>
</html>
"""


def main():
    rows=[['方案','状态',*COLUMNS.values()]]
    model={k:read_case(k,rows) for k in FILES}
    with (ROOT/'等效地基时程.csv').open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows(rows)
    print('Full records',len(rows)-1)
    template = TEMPLATE
    assert template.count("__FIELD_DATA__") == 1
    data = json.dumps(model, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    html = template.replace("__FIELD_DATA__", data)
    output = ROOT / "viewer.html"
    output.write_text(html, encoding="utf-8")
    print(f"{output.name}  {len(html.encode('utf-8')):,} bytes")
    for k, case in model.items():
        print(k, len(case["m"]), "frames;", round(case["post"][-1], 5), "mm")


if __name__ == "__main__":
    main()
