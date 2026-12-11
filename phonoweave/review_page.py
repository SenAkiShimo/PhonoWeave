from __future__ import annotations

HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PhonoWeave — Boundary review</title>
<style>
:root{--line:#c9cac6;--ink:#171816;--muted:#60635e;--sel:#1d4f91;--ok:#24653f;--danger:#8d2f2f;--bg:#f4f4f1;--cons:#d23b3b;--vow:#2f6fd6}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif}
header{display:flex;gap:16px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);background:#ecece8}
header a{color:var(--sel);text-decoration:none}
.spacer{flex:1}
main{padding:12px 16px;max-width:1300px;margin:0 auto}
.work{display:grid;grid-template-columns:220px 1fr;gap:14px}
.panel{background:#fff;border:1px solid var(--line);border-radius:6px;padding:12px}
.list{background:#fff;border:1px solid var(--line);border-radius:6px;max-height:78vh;overflow:auto}
.item{display:flex;gap:8px;padding:5px 10px;border-bottom:1px solid #eee;cursor:pointer}
.item.sel{background:#e3ebf6}
.item .no{color:var(--muted);width:30px}
.item .txt{flex:1}
.item .ok{color:var(--ok)}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:6px 0}
button{font:inherit;padding:5px 12px;border:1px solid var(--line);border-radius:4px;background:#fff;cursor:pointer}
button.primary{background:var(--sel);color:#fff;border-color:var(--sel)}
button.lang.active{background:var(--ink);color:#fff}
button.pick.active{outline:2px solid currentColor}
#pick-c{color:var(--cons)}#pick-v{color:var(--vow)}
.syl{font-size:28px;font-weight:600;margin-right:8px}
.stage{position:relative;margin-top:6px}
canvas{display:block;width:100%;border:1px solid var(--line);background:#fff;cursor:ew-resize}
#spec{height:230px;border-bottom:none;border-radius:4px 4px 0 0}
#wave{height:110px;border-radius:0 0 4px 4px;background:#fbfbf9}
.hint{color:var(--muted)}
.keys{color:var(--muted);font-size:13px;margin-top:6px}
.keys b{display:inline-block;min-width:20px;text-align:center;border:1px solid var(--line);border-radius:3px;padding:0 4px;margin:0 2px;background:#fafaf8;color:var(--ink);font-weight:500}
#status{color:var(--muted);margin-top:8px;min-height:20px}
#status.error{color:var(--danger)}
</style>
</head>
<body>
<header><strong>PHONOWEAVE</strong><a href="/supplement" id="back"></a><span id="title"></span><span class="spacer"></span>
<button class="lang" id="zh">中文</button><button class="lang" id="en">EN</button></header>
<main>
<div class="row"><span class="hint" id="summary"></span>
<label><input type="checkbox" id="all"> <span id="t-all"></span></label>
<label><input type="checkbox" id="autoplay"> <span id="t-autoplay"></span></label></div>
<div class="work">
<div class="list" id="list"></div>
<div class="panel">
<div class="row"><span class="syl" id="syl"></span><span class="hint" id="label"></span><span class="hint" id="flags"></span></div>
<div class="row">
<button class="pick" id="pick-c"></button><button class="pick" id="pick-v"></button>
<span class="hint" id="lengths"></span><span class="spacer"></span>
<button id="zoom-in">＋</button><button id="zoom-out">－</button>
</div>
<div class="stage"><canvas id="spec"></canvas><canvas id="wave"></canvas></div>
<div class="row">
<button id="play-cv"></button><button id="play-v"></button>
<button class="primary" id="save"></button><button id="prev"></button><button id="next"></button>
</div>
<div class="keys" id="keys"></div>
</div>
</div>
<div id="status"></div>
</main>
<script>
const T={
zh:{title:'检查切点',back:'返回录音',all:'显示全部音节',autoplay:'切换时自动播放',
pickC:'红线：辅音开始',pickV:'蓝线：元音开始',playCv:'播放音节',playV:'从蓝线播放',save:'确认并下一个',prev:'上一个',next:'下一个',
keys:'<b>1</b>/<b>2</b> 选红线/蓝线　<b>←</b><b>→</b> 移动 5 毫秒（按住 <b>Shift</b> 为 1 毫秒）　<b>空格</b> 播放音节　<b>V</b> 从蓝线播放　在图上<b>点右键</b>或按<b>回车</b> 确认并下一个　<b>Backspace</b> 上一个　在图上按住鼠标拖动，就会拖离按下位置最近的那条线。你缩放好的视图大小会一直保留。<br>红线放在辅音刚开始（频谱上出现噪声或爆破的地方）；蓝线放在元音刚开始（频谱上出现清晰横带的地方，也就是对齐拍点的位置）。从蓝线播放时应该只听到元音。',
lengths:(c)=>`辅音长 ${c} 毫秒`,summary:(n,m)=>`共 ${m} 个音节，其中 ${n} 个需要确认。`,summaryAll:(m)=>`共 ${m} 个音节。`,
none:'没有需要确认的切点，可以回到录音页面点"分析这一轮"。',saved:'已保存。',loading:'正在检测切点…',allDone:'这一页都确认完了，可以回到录音页面点"分析这一轮"。',
flags:{weak_vowel_onset:'元音起点不明显',vowel_far_from_beat:'离拍点较远',consonant_length_clamped:'辅音长度异常',no_metronome:'录音时没有节拍声',manual:'已手动标记',glide_unmarked:'y/w 的辅音起点还没标（红线）'}},
en:{title:'Boundary review',back:'Back to recording',all:'Show all syllables',autoplay:'Play when switching',
pickC:'Red: consonant start',pickV:'Blue: vowel onset',playCv:'Play syllable',playV:'Play from blue',save:'Confirm and next',prev:'Previous',next:'Next',
keys:'<b>1</b>/<b>2</b> select red/blue　<b>←</b><b>→</b> move 5 ms (<b>Shift</b>: 1 ms)　<b>Space</b> play syllable　<b>V</b> play from blue　<b>right-click</b> the view or <b>Enter</b>: confirm and next　<b>Backspace</b> previous　Press near a line and drag: you move the line closest to where you pressed. The zoom you set is kept for the next syllables.<br>Put red where the consonant starts (noise or burst appears in the spectrogram) and blue where the vowel starts (clear horizontal bands appear; this is the point aligned to the beat). Playing from blue should sound like the vowel only.',
lengths:(c)=>`consonant ${c} ms`,summary:(n,m)=>`${m} syllables, ${n} to check.`,summaryAll:(m)=>`${m} syllables.`,
none:'Nothing to check. Go back to the recording page and analyze the round.',saved:'Saved.',loading:'Detecting boundaries…',allDone:'Everything on this page is confirmed. Go back and analyze the round.',
flags:{weak_vowel_onset:'unclear vowel onset',vowel_far_from_beat:'far from the beat',consonant_length_clamped:'unusual consonant length',no_metronome:'recorded without metronome sound',manual:'marked by hand',glide_unmarked:'the y/w start (red line) is not marked yet'}}};
const $=id=>document.getElementById(id);
let lang=localStorage.getItem('phonoweave.language')||'zh',items=[],done=new Set(),pos=0,ctx=null,buffers={},cur=null,drag=false,active='v',view=null,specCache=null,playing=null;
const t=k=>T[lang][k];
const shown=x=>x.replace(/v/g,'ü');
function setStatus(s,err=false){$('status').textContent=s;$('status').classList.toggle('error',err)}
function applyLang(){
  document.documentElement.lang=lang==='zh'?'zh-CN':'en';localStorage.setItem('phonoweave.language',lang);
  $('zh').classList.toggle('active',lang==='zh');$('en').classList.toggle('active',lang==='en');
  [['title','title'],['back','back'],['t-all','all'],['t-autoplay','autoplay'],['pick-c','pickC'],['pick-v','pickV'],['play-cv','playCv'],['play-v','playV'],['save','save'],['prev','prev'],['next','next']].forEach(([id,k])=>$(id).textContent=t(k));
  $('keys').innerHTML=t('keys');renderList();if(cur)show();
}
async function api(path,body){
  const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
  const d=await r.json();if(!r.ok)throw new Error(d.error||'error');return d;
}
function renderList(){
  $('list').innerHTML=items.map((x,i)=>`<div class="item ${i===pos?'sel':''}" data-i="${i}"><span class="no">${i+1}</span><span class="txt">${shown(x.syllable)} · ${x.layer}</span><span class="ok">${done.has(i)?'✓':''}</span></div>`).join('');
  document.querySelectorAll('.item').forEach(el=>el.onclick=()=>{pos=Number(el.dataset.i);load()});
  const sel=document.querySelector('.item.sel');if(sel)sel.scrollIntoView({block:'nearest'});
}
async function buffer(item){
  const key=item.key;if(buffers[key])return buffers[key];
  const r=await fetch(`/api/review/wav?layer=${encodeURIComponent(item.layer)}&wav=${encodeURIComponent(item.wav)}`);
  if(!r.ok)throw new Error('wav');
  ctx=ctx||new (window.AudioContext||window.webkitAudioContext)();
  buffers[key]=await ctx.decodeAudioData(await r.arrayBuffer());return buffers[key];
}
async function load(){
  if(!items.length)return;
  const item=items[pos];
  try{cur={item,c:item.onset?item.consonant_ms:item.vowel_ms,v:item.vowel_ms,buf:await buffer(item)}}
  catch(e){setStatus(e.message,true);return}
  active=item.onset?'c':'v';specCache=null;initialView();renderList();show();
  if($('autoplay').checked)playSyllable();
}
let viewWidth=Number(localStorage.getItem('phonoweave.review.width'))||0;
function initialView(){
  const x=cur.item,total=cur.buf.duration*1000;
  if(viewWidth>0){
    const w=Math.min(viewWidth,total),mid=(Math.min(cur.c,x.beat_ms)+Math.max(cur.v,x.beat_ms))/2;
    const start=Math.max(0,Math.min(mid-w/2,total-w));
    view={start,end:start+w};return;
  }
  const a=Math.min(cur.c,x.beat_ms)-150,b=Math.max(cur.v,x.beat_ms)+260;
  view={start:Math.max(0,a),end:Math.min(total,b)};
}
function zoomBy(factor){
  const mid=active==='c'?cur.c:cur.v,width=(view.end-view.start)/factor;
  const total=cur.buf.duration*1000,w=Math.min(Math.max(width,40),total);
  let start=mid-w/2;start=Math.max(0,Math.min(start,total-w));
  view={start,end:start+w};viewWidth=w;localStorage.setItem('phonoweave.review.width',String(Math.round(w)));
  specCache=null;draw();
}
function keepVisible(ms){
  const width=view.end-view.start,margin=width*0.06,total=cur.buf.duration*1000;
  let shift=0;
  if(ms>view.end-margin)shift=ms-(view.end-margin);
  else if(ms<view.start+margin)shift=ms-(view.start+margin);
  if(!shift)return;
  const start=Math.max(0,Math.min(view.start+shift,total-width));
  view={start,end:start+width};
}
function show(){
  const x=cur.item;
  $('syl').textContent=shown(x.syllable);
  $('label').textContent=`${pos+1} / ${items.length} · ${x.layer} · ${x.wav}`;
  $('flags').textContent=x.flags.map(f=>t('flags')[f]||f).join('，');
  $('pick-c').hidden=!x.onset;
  draw();
}
function fft(re,im){
  const n=re.length;
  for(let i=1,j=0;i<n;i++){let bit=n>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;if(i<j){[re[i],re[j]]=[re[j],re[i]];[im[i],im[j]]=[im[j],im[i]]}}
  for(let len=2;len<=n;len<<=1){const ang=-2*Math.PI/len,wr=Math.cos(ang),wi=Math.sin(ang);
    for(let i=0;i<n;i+=len){let cr=1,ci=0;for(let k=0;k<len/2;k++){
      const ar=re[i+k],ai=im[i+k],br=re[i+k+len/2]*cr-im[i+k+len/2]*ci,bi=re[i+k+len/2]*ci+im[i+k+len/2]*cr;
      re[i+k]=ar+br;im[i+k]=ai+bi;re[i+k+len/2]=ar-br;im[i+k+len/2]=ai-bi;const nr=cr*wr-ci*wi;ci=cr*wi+ci*wr;cr=nr}}}
}
function spectrogram(w,h){
  const key=`${view.start}|${view.end}|${w}|${h}`;if(specCache&&specCache.key===key)return specCache.img;
  const buf=cur.buf,data=buf.getChannelData(0),sr=buf.sampleRate,n=512,maxF=8000;
  const bins=Math.floor(maxF/(sr/n)),img=new ImageData(w,h),cols=[];let peak=-1e9;
  const win=new Float32Array(n).map((_,i)=>0.5-0.5*Math.cos(2*Math.PI*i/(n-1)));
  for(let px=0;px<w;px++){
    const centre=Math.floor((view.start+(px+0.5)/w*(view.end-view.start))*sr/1000);
    const re=new Float32Array(n),im=new Float32Array(n);
    for(let i=0;i<n;i++){const j=centre-n/2+i;re[i]=(j>=0&&j<data.length?data[j]:0)*win[i]}
    fft(re,im);const col=new Float32Array(bins);
    for(let k=0;k<bins;k++){col[k]=10*Math.log10(re[k]*re[k]+im[k]*im[k]+1e-12);if(col[k]>peak)peak=col[k]}
    cols.push(col);
  }
  for(let px=0;px<w;px++)for(let y=0;y<h;y++){
    const k=Math.floor((1-y/h)*(bins-1)),v=Math.max(0,Math.min(1,(cols[px][k]-peak+70)/70)),g=Math.round(255*(1-v)),o=(y*w+px)*4;
    img.data[o]=g;img.data[o+1]=g;img.data[o+2]=g;img.data[o+3]=255;
  }
  specCache={key,img};return img;
}
function draw(){
  const d=window.devicePixelRatio||1,spec=$('spec'),wave=$('wave');
  const ms2x=(ms,w)=>(ms-view.start)/(view.end-view.start)*w;
  const sw=Math.floor(spec.clientWidth),sh=Math.floor(spec.clientHeight);
  spec.width=sw;spec.height=sh;const gs=spec.getContext('2d');gs.putImageData(spectrogram(sw,sh),0,0);
  wave.width=wave.clientWidth*d;wave.height=wave.clientHeight*d;
  const g=wave.getContext('2d'),buf=cur.buf,data=buf.getChannelData(0),sr=buf.sampleRate,w=wave.width,h=wave.height;
  g.strokeStyle='#8a8c86';g.beginPath();
  const a=Math.floor(view.start*sr/1000),b=Math.floor(view.end*sr/1000),step=Math.max(1,Math.floor((b-a)/w));
  let peak=1e-6;for(let i=a;i<b;i++)peak=Math.max(peak,Math.abs(data[i]||0));
  for(let px=0;px<w;px++){let lo=0,hi=0;const i0=a+Math.floor(px*(b-a)/w);for(let i=i0;i<Math.min(i0+step,b);i++){lo=Math.min(lo,data[i]);hi=Math.max(hi,data[i])}
    g.moveTo(px,h/2-hi/peak*h*0.45);g.lineTo(px,h/2-lo/peak*h*0.45)}
  g.stroke();
  const css=getComputedStyle(document.body),cc=css.getPropertyValue('--cons').trim(),vc=css.getPropertyValue('--vow').trim();
  for(const [canvas,ctx2,scale] of [[spec,gs,1],[wave,g,d]]){
    const W=canvas.width,H=canvas.height,beat=ms2x(cur.item.beat_ms,W);
    ctx2.setLineDash([4*scale,4*scale]);ctx2.strokeStyle='#9a9b96';ctx2.lineWidth=scale;ctx2.beginPath();ctx2.moveTo(beat,0);ctx2.lineTo(beat,H);ctx2.stroke();ctx2.setLineDash([]);
    const mark=(ms,color,sel)=>{const x=ms2x(ms,W);ctx2.strokeStyle=color;ctx2.lineWidth=(sel?3:1.5)*scale;ctx2.beginPath();ctx2.moveTo(x,0);ctx2.lineTo(x,H);ctx2.stroke()};
    if(cur.item.onset)mark(cur.c,cc,active==='c');
    mark(cur.v,vc,active==='v');
  }
  $('pick-c').classList.toggle('active',active==='c');$('pick-v').classList.toggle('active',active==='v');
  $('lengths').textContent=cur.item.onset?T[lang].lengths(Math.round(cur.v-cur.c)):'';
}
function msAt(ev,canvas){const r=canvas.getBoundingClientRect();return view.start+(ev.clientX-r.left)/r.width*(view.end-view.start)}
for(const id of ['spec','wave']){
  $(id).oncontextmenu=ev=>{ev.preventDefault();confirm_()};
  $(id).onmousedown=ev=>{
    if(!cur||ev.button!==0)return;
    const ms=msAt(ev,$(id));
    if(cur.item.onset)active=Math.abs(ms-cur.c)<Math.abs(ms-cur.v)?'c':'v';
    drag=id;move(ms);
  };
}
window.onmousemove=ev=>{if(drag)move(msAt(ev,$(drag)))};
window.onmouseup=()=>{drag=false};
function move(ms){
  if(active==='c')cur.c=Math.min(ms,cur.v-3);
  else{cur.v=Math.max(ms,cur.item.onset?cur.c+3:0);if(!cur.item.onset)cur.c=cur.v}
  keepVisible(active==='c'?cur.c:cur.v);
  draw();
}
function play(from,to){
  if(!cur)return;if(playing){try{playing.stop()}catch(e){}}
  const s=ctx.createBufferSource();s.buffer=cur.buf;s.connect(ctx.destination);
  ctx.resume();s.start(0,Math.max(0,from)/1000,Math.max(0.05,(to-from)/1000));playing=s;
}
function playSyllable(){if(cur)play(cur.c-30,Math.max(cur.item.end_ms,cur.v+200))}
function playVowel(){if(cur)play(cur.v,Math.max(cur.item.end_ms,cur.v+200))}
let saving=false;
async function confirm_(){
  if(!cur||saving)return;
  saving=true;
  try{await api('/api/review/save',{key:cur.item.key,index:cur.item.index,consonant_ms:cur.c,vowel_ms:cur.v});
    done.add(pos);setStatus(t('saved'));
    if(cur.item.onset)cur.item.consonant_ms=cur.c;cur.item.vowel_ms=cur.v;cur.item.flags=['manual'];
    try{const fresh=await api('/api/review/take',{key:cur.item.key});
      const byIndex=new Map(fresh.tokens.map(x=>[x.index,x]));
      items.forEach((x,i)=>{if(x.key===cur.item.key&&!done.has(i)&&byIndex.has(x.index)){const y=byIndex.get(x.index);
        x.consonant_ms=y.consonant_ms;x.vowel_ms=y.vowel_ms;x.end_ms=y.end_ms;x.flags=y.flags}});
    }catch(e){}
    if(pos<items.length-1){pos++;await load()}else{renderList();setStatus(t('allDone'))}}
  catch(e){setStatus(e.message,true)}
  finally{saving=false}
}
$('pick-c').onclick=()=>{active='c';draw()};
$('pick-v').onclick=()=>{active='v';draw()};
$('zoom-in').onclick=()=>zoomBy(1.6);
$('zoom-out').onclick=()=>zoomBy(1/1.6);
$('play-cv').onclick=playSyllable;$('play-v').onclick=playVowel;
$('save').onclick=confirm_;
$('prev').onclick=()=>{if(pos>0){pos--;load()}};
$('next').onclick=()=>{if(pos<items.length-1){pos++;load()}};
window.onkeydown=ev=>{
  if(!cur||ev.target.tagName==='INPUT')return;
  const step=ev.shiftKey?1:5;
  if(ev.key==='ArrowLeft'||ev.key==='ArrowRight'){ev.preventDefault();move((active==='c'?cur.c:cur.v)+(ev.key==='ArrowLeft'?-step:step))}
  else if(ev.key==='1'&&cur.item.onset){active='c';draw()}
  else if(ev.key==='2'){active='v';draw()}
  else if(ev.key===' '){ev.preventDefault();playSyllable()}
  else if(ev.key==='v'||ev.key==='V'){playVowel()}
  else if(ev.key==='Enter'){ev.preventDefault();confirm_()}
  else if(ev.key==='Backspace'){ev.preventDefault();if(pos>0){pos--;load()}}
  else if(ev.key==='+'||ev.key==='='){zoomBy(1.6)}
  else if(ev.key==='-'){zoomBy(1/1.6)}
};
window.onresize=()=>{if(cur){specCache=null;draw()}};
$('zh').onclick=()=>{lang='zh';applyLang()};$('en').onclick=()=>{lang='en';applyLang()};
$('autoplay').checked=localStorage.getItem('phonoweave.review.autoplay')!=='off';
$('autoplay').onchange=()=>localStorage.setItem('phonoweave.review.autoplay',$('autoplay').checked?'on':'off');
async function refresh(){
  setStatus(t('loading'));
  try{const d=await api('/api/review/items',{all:$('all').checked});items=d.items;pos=Math.min(pos,Math.max(items.length-1,0));
    done=new Set(items.map((x,i)=>x.flags.includes('manual')?i:-1).filter(i=>i>=0));
    $('summary').textContent=$('all').checked?T[lang].summaryAll(d.tokens):T[lang].summary(items.length,d.tokens);
    setStatus(items.length?'':t('none'));renderList();if(items.length)await load();}
  catch(e){setStatus(e.message,true)}
}
$('all').onchange=()=>{pos=0;refresh()};
applyLang();refresh();
</script>
</body>
</html>
"""
