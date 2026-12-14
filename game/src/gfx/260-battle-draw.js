/* ---- battle drawing ---- */
const TCOL={plain:['#6f8a45','#7a944c'],road:['#a68a5c','#b09466'],forest:['#4c6a35','#557540'],hill:['#8a8a52','#959459'],water:['#3d6c88','#44768f'],bridge:['#8a6a44','#94744c'],wall:['#8d8574','#968e7c'],gate:['#6a4a2e','#6a4a2e'],town:['#9a9180','#a39a88'],house:['#9a9180','#a39a88'],office:['#a39a88','#a39a88'],rubble:['#7d7466','#857c6d']};
function shade(hex,f){const n=parseInt(hex.slice(1),16);let r=n>>16,g=n>>8&255,b=n&255;r=clamp(Math.round(r*f),0,255);g=clamp(Math.round(g*f),0,255);b=clamp(Math.round(b*f),0,255);return`rgb(${r},${g},${b})`}
function diamond(c,x,y){c.beginPath();c.moveTo(x,y-TH/2);c.lineTo(x+TW/2,y);c.lineTo(x,y+TH/2);c.lineTo(x-TW/2,y);c.closePath()}
// Ground tiles are baked once at 2x. Texture variation never consumes campaign RNG.
const scenery=new Image();
scenery.src='asset:battle-scenery.webp';
const groundCache=new Map();
// 전장에 쓰는 크기로 줄인 3열 WebP 두 장. 그림이 늦게 도착하면 임시 타일을 다시 굽는다.
const terrainGround=new Image(),terrainTrees=new Image();
terrainGround.onload=()=>groundCache.clear();
terrainGround.src='asset:terrain-ground.webp';
terrainTrees.src='asset:terrain-trees.webp';
function terrainCell(c,image,i,x,y,w,h){
 const size=image.naturalWidth/3;
 c.drawImage(image,(i%3)*size,Math.floor(i/3)*size,size,size,x,y,w,h);
}
// 북·동·남·서가 각각 1·2·4·8. 안개 안의 미탐색 지형은 연결에 쓰지 않는다.
function knownRoute(x,y){
 if(!inB(x,y)||!(B.vis[y*B.N+x]||T(x,y).ex))return false;
 const kind=T(x,y).t;
 return kind==='road'||kind==='bridge'||kind==='gate';
}
function roadMask(x,y){
 // 토벌전은 길이 대각선으로만 이어지는 고정 배치다.
 if(B.cfg.kind==='boss')return 16;
 return (knownRoute(x,y-1)?1:0)|(knownRoute(x+1,y)?2:0)|
        (knownRoute(x,y+1)?4:0)|(knownRoute(x-1,y)?8:0);
}
expose({roadMask});
function terrainSurface(c,kind,variant,mask){
 c.save();c.transform(1,.5,-1,.5,0,0);
 // 같은 흙바닥 위에 다른 질감을 섞어 타일 경계를 줄인다.
 const cell=kind==='forest'?2:kind==='hill'?1:variant%3;
 c.rotate((variant%4)*Math.PI/2);
 terrainCell(c,terrainGround,0,-16,-16,32,32);
 if(cell){
  c.globalAlpha=kind==='plain' ? .48 : .83;
  terrainCell(c,terrainGround,cell,-16,-16,32,32);
  c.globalAlpha=1;
 }
 c.restore();
 if(kind!=='road')return;
 c.save();c.transform(1,.5,-1,.5,0,0);
 const turn=[6,12,9,3].indexOf(mask);
 if(mask===16){
  c.rotate(-Math.PI/4);
  terrainCell(c,terrainGround,3,-23,-23,46,46);
 }else if(turn>=0){
  c.rotate(turn*Math.PI/2);
  terrainCell(c,terrainGround,4,-16,-16,32,32);
 }else if(mask===15||[7,11,13,14].includes(mask)){
  // 세 갈래는 없는 쪽의 길 끝을 가린다.
  if(mask!==15){
   c.rotate([14,13,11,7].indexOf(mask)*Math.PI/2);
   c.beginPath();c.rect(-16,-7,32,23);c.clip();
  }
  terrainCell(c,terrainGround,5,-16,-16,32,32);
 }else{
  if(mask&10)c.rotate(Math.PI/2);
  terrainCell(c,terrainGround,3,-16,-16,32,32);
 }
 c.restore();
}
function ground(kind,variant,flip){
 const key=kind+':'+variant+':'+flip;
 if(groundCache.has(key))return groundCache.get(key);
 const tile=document.createElement('canvas');tile.width=136;tile.height=128;
 const c=tile.getContext('2d');
 c.setTransform(2,0,0,2,68,42);
 let seed=515+variant*73;
 const rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
 const stone=kind==='wall'||kind==='gate',hill=kind==='hill';
 const river=kind==='water'||kind==='bridge',grass=['plain','forest','hill'].includes(kind);
 const textured=terrainGround.naturalWidth&&(grass||kind==='road');
 const base=textured?'#867452':river?'#397f86':kind==='road'?'#bb995f':TCOL[kind][variant%2];
 if(stone||hill){
  for(const d of [-1,1]){
   c.save();c.transform(d,-.5,0,1,0,16);
   const h=hill?12:24;
   c.fillStyle='#403c31';c.fillRect(-.25,0,32.5,h);
   for(let j=0;j<h;j+=4){
    for(let i=0;i<32;){
     const w=Math.min(32-i,i===0&&j%8?4:8);
     c.fillStyle=shade(hill?'#87744d':'#979080',(d<0?.9:.65)+rand()*.19);
     c.fillRect(i,j,w-.35,3.65);
     c.fillStyle='#ffe5bd52';c.fillRect(i,j,w-.35,.45);
     i+=w;
    }
   }
   c.fillStyle='#291e1460';c.fillRect(0,0,32,2);
   c.fillStyle='#d4c39b';c.fillRect(0,0,32,1);
   c.restore();
  }
 }
 diamond(c,0,0);c.fillStyle=base;c.strokeStyle=base;c.lineWidth=.85;c.stroke();c.fill();
 c.save();c.clip();
 if(textured){
  terrainSurface(c,kind,variant,flip);
  c.fillStyle=kind==='forest'?'#1a291c52':kind==='road'?'#ffda922c':'#ffedb915';
  c.fillRect(-32,-16,64,32);
 }else{
  paintBaseTile(c,kind,river,grass,rand);
 }
 c.restore();
 if(kind==='bridge'){
  c.save();c.transform(flip?-1:1,.5,-(flip?-1:1),.5,0,0);
  c.fillStyle='#49321f';c.fillRect(-16,-11,32,22);
  for(let i=-16;i<16;i+=4){
   c.fillStyle=shade('#c0894d',.9+rand()*.25);c.fillRect(i,-11,3.5,22);
   c.fillStyle='#ffe4ab';c.fillRect(i,-11,.45,22);
  }
  c.restore();
  for(const d of [-1,1]){
   c.save();c.transform(flip?-1:1,.5,0,1,(flip?1:-1)*d*11,d*5.5);
   c.fillStyle='#60341b';
   for(let i=-15;i<=15;i+=10)c.fillRect(i-1,-6,2,7);
   c.fillRect(-16,-5,32,2);c.fillStyle='#ffc277';c.fillRect(-16,-5,32,.6);c.restore();
  }
 }
 if(kind==='wall'){
  for(const d of (flip===2?[-1,1]:[flip?-1:1])){
   c.save();c.transform(d,-.5,0,1,0,16);
   for(let i=1;i<32;i+=8){
    c.fillStyle='#585444';c.fillRect(i,-5,5,5);
    c.fillStyle='#c7bb9b';c.fillRect(i,-5,5,1.5);
    c.fillStyle='#958b72';c.fillRect(i,-4,1.5,4);
   }
   c.restore();
  }
 }
 groundCache.set(key,tile);return tile;
}
function paintBaseTile(c,kind,river,grass,rand){
 const light=c.createLinearGradient(-9,-14,9,15);
 light.addColorStop(0,river?'#0e3848aa':'#fff49b40');
 light.addColorStop(.55,river?'#0f758700':'#a9a34414');
 light.addColorStop(1,river?'#87ffe888':'#302e1c38');
 c.fillStyle=light;c.fillRect(-32,-16,64,32);
 if(!grass&&!river&&kind!=='road'){
  c.save();c.transform(1,.5,-1,.5,0,0);
  for(let j=-16;j<16;j+=4)for(let i=-20;i<16;i+=8){
   c.fillStyle=rand()<.5?'#1e171324':'#fff0ce20';
   c.fillRect(i+(j%8?4:0),j,7.5,3.5);
  }
  c.restore();
 }
 for(let i=0;i<(river?55:grass?320:150);i++){
  const a=rand()*32-16,b=rand()*32-16,x=a-b,y=(a+b)/2;
  c.fillStyle=rand()<.5?'#f9e59c45':'#20281538';
  if(river){
   c.fillStyle=rand()<.5?'#bdfdf977':'#153a5377';
   c.fillRect(x,y,rand()*7,.5);
  }else if(grass&&i%7===0){
   c.fillStyle=i%2?'#32552256':'#dcda6759';
   c.beginPath();c.ellipse(x,y,rand()*4,rand()*2,0,0,7);c.fill();
  }else c.fillRect(x,y,rand()*1.2+.3,rand()*.9+.25);
 }
 if(grass){
  for(let i=0;i<22;i++){
   const a=rand()*30-15,b=rand()*30-15,x=a-b,y=(a+b)/2;
   c.fillStyle='#28391970';c.fillRect(x,y,2,.7);
   c.fillStyle=i%4?'#d6dd78ad':'#fff2af';
   c.fillRect(x,y-1,.65,1.4);c.fillRect(x+1,y-.6,.5,.7);
  }
 }
}
function drawTile(c,x,y,t,st){
 const [sx,sy]=iso(x,y,t.h);
 let flip=0;
 if(t.t==='road')flip=roadMask(x,y);
 else if(t.t==='bridge')flip=Number(!knownRoute(x-1,y)&&!knownRoute(x+1,y));
 else if(t.t==='wall')flip=x===8&&y===8?2:Number(y===8);
 const img=ground(t.t,Math.floor(t.v*6),flip);
 c.drawImage(img,sx-34,sy-21,68,64);
 if(st===1){
  c.save();c.translate(sx,sy);diamond(c,0,0);
  if(t.h){
   c.moveTo(-32,0);c.lineTo(32,0);c.lineTo(32,t.h*HZ);c.lineTo(0,16+t.h*HZ);c.lineTo(-32,t.h*HZ);c.closePath();
  }
  c.fillStyle='#08162499';c.fill();c.restore();
 }
}
// A narrow strip joins known river cells. Draw bridges and raised terrain on top.
function drawRiverJoin(c,x,y,st){
 if(!inB(x+1,y-1))return;
 const next=T(x+1,y-1),seen=B.vis[(y-1)*B.N+x+1];
 if(!(seen||next.ex)||!['water','bridge'].includes(next.t))return;
 riverStrip(c,x,y,st,seen);
}
function riverStrip(c,x,y,st,seen){
 const [sx,sy]=iso(x,y,0);
 c.save();c.translate(sx,sy);
 c.beginPath();c.moveTo(0,-13);c.lineTo(21,-10);c.lineTo(36,-11);
 c.lineTo(64,-13);c.lineTo(64,13);c.lineTo(48,11);c.lineTo(29,10);c.lineTo(0,13);
 c.closePath();c.clip();
 const g=c.createLinearGradient(0,-13,0,13);
 g.addColorStop(0,'#284d52');g.addColorStop(.18,'#306975');
 g.addColorStop(.55,'#398793');g.addColorStop(1,'#7fc6b2');
 c.fillStyle=g;c.fillRect(0,-13,64,26);
 for(let j=0;j<37;j++){
  c.fillStyle=j%2?'#acede566':'#164c6255';
  c.fillRect((j*17+x*13)%64,(j*j*7+j+x)%23-11,2+j%6,.6);
 }
 c.fillStyle='#08162499';
 if(st===1)c.fillRect(0,-13,32,26);
 if(!seen)c.fillRect(32,-13,32,26);
 c.restore();
}
function drawObj(c,x,y,t,st){
 if(!st)return;
 const [sx,sy]=iso(x,y,t.h);
 const tree=t.t==='forest'&&terrainTrees.naturalWidth>0;
 const prop={forest:t.v<.54?0:1,hill:2,house:3,office:4,gate:5}[t.t];
 if(tree||(prop!==undefined&&scenery.naturalWidth)){
  const w=tree?58:[49,48,31,49,69,70][prop],h=tree?53:[43,41,27,40,61,66][prop];
  const dx=prop===2?-10:0,dy=prop===5?37:prop===2?0:10;
  c.save();c.translate(sx+dx,sy+dy);
  if(prop===5?y===8:t.v>.5)c.scale(-1,1);
  c.fillStyle='#20170f66';c.beginPath();c.ellipse(1,-6,w*.46,w*.15,0,0,7);c.fill();
  if(st===1)c.globalAlpha=.42;
  if(B.hl.has(x+','+y)&&!['gate','house'].includes(t.t))c.globalAlpha*=.56;
  if(OCC.has(x+','+y)&&t.t!=='gate')c.globalAlpha*=.5; // 바로 뒤에 선 부대가 가려지지 않게
  const cell=scenery.naturalWidth/3;
  const top=prop<3?0:prop===5? .925:1;
  if(tree)terrainCell(c,terrainTrees,Math.floor(t.v*5),-w/2,-h,w,h);
  else c.drawImage(scenery,prop%3*cell,top*cell,cell,cell*(prop<3?.92:2-top),-w/2,-h,w,h);
  c.restore();
  if(prop===5){
   const gate=gateAt(x,y);
   if(gate){
    const pct=gate.hp/gate.max;
    c.fillStyle='rgba(20,13,8,.92)';c.beginPath();c.roundRect(sx-22,sy-37,44,6,2);c.fill();
    c.fillStyle=pct>.5?'#ffd16e':'#e0583f';c.fillRect(sx-20,sy-35.5,40*pct,3);
   }
  }
 }
 if(t.t==='rubble'){c.fillStyle='#6a6152';for(let i=0;i<5;i++){c.beginPath();c.arc(sx-12+i*6,sy+((i*7)%5)-2,3+i%2,0,7);c.fill()}}
 if(t.fire>0&&st===2&&fxOn()){if(Math.random()<.55)fxFlame(sx,sy,1,1);if(Math.random()<.06)fxEmber(sx,sy,1);if(Math.random()<.03)fxSmoke(sx,sy,1);
  const g=c.createRadialGradient(sx,sy-4,2,sx,sy-4,30);g.addColorStop(0,`rgba(255,170,70,${.3+.06*Math.sin(ST.t/90+x)})`);g.addColorStop(1,'rgba(255,90,20,0)');c.save();c.globalCompositeOperation='lighter';c.fillStyle=g;c.beginPath();c.ellipse(sx,sy-4,30,16,0,0,7);c.fill();c.restore()}
 else if(t.fire>0){for(let i=0;i<3;i++){const ph=now()/120+i*2+x;const fx=sx-10+i*10,fy=sy-2;const s=8+Math.sin(ph)*3;c.fillStyle='rgba(255,120,30,.85)';c.beginPath();c.moveTo(fx-5,fy);c.quadraticCurveTo(fx-4,fy-s,fx,fy-s*1.8);c.quadraticCurveTo(fx+4,fy-s,fx+5,fy);c.fill();c.fillStyle='rgba(255,220,90,.9)';c.beginPath();c.moveTo(fx-2.5,fy);c.quadraticCurveTo(fx,fy-s*.9,fx+2.5,fy);c.fill()}}
}
// 4열 × 3행. 인물과 이름표는 현재 시야 안에 있는 부대에만 표시한다.
const figures=new Image();
figures.src='asset:battle-figures.webp';
const HERO_CELL={guanyu:0,zhangfei:1,zhaoyun:2,zhuge:3,huatuo:4,lubu:5,zhouyu:6};
function figureIndex(u){
 return HERO_CELL[u.key&&pkOf(u.key)] ?? (u.boss?7:u.cls==='cav'?8:9);
}
function paintFigure(c,id,x,y,h,flip=false){
 c.save();
 c.translate(x,y);
 if(flip)c.scale(-1,1);
 c.drawImage(figures,id%4*181+2,Math.floor(id/4)*181+1,177,177,-h/2,-h,h,h);
 c.restore();
}
function crest(u){
 const k=portraitKey(u);
 if(Number.isInteger(FACE[k])){
  $('#ucard .med').outerHTML=medal(k);
  return;
 }
 if(!figures.naturalWidth)return;
 const icon=$('#ucard .med');
 if(!icon)return;
 const portrait=document.createElement('canvas');
 portrait.width=portrait.height=144;
 portrait.style.cssText='width:48px;height:48px;border:1px solid #d7b36b;border-radius:50%;background:radial-gradient(#e2c896,#54321e);flex:none';
 paintFigure(portrait.getContext('2d'),figureIndex(u),72,163,165);
 icon.replaceWith(portrait);
}
// 부대가 선 자리(전장 좌표). 칸과 칸 사이를 지날 때는 높이도 이어서 바뀐다
function unitPoint(u){
 const x0=Math.floor(u.fx),y0=Math.floor(u.fy),tx=u.fx-x0,ty=u.fy-y0,hAt=(x,y)=>inB(x,y)?T(x,y).h:0;
 const h=tx||ty?lerp(lerp(hAt(x0,y0),hAt(x0+1,y0),tx),lerp(hAt(x0,y0+1),hAt(x0+1,y0+1),tx),ty):hAt(x0,y0);
 return iso(u.fx+u.ox,u.fy+u.oy,h);
}
function unitColor(u){
 return u.side==='e'?'#ff6859':u.side==='a'?'#b1a0ff':'#54f39f';
}
const faceImages=['--faces','--more'].map(key=>{
 const img=new Image();img.src=getComputedStyle(document.documentElement).getPropertyValue(key).trim().slice(4,-1).replaceAll('"','');return img;
});
// 이름표 좌표는 화면에 그릴 때마다 다시 구한다. 저장 데이터에는 넣지 않는다.
let plates=[];
/* ---- 전장 그리기 rev2 (전투 화면 전면 개선) ----
   순서: 바닥 → 바닥 장식(격자·범위·발밑 고리·땅 효과) → 높이가 있는 것과 부대를 뒤에서 앞으로 → 이름표·효과·글자 → 화면 효과
   부대와 나무·성벽은 대각선(x+y) 순서로 섞어 그려서, 뒤에 선 부대가 앞의 성벽에 가려진다. */
// m 이동 · a 공격 대상 · h 치료 대상 · t 필살기 조준 · s 필살기 범위 · f 이동한 뒤 닿는 공격 범위
const HLC={m:['rgba(64,140,255,.25)','rgba(160,210,255,.92)'],a:['rgba(240,60,45,.4)','rgba(255,160,140,.98)'],h:['rgba(80,220,140,.34)','rgba(150,255,190,.95)'],t:['rgba(243,217,143,.2)','rgba(243,217,143,.82)'],s:['rgba(255,160,40,.46)','rgba(255,215,130,.98)'],f:['rgba(240,60,45,.09)','rgba(255,125,105,.55)']};
// 이동한 뒤에 공격이 닿는 칸. 이동 범위 바깥쪽에 옅은 붉은 띠로 보여 준다(보이는 정보만 쓴다)
function fringeOf(){
 const u=B.selU;if(!u||B.state!=='move'||!B.reach||u.cls==='heal'||u.chain==='move')return null;
 if(B.reach.fringe)return B.reach.fringe;
 const s=new Set(),N=B.N;
 for(const [x,y] of B.reach.tiles)for(let dy=-u.rng;dy<=u.rng;dy++)for(let dx=-u.rng;dx<=u.rng;dx++){
  const d=Math.abs(dx)+Math.abs(dy),a=x+dx,b=y+dy;if(d<1||d>u.rng||!inB(a,b))continue;
  const k=a+','+b;if(!B.hl.has(k)&&(B.vis[b*N+a]||T(a,b).ex)&&!['water','wall','house'].includes(T(a,b).t))s.add(k)}
 return B.reach.fringe=s}
// 범위 한 칸: 옅게 채우고, 범위의 바깥 테두리만 굵게 긋는다(한 덩어리로 읽히게)
function drawHL(c,x,y,k,get){
 const [sx,sy]=tileP(x,y),col=HLC[k];
 diamond(c,sx,sy);c.fillStyle=col[0];c.fill();
 c.strokeStyle=col[1];c.lineWidth=k==='f'?.8:1.6;if(k==='f')c.setLineDash([3,3]);
 c.beginPath();
 if(get(x,y-1)!==k){c.moveTo(sx,sy-16);c.lineTo(sx+32,sy)}
 if(get(x+1,y)!==k){c.moveTo(sx+32,sy);c.lineTo(sx,sy+16)}
 if(get(x,y+1)!==k){c.moveTo(sx,sy+16);c.lineTo(sx-32,sy)}
 if(get(x-1,y)!==k){c.moveTo(sx-32,sy);c.lineTo(sx,sy-16)}
 c.stroke();if(k==='f')c.setLineDash([]);
 if(k==='a'||k==='h'){const p=.5+.5*Math.sin(ST.t/170),q=.56+.07*p;c.strokeStyle=k==='a'?`rgba(255,215,200,${.55+.45*p})`:`rgba(200,255,220,${.55+.45*p})`;c.lineWidth=1.5;
  c.beginPath();c.moveTo(sx,sy-16*q);c.lineTo(sx+32*q,sy);c.lineTo(sx,sy+16*q);c.lineTo(sx-32*q,sy);c.closePath();c.stroke()}
}
let OCC=new Set(),bgCache=null,fogBlob=null,mistPuff=null;
// 배경과 가장자리 어둠은 화면 크기가 바뀔 때만 다시 만든다(rev3: 매 화면 그라데이션을 새로 만들지 않는다)
function battleBg(){
 const key=VW+'x'+VH+'@'+DPR;if(bgCache&&bgCache.key===key)return bgCache;
 const mk=()=>{const t=document.createElement('canvas');t.width=Math.max(1,Math.round(VW*DPR/2));t.height=Math.max(1,Math.round(VH*DPR/2));return t};
 const bg=mk(),vg=mk(),w=bg.width,h=bg.height;let c=bg.getContext('2d');
 let g=c.createRadialGradient(w/2,h/2,0,w/2,h/2,Math.max(w,h)*.62);g.addColorStop(0,'#22383a');g.addColorStop(.6,'#132528');g.addColorStop(1,'#0a1316');c.fillStyle=g;c.fillRect(0,0,w,h);
 c=vg.getContext('2d');g=c.createRadialGradient(w/2,h/2,Math.min(w,h)*.45,w/2,h/2,Math.max(w,h)*.75);g.addColorStop(0,'rgba(0,0,0,0)');g.addColorStop(1,'rgba(0,0,0,.34)');c.fillStyle=g;c.fillRect(0,0,w,h);
 return bgCache={key,bg,vg}}
// 안개의 가장자리를 부드럽게 하는 얼룩과, 가 보지 않은 땅 위를 천천히 떠다니는 옅은 안개(rev3)
function fogSprites(){
 if(fogBlob)return;
 const mk=(w,h,stops)=>{const t=document.createElement('canvas');t.width=w;t.height=h;const c=t.getContext('2d');c.translate(w/2,h/2);c.scale(1,h/w);const g=c.createRadialGradient(0,0,0,0,0,w/2);stops.forEach(([o,col])=>g.addColorStop(o,col));c.fillStyle=g;c.beginPath();c.arc(0,0,w/2,0,7);c.fill();return t};
 fogBlob=mk(192,96,[[0,'rgba(24,38,41,.6)'],[.55,'rgba(24,38,41,.36)'],[1,'rgba(24,38,41,0)']]);
 mistPuff=mk(256,112,[[0,'rgba(175,210,205,.12)'],[.6,'rgba(175,210,205,.05)'],[1,'rgba(175,210,205,0)']])}
const NEAR6=[[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,-1]]; // 화면에서 그림이 겹치는 이웃 칸(네 방향 + 화면 위아래)
function drawBattle(){
 const c=ctx,dt=stageStep(),BG=battleBg();c.setTransform(DPR,0,0,DPR,0,0);c.drawImage(BG.bg,0,0,VW,VH);
 const z=camB.z*(1+ST.punch),sh=ST.shake*ST.shake*9,shx=Math.sin(ST.t/19)*sh,shy=Math.cos(ST.t/13)*sh*.7;
 c.setTransform(DPR*z,0,0,DPR*z,DPR*(VW/2-camB.x*z+shx),DPR*(VH/2-camB.y*z+shy));
 // rev3: 화면에 보이는 범위(전장 좌표) 밖의 칸과 부대는 그리지 않는다
 const vx0=camB.x-VW/2/z-42,vx1=camB.x+VW/2/z+42,vy0=camB.y-VH/2/z-30,vy1=camB.y+VH/2/z+78,inView=(sx,sy)=>sx>vx0&&sx<vx1&&sy>vy0&&sy<vy1;
 const N=B.N,river=[],diag=[],fr=fringeOf(),get=(x,y)=>B.hl.get(x+','+y)||(fr&&fr.has(x+','+y)?'f':undefined);
 const step=portrait()&&B.phase==='p'&&B.state==='move'&&B.selU&&!B.anim?forwardTile(B.selU):null;
 // 부대 그림 상태를 한 걸음 나아가게 하고, 그릴 것을 모은다
 const live=[],figs=[],baseAt=new Map(),occ=new Set();OCC=new Set();
 for(const u of B.units)if(!u.dead&&unitVisible(u))occ.add(u.x+','+u.y);
 for(const u of B.units){
  const r=rigOf(u),vis=!u.dead&&occ.has(u.x+','+u.y)&&unitVisible(u);
  if(!u.dead)r.shown=vis;
  r.crowd=vis?NEAR6.reduce((n,[dx,dy])=>n+(occ.has((u.x+dx)+','+(u.y+dy))?1:0),0):0;
  rigStep(u,r,dt);
  if(vis){live.push(u);baseAt.set(Math.round(u.fx)+','+Math.round(u.fy),u);for(const [dx,dy] of [[1,0],[0,1],[1,1]])OCC.add((u.x+dx)+','+(u.y+dy))}
  else if(!(u.dead&&r.shown&&(r.alpha>0||r.sol.some(m=>!m.gone))))continue;
  if(inView(r.ax,r.ay-20)||ST.focus.includes(u))unitFigures(c,u,r,figs);
 }
 figs.sort((a,b)=>Math.round(a.d)-Math.round(b.d)||a.y-b.y);
 // 칸 위의 장식: 범위, 고른 칸, 전진 표시, 발밑 고리. 격자선은 따로 한 번에 긋는다
 const gridPts=[];
 const deco=(x,y,t,st)=>{
  const [sx,sy]=iso(x,y,t.h),k=get(x,y);
  if(st===2&&ST.grid>.02)gridPts.push(sx,sy);
  if(k)drawHL(c,x,y,k,get);
  if(B.selU&&B.selU.x===x&&B.selU.y===y){diamond(c,sx,sy);c.strokeStyle='#f3d98f';c.lineWidth=2+Math.sin(ST.t/160)*.7;c.stroke()}
  if(step&&step[0]===x&&step[1]===y){
   c.save();c.translate(sx,sy);diamond(c,0,0);c.strokeStyle='#ffdc80';c.lineWidth=2;c.stroke();
   c.scale(1,defending()?-1:1);c.beginPath();c.moveTo(-7,3);c.lineTo(0,-3);c.lineTo(7,3);
   c.strokeStyle='#39250b';c.lineWidth=5;c.stroke();c.strokeStyle='#ffe093';c.lineWidth=3;c.stroke();c.restore()}
  const u=baseAt.get(x+','+y);if(u)drawUnitBase(c,u,rigOf(u),u.acted&&u.side==='p'&&B.phase==='p'?.7:1);
 };
 // 격자선: 평소에는 거의 보이지 않고, 부대를 고르면 또렷해진다(ST.grid). 한 번의 선 긋기로 모아 그린다
 const drawGrid=()=>{if(!gridPts.length)return;c.beginPath();for(let i=0;i<gridPts.length;i+=2){const sx=gridPts[i],sy=gridPts[i+1];c.moveTo(sx,sy-16);c.lineTo(sx+32,sy);c.lineTo(sx,sy+16);c.lineTo(sx-32,sy);c.closePath()}
  c.strokeStyle=`rgba(255,244,200,${ST.grid})`;c.lineWidth=.6;c.stroke();gridPts.length=0};
 // 1) 바닥. Unknown tiles never supply scenery or elevation.
 // 가 보지 않은 땅은 칸마다 그리지 않고 전장 전체를 한 번에 칠한 뒤, 가 본 칸만 그 위에 그린다(rev3: 그리는 양을 크게 줄인다)
 c.beginPath();c.moveTo(0,-16);c.lineTo(N*32,(N-1)*16);c.lineTo(0,(2*N-1)*16);c.lineTo(-N*32,(N-1)*16);c.closePath();c.fillStyle='#213437';c.fill();
 const edge=[],mist=[];let nT=0,nF=0;
 for(let d=0;d<2*N-1;d++){
  const row=diag[d]=[];
  for(let x=Math.max(0,d-N+1);x<=Math.min(d,N-1);x++){
   const y=d-x,[sx,sy]=iso(x,y,0);if(!inView(sx,sy))continue;
   const t=T(x,y),st=B.vis[y*N+x]?2:t.ex?1:0;
   if(st<2&&((x+1<N&&B.vis[y*N+x+1])||(x>0&&B.vis[y*N+x-1])||(y+1<N&&B.vis[(y+1)*N+x])||(y>0&&B.vis[(y-1)*N+x])))edge.push(sx,sy); // 지금 보이는 칸과 맞닿은 안개 칸
   if(!st){nF++;if((x*7+y*13)%9===0)mist.push(sx,sy,x*1.7+y*.9);continue}
   row.push([x,y,t,st]);nT++;
   if(t.t==='water'||t.t==='bridge')river.push([x,y,st]);
   if(!t.h&&t.t!=='bridge')drawTile(c,x,y,t,st);
  }
 }
 for(const [x,y,st] of river)drawRiverJoin(c,x,y,st);
 // 2) 평지의 장식과 땅 효과, 안개의 부드러운 가장자리
 for(const row of diag)for(const [x,y,t,st] of row)if(!t.h&&t.t!=='bridge')deco(x,y,t,st);
 drawGrid();
 fogSprites();
 for(let i=0;i<edge.length;i+=2)c.drawImage(fogBlob,edge[i]-42,edge[i+1]-21,84,42);
 if(!ST.q)for(let i=0;i<mist.length;i+=3){const ph=ST.t/5200+mist[i+2];c.drawImage(mistPuff,mist[i]-64+Math.sin(ph)*18,mist[i+1]-30+Math.cos(ph*.8)*7,128,56)}
 drawGroundFx(c);
 // 3) 높이가 있는 칸·나무·건물과 부대를 뒤에서 앞으로
 let fi=0;
 for(let d=0;d<2*N-1;d++){
  for(const [x,y,t,st] of diag[d]){
   if(t.h||t.t==='bridge'){drawTile(c,x,y,t,st);deco(x,y,t,st);drawGrid()}
   drawObj(c,x,y,t,st);
  }
  while(fi<figs.length&&Math.round(figs[fi].d)<=d)figs[fi++].f();
 }
 while(fi<figs.length)figs[fi++].f();
 // 맞붙은 부대에 조명: 전장을 살짝 어둡게 덮고 그 부대들만 다시 그린다
 if(ST.fk>.02){
  c.save();c.setTransform(DPR,0,0,DPR,0,0);c.fillStyle=`rgba(4,8,10,${.44*ST.fk})`;c.fillRect(0,0,VW,VH);c.restore();
  drawGroundFx(c); // 고리·균열·문양이 어두운 덮개에 가려지지 않게 다시 그린다
  const ff=[];for(const u of ST.focus){const r=RIGS.get(u);if(r&&r.shown&&B.units.includes(u)){drawUnitBase(c,u,r,1);unitFigures(c,u,r,ff)}}
  ff.sort((a,b)=>a.y-b.y);for(const f of ff)f.f();
 }
 // 4) 이름표, 공중 효과, 글자
 plates=[];const ps=clamp(1.5/camB.z,.86,1.14);
 for(const u of live.sort((a,b)=>unitPoint(a)[1]-unitPoint(b)[1])){const r=rigOf(u);if(!inView(r.ax,r.ay-40))continue;drawPlate(c,u,r,ps);if(u.stun>0)drawStun(c,u,r)}
 drawAirFx(c);drawTextFx(c);
 // 5) 화면 효과
 c.setTransform(DPR,0,0,DPR,0,0);c.drawImage(BG.vg,0,0,VW,VH);
 ST.drawn={tiles:nT,fog:nF,figs:figs.length,all:N*N};
 drawScreenFx(c);if((ST.frame=(ST.frame||0)+1)%6===1)drawMini(); // 작은 지도는 여섯 화면에 한 번만 다시 그린다
}
function sizeMini(){const m=$('#mini');const r=m.getBoundingClientRect();m.width=Math.max(1,Math.round(r.width*DPR));m.height=Math.max(1,Math.round(r.height*DPR))}
function drawMini(){const m=$('#mini');if(m.hidden||!B.N)return;if(m.width<10)sizeMini();const c=m.getContext('2d');const w=m.width,h=m.height;c.setTransform(1,0,0,1,0,0);c.clearRect(0,0,w,h);
 const N=B.N;const s=Math.min(w/(N*2),h/N)*.95;const ox=w/2,oy=(h-N*s)/2;
 for(let y=0;y<N;y++)for(let x=0;x<N;x++){const t=T(x,y);const st=B.vis[y*N+x]?2:t.ex?1:0;const cx=ox+(x-y)*s,cy=oy+(x+y)*s/2;
  c.fillStyle=st===0?'#111':st===1?shade(TCOL[t.t][0],.45):TCOL[t.t][0];c.beginPath();c.moveTo(cx,cy);c.lineTo(cx+s,cy+s/2);c.lineTo(cx,cy+s);c.lineTo(cx-s,cy+s/2);c.fill()}
 if(B.office){const [x,y]=B.office;c.fillStyle='#f3d98f';c.fillRect(ox+(x-y)*s-2,oy+(x+y)*s/2+s/2-2,4,4)}
 B.units.forEach(u=>{if(u.dead||!unitVisible(u))return;const cx=ox+(u.x-u.y)*s,cy=oy+(u.x+u.y)*s/2+s/2;c.fillStyle=u.side==='p'?'#5ff0a0':u.side==='a'?'#8fb8ff':'#ff5a3a';c.beginPath();c.arc(cx,cy,Math.max(2.2,s*.7),0,7);c.fill()});
 // viewport
 const [wx,wy]=[camB.x,camB.y];const gx=(wy/(TH/2)+wx/(TW/2))/2,gy=(wy/(TH/2)-wx/(TW/2))/2;c.strokeStyle='rgba(243,217,143,.8)';c.lineWidth=1;const vw=VW/camB.z/TW*s,vh=VH/camB.z/TH*s/2;c.strokeRect(ox+(gx-gy)*s-vw,oy+(gx+gy)*s/2-vh+s/2,vw*2,vh*2);
 B.mini={ox,oy,s};
}
$('#mini').addEventListener('pointerdown',e=>{if(!B.mini)return;const r=e.currentTarget.getBoundingClientRect();const px=(e.clientX-r.left)*DPR,py=(e.clientY-r.top)*DPR;const {ox,oy,s}=B.mini;
 const a=(px-ox)/s,b=(py-oy-s/2)/(s/2);const x=(a+b)/2,y=(b-a)/2;const p=iso(x,y,0);camB.x=p[0];camB.y=p[1];clampCam()});

