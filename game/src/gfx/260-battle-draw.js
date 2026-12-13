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
  const cell=scenery.naturalWidth/3;
  const top=prop<3?0:prop===5? .925:1;
  if(tree)terrainCell(c,terrainTrees,Math.floor(t.v*5),-w/2,-h,w,h);
  else c.drawImage(scenery,prop%3*cell,top*cell,cell,cell*(prop<3?.92:2-top),-w/2,-h,w,h);
  c.restore();
  if(prop===5){
   const gate=gateAt(x,y);
   if(gate){
    const pct=gate.hp/gate.max;
    c.fillStyle='#251810';c.fillRect(sx-21,sy-36,42,5);
    c.fillStyle=pct>.5?'#ffd16e':'#e0583f';c.fillRect(sx-20,sy-35,40*pct,3);
   }
  }
 }
 if(t.t==='rubble'){c.fillStyle='#6a6152';for(let i=0;i<5;i++){c.beginPath();c.arc(sx-12+i*6,sy+((i*7)%5)-2,3+i%2,0,7);c.fill()}}
 if(t.fire>0){for(let i=0;i<3;i++){const ph=now()/120+i*2+x;const fx=sx-10+i*10,fy=sy-2;const s=8+Math.sin(ph)*3;c.fillStyle='rgba(255,120,30,.85)';c.beginPath();c.moveTo(fx-5,fy);c.quadraticCurveTo(fx-4,fy-s,fx,fy-s*1.8);c.quadraticCurveTo(fx+4,fy-s,fx+5,fy);c.fill();c.fillStyle='rgba(255,220,90,.9)';c.beginPath();c.moveTo(fx-2.5,fy);c.quadraticCurveTo(fx,fy-s*.9,fx+2.5,fy);c.fill()}}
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
function unitPoint(u){
 const x=Math.round(u.fx),y=Math.round(u.fy);
 return iso(u.fx+u.ox,u.fy+u.oy,inB(x,y)?T(x,y).h:0);
}
function unitColor(u){
 return u.side==='e'?'#ff6859':u.side==='a'?'#b1a0ff':'#54f39f';
}
const faceImages=['--faces','--more'].map(key=>{
 const img=new Image();img.src=getComputedStyle(document.documentElement).getPropertyValue(key).trim().slice(4,-1).replaceAll('"','');return img;
});
function badge(c,u,r){
 const key=portraitKey(u)||ORDER.find(k=>heroOf(k).name===u.name);
 const i=FACE[key]??(u.side==='e'?31:32),big=i>=8,j=big?i-8:i;
 const img=faceImages[+big],n=big?5:4,l=img.naturalWidth/n;
 if(!l)return;
 c.save();c.beginPath();c.arc(0,-21,r,0,Math.PI*2);c.clip();
 c.drawImage(img,(j%n)*l,Math.floor(j/n)*l,l,l,-r,-21-r,2*r,2*r);
 c.restore();c.beginPath();c.arc(0,-21,r,0,Math.PI*2);c.strokeStyle=unitColor(u);c.lineWidth=1.55;c.stroke();
}
// 바라보는 방향을 발밑 바깥쪽의 작은 화살촉으로 표시한다 (방향 rev1). 그림이 들어오면 교체 대상
function drawFacing(c,u){
 if(u.fdx==null)return;
 const [dx,dy]=iso(u.fdx,u.fdy,0);
 c.save();c.globalAlpha=1;c.translate(dx*.68,dy*.68);c.rotate(Math.atan2(dy,dx));
 c.beginPath();c.moveTo(7,0);c.lineTo(-4,-4);c.lineTo(-2,0);c.lineTo(-4,4);c.closePath();
 c.fillStyle='#ffe594';c.fill();c.strokeStyle='rgba(20,15,7,.9)';c.lineWidth=1.2;c.stroke();c.restore();
}
function drawUnit(c,u){
 if(!figures.naturalWidth)return basicUnit(c,u);
 const [x,y]=unitPoint(u),active=B.selU===u,enemy=u.side==='e';
 const flip=B.cfg.kind==='defense'?!enemy:enemy;
 c.save();
 c.translate(x,y);
 if(u.acted&&u.side==='p'&&B.phase==='p')c.globalAlpha=.65;
 c.fillStyle='rgba(20,15,7,.47)';
 c.strokeStyle=active?'#ffe594':unitColor(u);
 c.lineWidth=active?2:1;
 c.beginPath();c.ellipse(0,0,23,8,0,0,Math.PI*2);c.fill();c.stroke();
 // 현재 병력에 따라 한 명에서 네 명까지 호위병을 그린다.
 const n=clamp(Math.ceil(4*u.troops/u.max),1,4);
 const moving=(Math.abs(u.fx-u.x)+Math.abs(u.fy-u.y))>0;
 const stride=moving?Math.sin((u.fx+u.fy)*Math.PI*2):0;
 const files=[[-20,-3],[20,-3],[-12,-7],[12,-7]];
 for(let i=n-1;i>=0;i--){
  const [dx,dy]=files[i];
  paintFigure(c,enemy?11:10,dx,dy+stride*(i%2?1:-1),19,flip);
 }
 const h=u.boss?49:u.cls==='cav'?40:35;
 paintFigure(c,figureIndex(u),0,5-Math.abs(stride)*2,22,flip);
 badge(c,u,u.boss?17:13);
 drawFacing(c,u);
 c.restore();
}
function basicUnit(c,u){
 const tx=Math.round(u.fx),ty=Math.round(u.fy);const h=inB(tx,ty)?T(tx,ty).h:0;const [sx0,sy0]=iso(u.fx+u.ox,u.fy+u.oy,h);const sx=sx0,sy=sy0;
 const sc=u.boss?1.35:1;const col=u.color;const dimA=u.side==='p'&&u.acted&&B.phase==='p';
 c.save();if(dimA)c.globalAlpha=.6;
 c.fillStyle='rgba(0,0,0,.3)';c.beginPath();c.ellipse(sx,sy+2,24*sc,9*sc,0,0,7);c.fill();
 if(u.boss){c.strokeStyle=`rgba(255,210,60,${.5+Math.sin(now()/200)*.3})`;c.lineWidth=2;c.beginPath();c.ellipse(sx,sy+2,30,12,0,0,7);c.stroke()}
 // soldiers
 const n=Math.max(1,Math.ceil(5*u.troops/u.max));const pos=[[-17,-3],[15,-4],[-10,6],[10,7],[1,-9]];
 for(let i=0;i<n;i++){const [ox,oy]=pos[i];const px=sx+ox,py=sy+oy;c.fillStyle=shade(col,.7);c.fillRect(px-3,py-11,6,9);c.fillStyle='#2a2018';c.fillRect(px-3,py-3,2,4);c.fillRect(px+1,py-3,2,4);c.fillStyle='#e0c09a';c.beginPath();c.arc(px,py-13.5,2.6,0,7);c.fill();c.fillStyle='#3a3026';c.fillRect(px-3,py-17,6,2.2);
  c.strokeStyle='#8a7a5a';c.lineWidth=1;c.beginPath();c.moveTo(px+4,py-2);c.lineTo(px+4,py-22);c.stroke();c.fillStyle='#ccc';c.fillRect(px+3,py-25,2,4)}
 // general
 c.save();c.translate(sx,sy);c.scale(sc,sc);
 let by=-14;
 if(u.cls==='cav'){c.fillStyle='#5b3e26';c.beginPath();c.ellipse(0,-12,13,6,0,0,7);c.fill();c.fillStyle='#4a3220';c.fillRect(-10,-8,3,9);c.fillRect(7,-8,3,9);c.fillRect(-4,-8,3,8);c.fillRect(3,-8,3,8);c.fillStyle='#5b3e26';c.beginPath();c.moveTo(10,-14);c.lineTo(17,-24);c.lineTo(20,-21);c.lineTo(14,-10);c.fill();by=-22}
 c.fillStyle=col;c.beginPath();c.moveTo(-7,by+4);c.lineTo(7,by+4);c.lineTo(5,by-12);c.lineTo(-5,by-12);c.closePath();c.fill();
 c.fillStyle=shade(col,.6);c.fillRect(-5,by-12,3,16);c.fillStyle='#c9a24a';c.fillRect(-6,by-6,12,2);
 c.fillStyle='#e8c9a0';c.beginPath();c.arc(0,by-16,4.6,0,7);c.fill();
 c.fillStyle=u.boss?'#e2b326':'#2a2420';c.beginPath();c.arc(0,by-17.5,5,Math.PI,0);c.fill();if(u.boss){c.fillRect(-5,by-18,10,2)}
 // weapon
 c.strokeStyle='#4a3a28';c.lineWidth=1.6;c.beginPath();c.moveTo(-9,by+6);c.lineTo(-9,by-30);c.stroke();c.fillStyle='#d8dde0';c.beginPath();c.moveTo(-9,by-30);c.lineTo(-6,by-24);c.lineTo(-12,by-24);c.fill();
 // banner
 c.strokeStyle='#2a1f14';c.lineWidth=1.5;c.beginPath();c.moveTo(10,by+4);c.lineTo(10,by-34);c.stroke();
 const wv=Math.sin(now()/260+u.id)*1.5;c.fillStyle=col;c.beginPath();c.moveTo(10,by-34);c.lineTo(28,by-33+wv);c.lineTo(28,by-17+wv);c.lineTo(10,by-18);c.fill();c.strokeStyle='#c9a24a';c.lineWidth=1;c.stroke();
 c.fillStyle='#fff';c.font='900 11px "Noto Serif KR",serif';c.textAlign='center';c.fillText(u.h,19,by-21.5+wv);
 c.restore();
 c.restore();
}
// 이름표 좌표는 화면에 그릴 때마다 다시 구한다. 저장 데이터에는 넣지 않는다.
let plates=[];
function drawLabels(c,units){
 plates=[];
 c.save();
 const bodies=units.map(unitPoint);
 const scale=clamp(1.6/camB.z,.82,1.8);
 c.font='bold '+(8*scale)+'px system-ui';
 c.textAlign='center';c.textBaseline='middle';
 for(const u of units){
  const [x,y]=unitPoint(u),selected=u===B.selU;
  const compact=camB.z<1.18&&!selected;
  const text=(u.stun?'★ ':u.defend?'◆ ':'')+(compact?u.name.slice(0,2):u.name);
  const w=Math.max(31*scale,c.measureText(text).width+7*scale),h=21*scale;
  let top=y-(u.boss?50:39)-h;
  const collision=()=>plates.some(p=>Math.abs(p.x-x)<(p.w+w)/2+1&&Math.abs(p.top-top)<h+1);
  const coversFace=()=>bodies.some(([bx,by])=>Math.abs(bx-x)<w/2+9&&top<by-10&&top+h>by-36);
  if(coversFace())top=y+10;
  if(coversFace()||collision()){
   top=y-(u.boss?50:39)-h;
   while(collision()||coversFace())top-=h+1;
  }
  plates.push({x,top,w,h,u});
  const tone=selected?'#ffda74':unitColor(u);
  c.strokeStyle=tone;c.lineWidth=.65*scale;
  if(top+h<y-41){c.beginPath();c.moveTo(x,top+h);c.lineTo(x,y-35);c.stroke()}
  c.fillStyle='#10191df2';
  c.beginPath();c.roundRect(x-w/2,top,w,h,2*scale);c.fill();c.stroke();
  c.fillStyle=u.acted&&u.side==='p'?'#c2bdae':'#fff8e8';
  c.fillText(text,x,top+h*.23);c.fillText(fmt(u.troops),x,top+h*.65);
  c.fillStyle=tone;
  c.fillRect(x-w/2+1,top+h-2.5*scale,(w-2)*u.troops/u.max,1.6*scale);
  c.fillStyle='#7ba2ff';c.fillRect(x-w/2+1,top+h-scale,(w-2)*u.mp/100,scale);
 }
 c.restore();
}
function drawFx(c){
 const t=now();B.fx=B.fx.filter(f=>t-f.t0<f.dur);
 for(const f of B.fx){const p=(t-f.t0)/f.dur;
  if(!effectsOn()&&f.k!=='txt')continue;
  if(f.k==='dust'||f.k==='impact'||f.k==='volley'){drawMotion(c,f,p);continue}
  if(f.k==='txt'){const [sx,sy]=iso(f.x,f.y,T(f.x,f.y).h);c.globalAlpha=1-p*p;c.font='900 15px "Noto Sans KR",sans-serif';c.textAlign='center';c.lineWidth=3.5;c.strokeStyle='#000';c.strokeText(f.t,sx,sy-48-p*30+f.dy);c.fillStyle=f.c;c.fillText(f.t,sx,sy-48-p*30+f.dy);c.globalAlpha=1}
  if(f.k==='ring'){const [sx,sy]=iso(f.x,f.y,0);c.strokeStyle=f.c;c.globalAlpha=1-p;c.lineWidth=6*(1-p)+1;c.beginPath();c.ellipse(sx,sy,(f.r+.5)*TW*p,(f.r+.5)*TH*p,0,0,7);c.stroke();c.globalAlpha=1}
  if(f.k==='fire'){for(const [x,y] of f.tiles){
   if(!B.vis[y*B.N+x])continue;
   c.save();c.translate(...iso(x,y,T(x,y).h));
   for(let i=0;i<7;i++){
    const q=(p+i*.37)%1;
    c.globalAlpha=(1-p)*(1-q);
    c.fillStyle=i%2?'#ffb43e':'#f55214';
    const dx=Math.sin(i*17)*14+q*7,dy=-q*46;
    c.beginPath();c.ellipse(dx,dy,4*(1-q),12*(1-q),.35,0,7);c.fill();
   }
   c.restore();
   const [sx,sy]=iso(x,y,T(x,y).h);c.globalAlpha=1-p;const g=c.createRadialGradient(sx,sy-10,2,sx,sy-10,30);g.addColorStop(0,'rgba(255,230,120,.95)');g.addColorStop(1,'rgba(255,80,20,0)');c.fillStyle=g;c.beginPath();c.arc(sx,sy-10,30+p*10,0,7);c.fill();c.globalAlpha=1}}
  if(f.k==='heal'){const [sx,sy]=iso(f.x,f.y,0);c.fillStyle=`rgba(127,224,168,${1-p})`;for(let i=0;i<6;i++){const a=i/6*6.28+p*3;c.beginPath();c.arc(sx+Math.cos(a)*18,sy-20-p*30+Math.sin(a)*6,2.5,0,7);c.fill()}}
  if(f.k==='bolt'){const [sx,sy]=iso(f.x,f.y,0);c.strokeStyle=`rgba(255,240,150,${1-p})`;c.lineWidth=3;c.beginPath();let x=sx,y=sy-220;c.moveTo(x,y);while(y<sy-10){y+=24;x+=Math.sin(y*73+Math.floor(p*8))*11;c.lineTo(x,y)}c.stroke()}
  if(f.k==='dragon'&&f.pts.length>1){const pts=f.pts.map(([x,y])=>iso(x,y,0));const L=pts.length-1;const head=Math.min(L,p*1.4*L);
   c.lineCap='round';for(let pass=0;pass<2;pass++){c.beginPath();for(let s=0;s<=head*8;s++){const q=s/8;const i=Math.min(L-1,Math.floor(q)),fr=q-i;const a=pts[i],b=pts[Math.min(L,i+1)];const x=a[0]+(b[0]-a[0])*fr,y=a[1]+(b[1]-a[1])*fr-26+Math.sin(q*2.2-t/90)*10;s?c.lineTo(x,y):c.moveTo(x,y)}
    c.strokeStyle=pass?`rgba(190,255,220,${1-p*.6})`:`rgba(40,170,110,${.9-p*.5})`;c.lineWidth=pass?5:16;c.stroke()}
   const q=head,i=Math.min(L-1,Math.floor(q)),fr=q-i,a=pts[i],b=pts[Math.min(L,i+1)];const hx=a[0]+(b[0]-a[0])*fr,hy=a[1]+(b[1]-a[1])*fr-26+Math.sin(q*2.2-t/90)*10;
   c.fillStyle='#2fbf7a';c.beginPath();c.arc(hx,hy,11,0,7);c.fill();c.fillStyle='#f3d98f';c.beginPath();c.arc(hx+4,hy-3,2.5,0,7);c.fill();c.strokeStyle='#f3d98f';c.lineWidth=1.5;c.beginPath();c.moveTo(hx,hy-8);c.lineTo(hx-8,hy-20);c.moveTo(hx+4,hy-8);c.lineTo(hx+8,hy-21);c.stroke()}
 }
}
const HLC={m:['rgba(17,162,173,.28)','rgba(159,255,239,.68)'],a:['rgba(235,70,55,.38)','rgba(255,140,120,.9)'],h:['rgba(80,220,140,.35)','rgba(150,255,190,.9)'],t:['rgba(243,217,143,.22)','rgba(243,217,143,.7)'],s:['rgba(255,170,50,.5)','rgba(255,210,120,.95)']};
function drawBattle(){
 const c=ctx;c.setTransform(DPR,0,0,DPR,0,0);const fog=c.createRadialGradient(VW*.5,VH*.51,0,VW*.5,VH*.51,Math.max(VW,VH)*.58);
 fog.addColorStop(0,'#354849');fog.addColorStop(.65,'#192e32');fog.addColorStop(1,'#0e191d');
 c.fillStyle=fog;c.fillRect(0,0,VW,VH);
 const z=camB.z;c.setTransform(DPR*z,0,0,DPR*z,DPR*(VW/2-camB.x*z),DPR*(VH/2-camB.y*z));
 const N=B.N,tiles=[],river=[];
 // Paint diagonals back to front. Unknown tiles never supply scenery or elevation.
 for(let d=0;d<2*N-1;d++){
  for(let x=Math.max(0,d-N+1);x<=Math.min(d,N-1);x++){
   const y=d-x,t=T(x,y),st=B.vis[y*N+x]?2:t.ex?1:0;
   if(!st)continue;
   tiles.push([x,y,t,st]);
   if(t.t==='water'||t.t==='bridge')river.push([x,y,st]);
   if(!t.h&&t.t!=='bridge')drawTile(c,x,y,t,st);
  }
 }
 for(const [x,y,st] of river)drawRiverJoin(c,x,y,st);
 for(const [x,y,t,st] of tiles){
  if(t.h||t.t==='bridge')drawTile(c,x,y,t,st);
  diamond(c,...iso(x,y,t.h));c.strokeStyle='#fff4c83f';c.lineWidth=.6;c.stroke();
  drawObj(c,x,y,t,st);
  const hk=B.hl.get(x+','+y);
  if(hk){
   const [sx,sy]=iso(x,y,t.h);
   diamond(c,sx,sy);c.fillStyle=HLC[hk][0];c.fill();
   c.strokeStyle=HLC[hk][1];c.lineWidth=1.5;c.stroke();
  }
  if(B.selU&&B.selU.x===x&&B.selU.y===y){
   const [sx,sy]=iso(x,y,t.h);
   diamond(c,sx,sy);c.strokeStyle='#f3d98f';c.lineWidth=2.5+Math.sin(now()/160);c.stroke();
  }
 }
 if(portrait()&&B.phase==='p'&&B.state==='move'&&B.selU&&!B.anim){
  const step=forwardTile(B.selU);
  if(step){
   const [x,y]=step,[sx,sy]=iso(x,y,T(x,y).h);
   c.save();c.translate(sx,sy);diamond(c,0,0);c.strokeStyle='#ffdc80';c.lineWidth=2;c.stroke();
   c.scale(1,defending()?-1:1);c.beginPath();c.moveTo(-7,3);c.lineTo(0,-3);c.lineTo(7,3);
   c.strokeStyle='#39250b';c.lineWidth=5;c.stroke();c.strokeStyle='#ffe093';c.lineWidth=3;c.stroke();c.restore();
  }
 }
 const units=B.units.filter(u=>!u.dead&&unitVisible(u)).sort((a,b)=>unitPoint(a)[1]-unitPoint(b)[1]);
 for(const u of units)drawUnit(c,u);
 drawLabels(c,units.reverse());
 drawFx(c);drawMini();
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

