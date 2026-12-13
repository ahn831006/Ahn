/* ---- animation helpers ---- */
const now=()=>performance.now();
function floatText(x,y,t,c,dy=0){B.fx.push({k:'txt',x,y,t,c,t0:now(),dur:1000,dy})}
// Temporary visual effects never modify combat stats or the simulation RNG.
const reduceMotion=matchMedia('(prefers-reduced-motion: reduce)');
const effectsOn=()=>!B.skipCut&&!reduceMotion.matches;
function motion(kind,dur,params){
 if(effectsOn())B.fx.push({k:kind,t0:now(),dur,...params});
}
// 전투 연출의 임시 정보는 개체와 저장 데이터에 넣지 않는다.
const steps=new WeakMap(),recoils=new WeakMap();
function visibleActor(ref){
 if(!ref||scene!=='battle'||!B.units)return null;
 const u=B.units.find(v=>v.id===ref.id);
 return u&&unitVisible(u)?u:null;
}
BEV.on('hit',e=>{
 const u=visibleActor(e.target);
 if(!u||!effectsOn()||e.dmg<=0)return;
 const a=visibleActor(e.src);
 const [x,y]=unitPoint(u),[sx,sy]=a?unitPoint(a):[x,y-1];
 const len=Math.max(1,Math.hypot(x-sx,y-sy));
 recoils.set(u,{t:now(),dx:(x-sx)*10/len,dy:(y-sy)*7/len});
 motion('shock',e.killed?540:290,{at:[x,y-13],end:e.killed});
});
BEV.on('counter',e=>{
 const u=visibleActor(e.attacker);
 if(!u||!visibleActor(e.target)||!effectsOn())return;
 motion('reply',580,{at:unitPoint(u)});
});
function drawResponse(c,f,p){
 c.save();c.translate(...f.at);
 c.globalAlpha=Math.min(1,4*(1-p));
 c.globalCompositeOperation='lighter';
 const radius=(f.end?42:24)*(1-p)+2;
 const g=c.createRadialGradient(0,0,0,0,0,radius);
 g.addColorStop(0,'#fff8db');g.addColorStop(.26,'#ffbe63bc');g.addColorStop(1,'#ed671800');
 c.fillStyle=g;c.fillRect(-radius,-radius,radius*2,radius*2);
 for(let i=0;i<(f.end?24:11);i++){
  const a=i*2.4,d=(f.end?56:28)*(1-(1-p)**2)*(.55+i%4*.15);
  const x=d*Math.cos(a),y=.7*d*Math.sin(a)-18*p+27*p*p;
  c.fillStyle=i%3?'#ffb76d':'#fff4c5';c.fillRect(x,y,1.6*(1-p),2);
 }
 c.restore();
}
async function moveAnim(u,path){
 if(path.length)BEV.emit('move',{unit:uref(u),from:[u.x,u.y],to:path[path.length-1],path:path.map(p=>[p[0],p[1]])});
 for(const [x,y] of path){
  const sx=u.fx,sy=u.fy;setFace(u,x-u.x,y-u.y);
  const visible=unitVisible(u)&&(u.side!=='e'||unitVisible({...u,x,y}));
  if(visible&&effectsOn()){
   const mounted=u.cls==='cav',start=now();
   motion('dust',mounted?380:260,{at:unitPoint(u),mounted});
   const [dx,dy]=iso(x-u.x,y-u.y,0);
   const step={dx:dx/32,dy:dy/16,p:0,phase:0};
   steps.set(u,step);
   for(;;){
    const p=Math.min(1,(now()-start)/(mounted?145:185));
    step.p=p;step.phase=p*Math.PI*2;
    u.fx=sx+(x-sx)*p;u.fy=sy+(y-sy)*p;
    if(p>=1||!effectsOn())break;
    await sleep(16);
   }
  }
  steps.delete(u);
  u.fx=u.x=x;u.fy=u.y=y;
  if(u.side!=='e')computeVision();
 }
}
async function lunge(a,tx,ty,hit=0){
 if(!effectsOn()||!unitVisible(a)||!B.vis[ty*B.N+tx])return;
 const target=unitAt(tx,ty);
 if(target&&!unitVisible(target))return;
 const from=unitPoint(a),to=iso(tx,ty,T(tx,ty).h);
 const ranged=['arc','str','heal'].includes(a.cls);
 const mounted=a.cls==='cav';
 if(ranged){
  motion('volley',380,{from,to,cls:a.cls});
  await sleep(365);
 }else{
  const reach=mounted?.58:.43;
  motion('dust',320,{at:from,mounted});
  for(const p of [-.12,-.08,.07,.38,.8,1]){
   a.ox=(tx-a.x)*reach*p;a.oy=(ty-a.y)*reach*p;
   await sleep(24);
  }
 }
 if(a.cls!=='heal')motion('impact',350,{to,hit,sign:to[0]>=from[0]?1:-1});
 for(const p of [.76,.33,0]){
  a.ox*=p;a.oy*=p;
  if(!ranged)await sleep(32);
 }
}
function drawMotion(c,f,p){
 c.save();
 if(f.k==='dust'){
  c.translate(...f.at);
  c.globalAlpha=(1-p)*.54;
  for(let i=0;i<(f.mounted?9:4);i++){
   c.fillStyle=i%2?'#eed396':'#bfa371';
   c.beginPath();c.ellipse(Math.sin(i*4)*(6+11*p),Math.cos(i)*4-8*p,2+4*p,1+3*p,0,0,7);c.fill();
  }
 }else if(f.k==='volley'){
  const [x,y]=f.from,[tx,ty]=f.to;
  const arrows=f.cls==='arc',color=f.cls==='heal'?'#95ffb9':arrows?'#fff0bc':'#aff6ff';
  c.lineCap='round';
  for(let i=-1;i<=1;i++){
   const q=clamp(p*1.15-.07*(i+1),0,1);
   if(q===0||q===1)continue;
   const height=(arrows?35:16)+i*6;
   const point=t=>[x+(tx-x)*t+i*5,y-17+(ty-y)*t-4*height*t*(1-t)];
   c.beginPath();
   for(let j=0;j<=8;j++)c.lineTo(...point(Math.max(0,q-j*.03)));
   c.strokeStyle=color+'99';c.lineWidth=1.6;c.stroke();
   c.save();c.translate(...point(q));c.rotate(Math.atan2(ty-y-4*height*(1-2*q),tx-x));
   c.fillStyle=color;
   if(arrows){
    c.fillRect(-12,-.7,11,1.4);c.beginPath();c.moveTo(3,0);c.lineTo(-3,-2);c.lineTo(-3,2);c.fill();
   }else{
    c.shadowBlur=9;c.shadowColor=color;c.beginPath();c.arc(0,0,3,0,7);c.fill();
   }
   c.restore();
  }
 }else if(f.k==='impact'){
  c.translate(f.to[0],f.to[1]-14);c.scale(f.sign,1);
  c.rotate([-.6,.75,-1.3][f.hit%3]);
  c.globalAlpha=1-p*p;c.lineCap='round';
  for(const [width,color] of [[8,'#ff984990'],[3,'#fff9cf']]){
   c.strokeStyle=color;c.lineWidth=width*(1-p)+.2;
   c.beginPath();c.arc(-3,16,28,3.65+p,3.7+Math.min(1,p*5)*2.1);c.stroke();
  }
  for(let i=0;i<14;i++){
   const a=i*2.4,r=4+(i%4+2)*6*p;
   c.strokeStyle=i%2?'#ffe77a':'#ff9355';c.lineWidth=1.3;
   c.beginPath();c.moveTo(r*Math.cos(a),r*Math.sin(a)+p*p*12);
   c.lineTo((r+5)*Math.cos(a),(r+5)*Math.sin(a)+p*p*12);c.stroke();
  }
 }
 c.restore();
}
// 세로형 원화는 첫 발동 때만 크게 보여 준다. 다시 발동하면 같은 전투 안에서는 짧은 이름표로 전환한다.
const skillPictures={
 guanyu:'asset:skill-guanyu.webp',zhangfei:'asset:skill-zhangfei.webp',
 zhaoyun:'asset:skill-zhaoyun.webp',zhuge:'asset:skill-zhuge.webp',
 liubei:'asset:skill-liubei.webp',lubu:'asset:skill-lubu.webp',lubu_mage:'asset:skill-lubu_mage.webp'
};
const seenSkills=new WeakMap();
function fieldPortrait(u){return (u.key&&R[u.key]?.variant)||portraitKey(u)}
async function cutscene(u){
 if(!effectsOn()||!unitVisible(u))return;
 const k=fieldPortrait(u),picture=skillPictures[k];
 const i=FACE[portraitKey(u)],med=$('#cutMed'),c=$('#cut');
 if(!seenSkills.has(B))seenSkills.set(B,new Set());
 const id=u.id+'-'+u.sk.name,seen=seenSkills.get(B);
 const full=picture&&!seen.has(id);
 const duration=seen.has(id)?650:full?1500:1050;
 seen.add(id);
 c.classList.toggle('illustrated',!!full);
 if(full)c.style.setProperty('--painting','url("'+picture+'")');
 c.style.setProperty('--light',({guanyu:'#8eeaca',zhaoyun:'#b9dcff',lubu_mage:'#e3afff',zhuge:'#cad7ff'})[k]||'#ffd185');
 med.classList.toggle('extra',i>=8);med.classList.toggle('face',Number.isInteger(i));
 med.textContent=Number.isInteger(i)?'':u.h;
 if(Number.isInteger(i))med.style.setProperty('--face',faceStyle(i));
 med.style.setProperty('--c',u.key?heroOf(u.key).c:u.color);
 $('#cutName').textContent=u.name;$('#cutSk').textContent=u.sk.name;
 let skip=false,pressed=false;
 c.setAttribute('role','button');c.setAttribute('aria-label',u.name+' '+u.sk.name+' 연출 건너뛰기');
 // 캔버스에서 손을 뗄 때 뒤따라오는 합성 click은 새 입력이 아니다.
 c.tabIndex=0;c.onpointerdown=()=>pressed=true;
 c.onpointercancel=()=>pressed=false;
 c.onclick=e=>{if(pressed||e.detail===0)skip=true};
 c.onkeydown=e=>{if(['Enter',' ','Escape'].includes(e.key)){e.preventDefault();skip=true}};
 c.hidden=false;
 const t0=now();
 try{
  while(now()-t0<duration&&!skip&&effectsOn())await sleep(24);
 }finally{
  c.hidden=true;c.onpointerdown=null;c.onpointercancel=null;c.onclick=null;c.onkeydown=null;
  c.classList.remove('illustrated');c.style.removeProperty('--painting');
 }
}
// Quarter-view depth is x+y. Keep more of the screen free in front of the player.
const defending=()=>B.cfg.kind==='defense';
function frameArmy(resetZoom=false){
 const u=B.selU||B.units.find(v=>v.side==='p'&&!v.dead&&!v.acted)||B.units.find(v=>v.side==='p'&&!v.dead);
 if(!u)return;
 if(resetZoom)camB.z=portrait()?clamp(VW/(defending()?270:211),1.25,2.08):clamp(Math.min(VW,VH)/240,1.25,2.1);
 centerOn(u.x,u.y);
}
function centerOn(x,y){
 const [px,py]=iso(x,y,T(x,y).h);
 camB.x=px;camB.y=py-32;
 if(portrait()){
  const top=$('#top').getBoundingClientRect().bottom;
  const room=$('#orders').getBoundingClientRect().top-top;
  const line=defending()?Math.max(top+115,top+room*.32):top+room*.69;
  camB.y=py+(VH/2-line)/camB.z;
 }
 clampCam();
}
function onScreen(x,y){const s=iso(x,y,0);const px=(s[0]-camB.x)*camB.z+VW/2,py=(s[1]-camB.y)*camB.z+VH/2;if(portrait())return px>38&&px<VW-38&&py>$('#top').getBoundingClientRect().bottom+100&&py<$('#orders').getBoundingClientRect().top-24;
 return px>80&&px<VW-80&&py>90&&py<VH-120}
