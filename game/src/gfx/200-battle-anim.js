/* ---- animation helpers ---- */
const now=()=>performance.now();
function floatText(x,y,t,c,dy=0){B.fx.push({k:'txt',x,y,t,c,t0:now(),dur:1000,dy})}
// Temporary visual effects never modify combat stats or the simulation RNG.
const reduceMotion=matchMedia('(prefers-reduced-motion: reduce)');
const effectsOn=()=>!B.skipCut&&!reduceMotion.matches;
function motion(kind,dur,params){
 if(effectsOn())B.fx.push({k:kind,t0:now(),dur,...params});
}
async function moveAnim(u,path){
 if(path.length)BEV.emit('move',{unit:uref(u),from:[u.x,u.y],to:path[path.length-1],path:path.map(p=>[p[0],p[1]])});
 for(const [x,y] of path){
  const sx=u.fx,sy=u.fy;setFace(u,x-u.x,y-u.y);
  const visible=unitVisible(u);
  if(visible&&effectsOn()){
   const mounted=u.cls==='cav',start=now();
   motion('dust',mounted?380:260,{at:unitPoint(u),mounted});
   for(;;){
    const p=Math.min(1,(now()-start)/(mounted?115:155));
    u.fx=sx+(x-sx)*p;u.fy=sy+(y-sy)*p;
    if(p>=1)break;
    await sleep(16);
   }
  }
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
  const reach=mounted?.59:.36;
  motion('dust',320,{at:from,mounted});
  for(const p of [-.1,.16,.62,1]){
   a.ox=(tx-a.x)*reach*p;a.oy=(ty-a.y)*reach*p;
   await sleep(30);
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
async function cutscene(u){
 if(!effectsOn()||!unitVisible(u))return;
 const i=FACE[portraitKey(u)],med=$('#cutMed'),c=$('#cut');
 med.classList.toggle('extra',i>=8);med.classList.toggle('face',Number.isInteger(i));
 med.textContent=Number.isInteger(i)?'':u.h;
 if(Number.isInteger(i))med.style.setProperty('--face',faceStyle(i));
 $('#cutMed').style.setProperty('--c',u.key?heroOf(u.key).c:u.color);$('#cutName').textContent=u.name;$('#cutSk').textContent=u.sk.name;
 c.hidden=false;let skip=false;c.onclick=()=>skip=true;const t0=now();while(now()-t0<1150&&!skip)await sleep(30);c.hidden=true}
// Quarter-view depth is x+y. Keep more of the screen free in front of the player.
const defending=()=>B.cfg.kind==='defense';
function frameArmy(resetZoom=false){
 const u=B.selU||B.units.find(v=>v.side==='p'&&!v.dead&&!v.acted)||B.units.find(v=>v.side==='p'&&!v.dead);
 if(!u)return;
 if(resetZoom)camB.z=portrait()?clamp(VW/270,1.15,1.8):clamp(Math.min(VW,VH)/240,1.25,2.1);
 centerOn(u.x,u.y);
}
function centerOn(x,y){
 const [px,py]=iso(x,y,T(x,y).h);
 camB.x=px;camB.y=py-32;
 if(portrait()){
  const top=$('#top').getBoundingClientRect().bottom;
  const room=$('#orders').getBoundingClientRect().top-top;
  const line=defending()?Math.max(top+115,top+room*.32):top+room*.72;
  camB.y=py+(VH/2-line)/camB.z;
 }
 clampCam();
}
function onScreen(x,y){const s=iso(x,y,0);const px=(s[0]-camB.x)*camB.z+VW/2,py=(s[1]-camB.y)*camB.z+VH/2;if(portrait())return px>38&&px<VW-38&&py>$('#top').getBoundingClientRect().bottom+100&&py<$('#orders').getBoundingClientRect().top-24;
 return px>80&&px<VW-80&&py>90&&py<VH-120}
