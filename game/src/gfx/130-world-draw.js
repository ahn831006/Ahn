/* ---- world drawing ---- */
// 배경만 교체한다. 도로·도시·터치 좌표는 기존 월드 좌표를 사용한다.
const landscape = new Image();
landscape.src = 'asset:world-landscape.webp';
function drawWorld(dim){
 const c=ctx,z=camW.z;
 c.setTransform(DPR,0,0,DPR,0,0);
 const sea=c.createLinearGradient(0,0,VW,VH);sea.addColorStop(0,'#16232b');sea.addColorStop(1,'#0d171d');c.fillStyle=sea;c.fillRect(0,0,VW,VH);
 c.setTransform(DPR*z,0,0,DPR*z,DPR*(VW/2-camW.x*z),DPR*(VH/2-camW.y*z));
 const painted=landscape.complete && landscape.naturalWidth>0;
 if(painted){
  c.drawImage(landscape,-50,-35,1150,810);
  c.fillStyle='rgba(11,28,30,.24)';
  c.fillRect(-50,-35,1150,810);
  for(const [x,y,dx,dy] of [[-50,0,80,0],[1100,0,-95,0],[0,-35,0,100],[0,775,0,-90]]){
   const fade=c.createLinearGradient(x,y,x+dx,y+dy);
   fade.addColorStop(0,"#132029");fade.addColorStop(1,"rgba(19,32,41,0)");
   c.fillStyle=fade;c.fillRect(-50,-35,1150,810);
  }
 }else{
 // sea waves
 c.strokeStyle='rgba(120,170,190,.08)';c.lineWidth=1;for(let i=0;i<14;i++){c.beginPath();const y=80+i*48;for(let x=760;x<1100;x+=20)c.lineTo(x,y+Math.sin(x/30+i)*4);c.stroke()}
 // land
 c.beginPath();LAND.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.closePath();
 const lg=c.createLinearGradient(0,0,0,720);lg.addColorStop(0,'#cdbb8c');lg.addColorStop(1,'#bba674');c.fillStyle=lg;c.fill();
 c.lineWidth=3;c.strokeStyle='#5a4a2a';c.stroke();c.lineWidth=8;c.strokeStyle='rgba(90,74,42,.18)';c.stroke();
 // mountains
 for(const [x,y,s] of MOUNT){c.beginPath();c.moveTo(x-s,y+s*.45);c.quadraticCurveTo(x-s*.3,y-s*.4,x,y-s*.75);c.quadraticCurveTo(x+s*.35,y-s*.3,x+s,y+s*.45);c.closePath();c.fillStyle='rgba(98,86,58,.55)';c.fill();
  c.beginPath();c.moveTo(x,y-s*.75);c.quadraticCurveTo(x+s*.35,y-s*.3,x+s,y+s*.45);c.lineTo(x+s*.1,y+s*.45);c.closePath();c.fillStyle='rgba(60,50,30,.45)';c.fill()}
 // rivers
 c.lineCap='round';c.lineJoin='round';
 for(const rv of RIVERS){c.beginPath();rv.forEach(([x,y],i)=>{if(!i)c.moveTo(x,y);else{const [px,py]=rv[i-1];c.quadraticCurveTo(px,py,(px+x)/2,(py+y)/2)}});c.lineTo(...rv[rv.length-1]);c.strokeStyle='#4f7f95';c.lineWidth=6;c.stroke();c.strokeStyle='rgba(170,210,225,.5)';c.lineWidth=2;c.stroke()}
 }
 c.lineCap='round';c.lineJoin='round';
 // roads
 const now=performance.now();
 for(const [a,b] of ROADS){const A=W.cities[a],Bc=W.cities[b];c.beginPath();c.moveTo(A.x,A.y);c.lineTo(Bc.x,Bc.y);
  if(painted){c.strokeStyle='rgba(24,15,6,.65)';c.lineWidth=6;c.stroke()}
  if(A.owner===Bc.owner&&A.owner>=0&&A.owner<4){c.setLineDash([]);c.strokeStyle=oColor(A.owner);c.lineWidth=5;c.globalAlpha=.85;c.stroke();c.globalAlpha=1}
  else{c.setLineDash([7,6]);c.strokeStyle=painted?'#ffe1a3':'rgba(70,52,28,.75)';c.lineWidth=2.2;c.stroke();c.setLineDash([])}}
 // attack targets
 const tgts=sel>=0?attackTargets(sel):[];
 // cities
 c.textAlign='center';
 for(const ct of W.cities){const r=SIZE[ct.size].r,col=oColor(ct.owner);
  if(ct.id===sel){c.beginPath();c.arc(ct.x,ct.y,r+10+Math.sin(now/250)*2,0,7);c.strokeStyle='#f3d98f';c.lineWidth=3;c.stroke()}
  if(tgts.includes(ct.id)){c.beginPath();c.arc(ct.x,ct.y,r+8,0,7);c.setLineDash([5,4]);c.strokeStyle='#ff6a4d';c.lineWidth=2.5;c.stroke();c.setLineDash([])}
  if(isolated(ct)||ct.rebel>0){c.beginPath();c.arc(ct.x,ct.y,r+5+((now/120)%10),0,7);c.strokeStyle=`rgba(255,80,60,${.8-((now/120)%10)/12})`;c.lineWidth=2;c.stroke()}
  // fortress
  c.fillStyle='rgba(0,0,0,.25)';c.beginPath();c.ellipse(ct.x+2,ct.y+r*.7,r*1.15,r*.45,0,0,7);c.fill();
  c.fillStyle='#6d6250';c.fillRect(ct.x-r,ct.y-r*.55,r*2,r*1.2);c.fillStyle='#8f8268';c.fillRect(ct.x-r,ct.y-r*.55,r*2,r*.35);
  for(let i=0;i<4;i++){c.fillStyle='#8f8268';c.fillRect(ct.x-r+i*(r*2/3.5),ct.y-r*.8,r*.35,r*.28)}
  c.fillStyle=col;c.beginPath();c.moveTo(ct.x-r*.75,ct.y-r*.55);c.lineTo(ct.x,ct.y-r*1.25);c.lineTo(ct.x+r*.75,ct.y-r*.55);c.closePath();c.fill();
  c.strokeStyle='#2a1f10';c.lineWidth=1.2;c.strokeRect(ct.x-r,ct.y-r*.55,r*2,r*1.2);
  // flag
  c.strokeStyle='#2a1f10';c.beginPath();c.moveTo(ct.x+r*.9,ct.y-r*.5);c.lineTo(ct.x+r*.9,ct.y-r*2.1);c.stroke();
  const wv=Math.sin(now/300+ct.id)*2;c.fillStyle=col;c.beginPath();c.moveTo(ct.x+r*.9,ct.y-r*2.1);c.lineTo(ct.x+r*.9+16,ct.y-r*2.1+wv);c.lineTo(ct.x+r*.9+16,ct.y-r*2.1+10+wv);c.lineTo(ct.x+r*.9,ct.y-r*2.1+10);c.fill();
  if(ct.id===W.capital&&ct.owner===0){c.fillStyle='#f3d98f';c.font='900 9px "Noto Serif KR",serif';c.fillText('도',ct.x+r*.9+8,ct.y-r*2.1+8+wv)}
  // label
  c.font='700 13px "Noto Serif KR",serif';c.lineWidth=3.5;c.strokeStyle='rgba(30,24,12,.9)';c.strokeText(ct.name,ct.x,ct.y+r+14);c.fillStyle='#fff6df';c.fillText(ct.name,ct.x,ct.y+r+14);
  const known=ct.owner===0||ct.scout>=W.t||ADJ[ct.id].some(n=>W.cities[n].owner===0);
  c.font='500 10.5px "Noto Sans KR",sans-serif';const tl=known?fmt(ct.troops):'?';c.strokeText(tl,ct.x,ct.y+r+27);c.fillStyle=ct.owner===0?'#bff5d6':'#f1e6c8';c.fillText(tl,ct.x,ct.y+r+27);
  if(isolated(ct)){c.font='700 10px "Noto Sans KR"';c.strokeText('고립',ct.x-r-12,ct.y-r);c.fillStyle='#ff7a5c';c.fillText('고립',ct.x-r-12,ct.y-r)}
 }
 // boss
 if(W.boss){const b=W.cities[W.boss.city];const p=Math.sin(now/200)*3;c.beginPath();c.arc(b.x,b.y,30+p,0,7);c.strokeStyle='rgba(226,179,38,.8)';c.lineWidth=3;c.stroke();
  c.font='900 14px "Noto Serif KR"';c.lineWidth=4;c.strokeStyle='#000';c.strokeText('황건 장각',b.x,b.y-42);c.fillStyle='#ffd34d';c.fillText('황건 장각',b.x,b.y-42)}
 // raids
 for(const r of W.raids){const T=W.cities[r.target];const north=r.name==='오환';const sx=T.x+(north?-30:40),sy=T.y+(north?-80:80);
  c.strokeStyle='#e0583f';c.lineWidth=4;c.setLineDash([8,6]);c.beginPath();c.moveTo(sx,sy);c.lineTo(T.x,T.y+(north?-24:24));c.stroke();c.setLineDash([]);
  c.font='900 12px "Noto Serif KR"';c.lineWidth=3.5;c.strokeStyle='#000';const lb=`${r.name} ${r.eta-W.t}시간`;c.strokeText(lb,sx,sy-6);c.fillStyle='#ff8a6e';c.fillText(lb,sx,sy-6)}
 // wanderer
 if(W.wander){const T=W.cities[W.wander.at];const x=T.x-26,y=T.y+30;c.fillStyle='#3aa877';c.beginPath();c.moveTo(x,y);c.lineTo(x,y-26);c.lineTo(x+16,y-20);c.lineTo(x,y-14);c.fill();c.strokeStyle='#111';c.lineWidth=1.5;c.beginPath();c.moveTo(x,y);c.lineTo(x,y-26);c.stroke();
  c.font='700 11px "Noto Sans KR"';c.lineWidth=3;c.strokeStyle='#000';c.strokeText('유랑군',x,y+12);c.fillStyle='#bff5d6';c.fillText('유랑군',x,y+12)}
 if(dim){c.setTransform(DPR,0,0,DPR,0,0);c.fillStyle='rgba(0,0,0,.4)';c.fillRect(0,0,VW,VH)}
}
function focusCity(c){
 if(portrait()){
  const top=$('#top').getBoundingClientRect().bottom,bottom=$('#side').hidden?VH:$('#side').getBoundingClientRect().top;
  camW.x=c.x;camW.y=c.y+(VH-top-bottom)/(2*camW.z);
 }else{
  camW.x=c.x+(VW>760?110/camW.z:0);camW.y=c.y+(VW>760?0:120/camW.z);
 }
 clampCam();
}
function worldTap(sx,sy){
 if(busy||W.over)return;const [x,y]=toWorld(sx,sy);let best=-1,bd=34/Math.min(1,camW.z);
 W.cities.forEach(c=>{const d=Math.hypot(c.x-x,c.y-y);if(d<bd){bd=d;best=c.id}});
 if(best<0){closeSide();return}sel=best;renderSide();if(portrait())focusCity(W.cities[sel]);
}
function attackTargets(id){const c=W.cities[id];if(W.wander){return W.wander.at===id||ADJ[W.wander.at].includes(id)?[]:[]}
 if(c.owner!==0)return[];return ADJ[id].filter(n=>{const t=W.cities[n];return t.owner!==0&&!allied(t.owner)})}
function originsFor(tid){if(W.wander)return[];return ADJ[tid].map(i=>W.cities[i]).filter(c=>c.owner===0&&!c.fresh)}
function closeSide(){sel=-1;$('#side').hidden=true}

