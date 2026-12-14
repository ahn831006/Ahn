// 지도 그림과 거리별 상세도. 판정 좌표·도로 연결은 원본 데이터를 유지한다.
const fortsArt=new Image();
fortsArt.src='asset:citadels.webp';
const atlasPalette=['#53e9b6','#76baff','#ff735e','#d399ff'];
function paintRealm(c,z,now){
 const small=z<.8,tiny=z<.55,scale=clamp(z,.4,1.6);
 const select=sel>=0&&!W.cities[sel]?.fresh?attackTargets(sel):[];
 c.lineCap='round';c.lineJoin='round';
 for(const [a,b] of ROADS){
  const A=W.cities[a],D=W.cities[b],same=A.owner===D.owner&&A.owner>=0&&A.owner<4;
  const active=select.includes(a)&&b===sel||select.includes(b)&&a===sel;
  const t=((a*3+b)%7-3)*.026,x=(A.x+D.x)*.5+t*(A.y-D.y),y=(A.y+D.y)*.5-t*(A.x-D.x);
  c.beginPath();c.moveTo(A.x,A.y);c.quadraticCurveTo(x,y,D.x,D.y);
  c.strokeStyle='#2c180fa6';c.lineWidth=4.5/Math.sqrt(scale);c.stroke();
  c.lineWidth=(same||active?2.9:1.8)/Math.sqrt(scale);
  c.strokeStyle=same?atlasPalette[A.owner]:active?'#ffbf60':'#ffedb8c2';c.stroke();
  if(active||same&&A.owner===0){
   c.setLineDash([3/z,12/z]);c.lineDashOffset=(a===sel?-1:1)*now/80/z;c.strokeStyle='#fff6d3';c.lineWidth=2/z;c.stroke();c.setLineDash([]);c.lineDashOffset=0;
  }
 }
 // 流雲 · 옅은 구름은 지형 위에만 두고 이름표와 성은 마지막에 그린다.
 for(let i=0;i<8;i++){
  const x=(i*269+now*.004)%1360-160,y=[125,550,370,720,130,622,442,254][i];
  c.save();c.translate(x,y);c.scale(1,.21);
  const fog=c.createRadialGradient(0,0,0,0,0,137);fog.addColorStop(0,'#fff9dc33');fog.addColorStop(1,'#fff9dc00');
  c.fillStyle=fog;c.fillRect(-138,-138,276,276);c.restore();
 }
 const caps=W.cities.filter(t=>t.id!==sel);
 if(W.cities[sel])caps.push(W.cities[sel]);
 for(const ct of caps){
  const x=(ct.x-camW.x)*z+VW/2,y=(ct.y-camW.y)*z+VH/2;
  if(x< -100||y< -100||x>VW+100||y>VH+100)continue;
  c.save();c.translate(ct.x,ct.y);c.scale(1/z,1/z);
  const own=ct.owner===0,capital=own&&ct.id===W.capital,picked=ct.id===sel,reach=select.includes(ct.id);
  const color=atlasPalette[ct.owner]||((ct.owner===NEU)?'#dfce9f':oColor(ct.owner));
  const i=['s','m','l','c'].indexOf(ct.size);
  const w=(tiny?21:small?34:56+i*4)*scale**.53+(capital?7:0)+(picked?6:0);
  const h=w*.76;
  if(picked||own||reach){
   c.beginPath();c.ellipse(0,h*.14,w*.61+(picked?3:0),h*.52,0,0,Math.PI*2);
   c.fillStyle=picked?'#ffe48e4d':own?'#3ec69744':'#ad28032b';c.fill();
   c.strokeStyle=picked?'#fff2ad':own?'#7ffff0':'#ff9f7e';c.lineWidth=picked?2:1.6;
   if(reach&&!picked)c.setLineDash([4,4]);c.stroke();c.setLineDash([]);
   if(picked){c.beginPath();c.ellipse(0,h*.14,w*.65+4,h*.58+1,0,0,Math.PI*2);c.strokeStyle='#fff8bf99';c.lineWidth=1;c.stroke()}
  }
  c.fillStyle='#29180880';c.beginPath();c.ellipse(0,h*.22,w*.44,h*.26,0,0,7);c.fill();
  if(fortsArt.complete&&fortsArt.naturalWidth){
   const u=fortsArt.naturalWidth/2,v=fortsArt.naturalHeight/2;
   c.drawImage(fortsArt,i%2*u,Math.floor(i/2)*v,u,v,-w*.53,-h*.65,w*1.06,h*1.13);
  }else{c.fillStyle=color;c.fillRect(-w/3,-h/3,w*.67,h*.67)}
  if(!tiny&&(ct.owner!==NEU||picked)){
   const pole=w*.25,high=-h*.70,flutter=Math.sin(now/510+ct.id)*1.4;
   c.strokeStyle='#3d2110';c.lineWidth=2;c.beginPath();c.moveTo(pole,-h*.17);c.lineTo(pole,high-2);c.stroke();
   c.fillStyle=own?'#0e6951':oColor(ct.owner);c.strokeStyle=capital?'#ffe290':color;c.lineWidth=1;
   c.beginPath();c.moveTo(pole,high);c.lineTo(pole+18,high+flutter);c.lineTo(pole+16,high+6);c.lineTo(pole+18,high+14+flutter);c.lineTo(pole,high+13);c.closePath();c.fill();c.stroke();
   c.font='bold 10px sans-serif';c.fillStyle='#fff1c7';c.textAlign='center';c.fillText(capital?'都':oName(ct.owner)[0],pole+8,high+10);
  }
  const known=own||ct.scout>=W.t||ADJ[ct.id].some(n=>W.cities[n].owner===0);
  const count=!small&&realmOpts.numbers?(known?fmt(ct.troops):'?'):'';
  const label=ct.name,yy=Math.round(h*.29),sz=tiny?11:small?12:13;
  c.font='bold '+sz+'px "Noto Serif CJK KR",serif';
  const lw=Math.ceil(c.measureText(label).width),nWidth=count?Math.ceil(count.length*6.6+6):0;
  const bw=lw+nWidth+(tiny?6:14),bh=tiny?14:small?17:21;
  c.translate(0,yy);c.beginPath();c.roundRect(-bw/2,0,bw,bh,3);
  c.fillStyle=own?'#092f29f5':small&&atlasPalette[ct.owner]?['','#153659','#671f1a','#3a2452'][ct.owner]:'#171b19ef';c.fill();c.lineWidth=picked?1.6:.9;c.strokeStyle=picked?'#ffe097':reach?'#ff9874':color;c.stroke();
  c.fillStyle=picked?'#ffedb1':'#fff3d9';c.textAlign='center';c.fillText(label,-nWidth/2,(bh+sz)/2-1);
  if(count){c.font='bold 11px sans-serif';c.fillStyle=color;c.fillText(count,lw/2+3,14.5)}
  if(!tiny){
   const warning=ct.rebel?'반란':isolated(ct)?'고립':allied(ct.owner)?'동맹':'';
   if(warning){c.fillStyle=warning==='동맹'?'#1b4570':'#892513';c.fillRect(-17,bh,34,15);c.fillStyle='#fff';c.font='bold 10px sans-serif';c.fillText(warning,0,bh+11)}
  }
  c.restore();
 }
 c.textAlign='center';
}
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
  // 가장자리 밖은 수묵색 안개로 이어지도록 지도 경계의 풍경을 반사한다.
  for(let j=-1;j<=1;j++)for(let i=-1;i<=1;i++){
   const x=-50+1150*i,y=-35+810*j;
   if(Math.abs(x+575-camW.x)>575+VW/2/z||Math.abs(y+405-camW.y)>405+VH/2/z)continue;
   c.save();c.translate(x+(i?1150:0),y+(j?810:0));c.scale(i?-1:1,j?-1:1);
   c.drawImage(landscape,0,0,1150,810);c.restore();
  }
  c.fillStyle='#0c262f40';c.fillRect(camW.x-VW/2/z,camW.y-VH/2/z,VW/z,VH/z);
  for(const [x,y,dx,dy] of [[10,0,-260,0],[1020,0,250,0],[0,30,0,-240],[0,695,0,250]]){
   const fade=c.createLinearGradient(x,y,x+dx,y+dy);
   fade.addColorStop(0,'#13232900');fade.addColorStop(.6,'#193038a9');fade.addColorStop(1,'#10242cfa');
   c.fillStyle=fade;c.fillRect(camW.x-VW/2/z,camW.y-VH/2/z,VW/z,VH/z);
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
 const now=calmMap()?0:performance.now();
 paintRealm(c,z,now);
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
function focusCity(c,animate=false){
 const top=$('#top').getBoundingClientRect().bottom,side=$('#side'),small=portrait()||VW<680;
 const bottom=!side.hidden&&small?side.getBoundingClientRect().top:$('#rank').getBoundingClientRect().top;
 const right=!side.hidden&&!small?side.getBoundingClientRect().left:VW;
 const z=Math.max(camW.z,Math.min(1.26,VW/305));
 realmFly(c.x+(VW-right)/(2*z),c.y+(VH-top-bottom)/(2*z),z,animate);
}
function worldTap(sx,sy){
 if(busy||W.over)return;const [x,y]=toWorld(sx,sy);let best=-1,bd=34/Math.min(1,camW.z);
 W.cities.forEach(c=>{const d=Math.hypot(c.x-x,c.y-y);if(d<bd){bd=d;best=c.id}});
 if(best<0){closeSide();return}realmPick(best);
}
function attackTargets(id){const c=W.cities[id];if(W.wander){return W.wander.at===id||ADJ[W.wander.at].includes(id)?[]:[]}
 if(c.owner!==0)return[];return ADJ[id].filter(n=>{const t=W.cities[n];return t.owner!==0&&!allied(t.owner)})}
function originsFor(tid){if(W.wander)return[];return ADJ[tid].map(i=>W.cities[i]).filter(c=>c.owner===0&&!c.fresh)}
function closeSide(){sel=-1;const s=$('#side');s.hidden=true;delete s.dataset.city;s.classList.remove('expanded')}

