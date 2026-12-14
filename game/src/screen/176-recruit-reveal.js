// 저장된 모집 결과를 한 명씩 공개한다. 난수, 저장, 차감은 이 파일에서 다루지 않는다.
const RV_INK={
 B:'#aac3d6',A:'#69ebcf',S:'#ffca58',SS:'#ff9047',SSS:'#ff5854',SSSS:'#c197ff'
};
const rvStar=`<svg aria-hidden="true" viewBox="0 0 64 64" fill="none" stroke="currentColor">
 <path d="M32 1 63 32 32 63 1 32Z M32 6 58 32 32 58 6 32Z M14 14H50V50H14Z" opacity=".65"/>
 <circle cx="32" cy="32" r="15"/><circle cx="32" cy="32" r="12" opacity=".6"/>
 <path d="M32 10 36 28 54 32 36 36 32 54 28 36 10 32 28 28Z" fill="currentColor"/>
 <path d="M32 25 38 32 32 39 26 32Z" fill="#151c21"/></svg>`;

function playRecruitReveal(root,batch,finish){
 const group=batch.n===10,reduce=matchMedia('(prefers-reduced-motion: reduce)');
 root.innerHTML=`<section class="rvStage ${group?'':'rvSolo'}" data-bid="${batch.bid}">
  <div class="rvMeter"><span>장수 영입</span><b>${group?'00 / 10':'0 / 1'}</b></div>
  <div class="rvSky"><div class="rvShow"></div><canvas aria-hidden="true"></canvas></div>
  ${group?`<div class="rvGrid">${batch.results.map((_,i)=>`<div class="rvSlot">
   <div class="rvBack">${rvStar}<small>${String(i+1).padStart(2,'0')}</small></div></div>`).join('')}</div>`:''}
  <div class="rvBtns"><button id="rcSkip">연출 건너뛰기</button><button id="rcNext">바로 공개</button></div>
 </section>`;
 const stage=root.firstElementChild,sky=stage.querySelector('.rvSky'),show=stage.querySelector('.rvShow');
 const meter=stage.querySelector('.rvMeter b'),next=stage.querySelector('#rcNext');
 const slots=stage.querySelectorAll('.rvSlot'),canvas=stage.querySelector('canvas'),ctx=canvas.getContext('2d');
 const shine=x=>x.rare?'#cca2ff':RV_INK[x.grade];
 let i=0,charge=true,start=0,delay=0,frame=0,closed=false,level=0;
 function cancel(){closed=true;cancelAnimationFrame(frame)}
 function end(){if(!closed){cancel();finish()}}
 function prepare(now){
  const x=batch.results[i];
  level=x.rare?4:(x.grade.startsWith('S')?x.grade.length:0);
  charge=true;start=now;
  delay=(i===0?460:185)+(level?320+level*95:0);
  grCue(i===0||level?'wind':'beat');
  stage.dataset.phase='charge';
  stage.style.setProperty('--ray',level?shine(x):'#c5b382');
  show.innerHTML=`<div class="rvSeal">${rvStar}</div>`;
  slots[i]?.classList.add('rvWait');
  next.textContent='바로 공개';
 }
 function hit(now){
  const x=batch.results[i],ink=shine(x);
  charge=false;start=now;
  delay=(group?515:1100)+(level?495+level*135:0)+(group&&i===batch.n-1?480:0);
  grCue(level>=2?'max':level?'up':i%3);
  stage.dataset.phase='hit';stage.style.setProperty('--ray',ink);
  meter.textContent=group?String(i+1).padStart(2,'0')+' / 10':'1 / 1';
  const art=SKILL_ART[x.art],stamp=level?'rvRare':'';
  show.innerHTML=`<div class="rvArrival ${stamp} ${art?'rvPainting':'rvAvatar'}" data-rank="${x.grade}">
    ${art?hallArt(x):`<div class="rvRound">${medal(x.key)}</div>`}
    <div class="rvWho" aria-live="polite"><span>${x.rare?'희귀 변종':x.dup?'중복':'첫 영입'} · ${CLS[x.cls].n}</span>
     <strong>${x.name}</strong></div><b class="rvRank">${x.grade}</b>
   </div>`;
  if(group){
   const slot=slots[i];
   slot.style.setProperty('--card',ink);
   slot.innerHTML=`<div class="rvFront">${x.rare&&art?`<img src="${art}" alt="">`:medal(x.key)}
    <span>${x.name}</span><b>${x.grade}</b></div>`;
   slot.classList.remove('rvWait');slot.classList.add('rvOpen');
   if(level)slot.classList.add('rvGold');
  }
  next.textContent=i===batch.n-1?'결과 보기':'다음 장';
 }
 function step(now){
  if(closed)return;
  if(charge)hit(now);
  else if(++i===batch.n)end();
  else prepare(now);
 }
 function tick(now){
  if(closed||!stage.isConnected||$('#modal').hidden){cancel();return}
  if(reduce.matches){end();return}
  if(now-start>=delay)step(now);
  if(closed||!ctx)return;
  const w=sky.clientWidth,h=sky.clientHeight,d=Math.min(devicePixelRatio||1,2);
  if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){
   canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);
  }
  ctx.setTransform(d,0,0,d,0,0);
  const elapsed=Math.max(0,now-start);
  drawRecruitLight(ctx,w,h,charge,elapsed,delay,level,charge&&!level?'#c5b382':shine(batch.results[i]));
  frame=requestAnimationFrame(tick);
 }
 stage.querySelector('#rcSkip').onclick=end;
 next.onclick=()=>step(performance.now());
 prepare(performance.now());
 if(ctx)frame=requestAnimationFrame(tick);
 else queueMicrotask(end);
 return cancel;
}

// 8각 인장과 빛줄기. 모든 궤도는 시간과 입자 번호로 계산해 게임 난수와 분리한다.
function drawRecruitLight(c,w,h,charge,ms,duration,level,color){
 const radius=Math.min(w,h)*.32,t=Math.min(1,ms/duration),tau=Math.PI*2;
 c.clearRect(0,0,w,h);
 c.save();c.translate(w/2,h*.46);c.globalCompositeOperation='lighter';
 function glow(size,alpha){
  const g=c.createRadialGradient(0,0,0,0,0,size);
  g.addColorStop(0,'#fffce5');g.addColorStop(.2,color);g.addColorStop(1,color+'00');
  c.globalAlpha=alpha;c.fillStyle=g;c.fillRect(-size,-size,size*2,size*2);
 }
 function ring(r,alpha,spin){
  c.save();c.rotate(spin);c.strokeStyle=color;c.globalAlpha=alpha;c.lineWidth=1;
  c.beginPath();c.arc(0,0,r,0,tau);c.stroke();
  c.beginPath();
  for(let j=0;j<64;j++){
   const a=tau*j/64,u=Math.cos(a),v=Math.sin(a),l=j%8===0?1.13:j%2?1.025:1.07;
   c.moveTo(r*u,r*v);c.lineTo(r*l*u,r*l*v);
  }
  for(let j=0;j<8;j++){
   c.moveTo(r*Math.cos(j*tau/8),r*Math.sin(j*tau/8));
   c.lineTo(r*Math.cos((j+2)*tau/8),r*Math.sin((j+2)*tau/8));
  }
  c.stroke();c.restore();
 }
 if(charge){
  ring(radius*(1.32-t*.45),.35+t*.48,t*1.1);
  ring(radius*(.55+.13*t),.5,-t*1.8);
  glow(radius*(.55+.6*t),.2+.65*t*t);
  if(level)glow(radius*2.2,.22*t);
 }else if(level){
  const p=Math.min(1,ms/620),wave=1-(1-p)**3;
  glow(w*.74,(1-p)**5*.94);
  if(p<1){
   ring(radius*(.3+wave*1.62),.9*(1-p),.27*wave);
   if(level>=2)ring(radius*(.5+wave),.64*(1-p),-wave*.48);
   c.fillStyle=color;c.globalAlpha=.64*(1-p)**3;
   for(let j=0;j<24;j++){
    c.rotate(tau/24);c.beginPath();c.moveTo(0,0);c.lineTo(w,-3-j%5*4);c.lineTo(w,2+j%4*5);c.fill();
   }
   const line=c.createLinearGradient(-w/2,0,w/2,0);
   line.addColorStop(0,color+'00');line.addColorStop(.5,'#fffbdc');line.addColorStop(1,color+'00');
   c.fillStyle=line;c.globalAlpha=(1-p)**2;c.fillRect(-w/2,-2,w,4);
   if(level>=3){
    c.strokeStyle='#ffefd9';c.lineWidth=1.6;c.globalAlpha=.85*(1-p);
    for(let s=0;s<level;s++){
     c.beginPath();c.moveTo(0,0);
     for(let k=1;k<=12;k++){
      const a=tau*s/level+.25+.095*Math.sin(k*11+s*7+wave*5);
      c.lineTo(Math.cos(a)*k*w/17,Math.sin(a)*k*w/17);
     }
     c.stroke();
    }
   }
  }
 }
 const count=level?60+level*16:24;
 for(let j=0;j<count;j++){
  const a=j*2.39996+(charge?t*.4:0),v=(j*37%53)/53;
  const life=charge?(t+v)%1:Math.min(1,ms/(490+v*710));
  if(life===1)continue;
  const dist=charge?radius*(1.85-1.72*life):radius*(.36+(1-(1-life)**3)*(1+v*1.75));
  const x=Math.cos(a),y=Math.sin(a),fall=charge?0:life*life*44;
  const tail=charge?6:level?22*(1-life)**3+2:3;
  c.globalAlpha=charge?life*.95:(1-life)*.9;
  if(!charge&&level&&j%4===0){
   c.fillStyle=j%3?color:'#fffde4';
   const px=x*dist,py=y*dist+fall,r=1.1+v*2;
   c.fillRect(px-r*.45,py-r*2,r*.9,r*4);
   c.fillRect(px-r*2,py-r*.45,r*4,r*.9);
  }
  c.strokeStyle=j%3?color:'#fffada';c.lineWidth=j%5===0?2:1;
  c.beginPath();c.moveTo(x*dist,y*dist+fall);c.lineTo(x*(dist-tail),y*(dist-tail)+fall);c.stroke();
 }
 c.restore();
}
