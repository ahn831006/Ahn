// Isolated practice mode. Never spend campaign items or consume the world RNG.
// rev3 (Claude · 2026-12-14): 본편 전투의 일기토 화면(stageBattle). 판정은 rules/215-duel-battle.js 가 하고 여기서는 보여 주기만 한다. 연습 모드는 그대로다.
// rev2 (Claude · 2026-12-14): 세로 화면 확대, 타격 멈춤, 판정·승수·결과 연출, 장수별 필살기 효과, 전투와 같은 소리 설정. 판정 규칙은 그대로다.
{
 const root=$('#duel'),panel=$('#dActions'),clock=$('#dClock i');
 const labels=['공격','방어','집중','필살기'];
 const counters=[2,0,1];
 let hand,enemy,round,scores,charged,logbook,timeout,animation,aiMove,phase;
 const random=n=>Math.floor(Math.random()*n);
 const board=$('#duelBoard'), pen=board.getContext('2d');
 const foe=[2,1],startCell=[5,4],hero=startCell.slice();
 let paths,step,walk,token=0,contactMode='offer',focus=0,origin,zoom;
 const land=(x,y)=>{
  if(x+y===10)return x===5?'bridge':'water';
  if(x+y===7||y===4&&x<5)return 'road';
  if(x<0||y<0||x>7||y>7){
   const v=Math.abs(Math.sin(x*101+y*73));
   return v<.42?'plain':v<.82?'forest':'hill';
  }
  if((x<2&&y<3)||(x>6&&y>5))return 'hill';
  if(['2,2','4,0','6,3','2,6','1,7','7,1','5,7'].includes(x+','+y))return 'forest';
  return 'plain';
 };
 function routes(){
  const result=new Map([[hero.join(),[]]]), queue=[hero.slice()];
  for(const [x,y] of queue){
   const path=result.get([x,y].join());
   if(path.length===5)continue;
   for(const [dx,dy] of DIRS){
    const a=x+dx,b=y+dy,k=[a,b].join();
    if(result.has(k)||a<0||b<0||a>7||b>7||man(a,b,...foe)===0||['forest','hill','water'].includes(land(a,b)))continue;
    const dest=[a,b];result.set(k,path.concat([dest]));queue.push(dest);
   }
  }
  result.delete(hero.join());return result;
 }
 function setup(mode='offer'){
  watch=false;exchange=null;token++;resetDuel();contactMode=mode;step=1;hero.splice(0,2,...startCell);
  walk=null;focus=0;movePrompt();
 }
 function movePrompt(){
  phase='map';paths=routes();
  const near=[...paths.values()].find(a=>man(...a.at(-1),...foe)===1);
  screen('',near?'금빛 칸으로 이동해 여포와 맞붙으세요':'푸른 칸을 눌러 여포에게 다가가세요',
   '관우 차례 · 한 번에 최대 5칸 이동','푸른색은 이동 범위, 금빛은 일기토가 시작되는 칸입니다.');
  $('#dRound').textContent=step+'턴';
  button(near?'여포에게 접근':'자동 이동',()=>{
   const best=near||[...paths.values()].sort((a,b)=>man(...a.at(-1),...foe)-man(...b.at(-1),...foe))[0];
   if(best)advance(best);
  },true);
  button('자동 대결',()=>{watch=true;panel.firstElementChild.click()});
  button('처음 위치로',()=>setup(contactMode));
 }
 function advance(path){
  if(phase!=='map'||!path?.length)return;
  phase='walking';const id=token;
  screen('','관우 이동 중','여포에게 접근하고 있습니다.','');
  let index=0;
  function next(){
   if(id!==token)return;
   if(index===path.length){
    walk=null;
    if(man(...hero,...foe)===1){
     focus=1;
     if(watch)accept();else if(contactMode==='encounter')encounter();
     else if(contactMode==='item')accept();
     else offer();
    }else{step++;movePrompt()}
    return;
   }
   const dest=path[index++],from=hero.slice(),start=performance.now();
   function move(t){
    if(id!==token)return;
    const q=reduceMotion.matches?1:Math.min(1,(t-start)/155);
    walk=from.map((v,i)=>v+(dest[i]-v)*q);
    if(q<1)requestAnimationFrame(move);
    else{hero.splice(0,2,...dest);next()}
   }
   requestAnimationFrame(move);
  }
  next();
 }
 board.onclick=e=>{
  if(phase!=='map'||!origin)return;
  const rect=board.getBoundingClientRect();
  const x=(e.clientX-rect.left-origin[0])/zoom/32,y=(e.clientY-rect.top-origin[1])/zoom/16;
  const a=Math.round((y+x)/2),b=Math.round((y-x)/2);
  if(man(a,b,...foe)===0)panel.firstElementChild.click();
  else advance(paths.get([a,b].join()));
 };
 // 일기토 rev2 (Claude · 2026-12-14): 소리는 전투와 같은 설정(gfx/196-battle-sound.js)을 쓴다. 단추는 효과음 전체를 켜고 끈다.
 const soundButton=$('#dSound');
 const syncSound=()=>{soundButton.textContent=SND.on?'소리 켜짐':'소리 꺼짐';soundButton.setAttribute('aria-pressed',String(SND.on))};
 soundButton.onclick=()=>{SND.on=!SND.on;sndSave();if(SND.on)sndCtx();syncSound()};
 function soundAt(t,hits,special,winner){
  if(!exchange)return;
  if(exchange.last<150&&t>=150&&special)sfx('cut',0,0);
  for(const n of [170,252,390,456,592,645,772])if(n>exchange.last&&t>=n&&t-n<=160)sfx('hoof',0,0);
  for(const n of hits)if(n>exchange.last&&t>=n&&t-n<=160){sfx('slash',0,0);sfx('hit',true,0);if(special&&n>930)sfx(winner?'whirl':'dragon',0,0)}
  exchange.last=t;
 }
 let finale=null; // 승패 결과 연출 {txt,col,start}
 // Mounted duel. Coordinates are authored in 362px cells, aligned to hoof contact.
 const [pass,green,red]=['asset:duel-pass.webp','asset:duel-green.webp','asset:duel-red.webp'].map(src=>{
  const img=new Image();img.src=src;return img;
 });
 const feet=[[278,301,295,305,675,670,672,664,1057,1057,1049,1049],
             [313,326,307,318,700,700,699,690,1075,1063,1073,1084]];
 let exchange=null,watch=false;
 // rev3: 장수별 일기토 그림. 정식 그림이 오면 여기에 한 줄을 더한다(img: 12칸 그림, feet: 칸마다 발이 닿는 높이, top9: 물러나는 칸의 윗선). docs/그래픽_요청.md F
 const DUEL_SHEETS={guanyu:{img:green,feet:feet[0],top9:672},lubu:{img:red,feet:feet[1],top9:712}};
 const duelSheet=(key,side)=>DUEL_SHEETS[key]||(side?DUEL_SHEETS.lubu:DUEL_SHEETS.guanyu); // 그림이 없는 장수는 임시로 아군은 녹색, 적은 붉은색 기마 그림을 쓴다
 let names=['관우','여포'],sheets=null,fxMine='dragon',battleMode=null; // 연습은 관우 대 여포 고정. 본편은 stageBattle 이 바꿔 끼운다
 const span=(n,a,b)=>Math.max(0,Math.min(1,(n-a)/(b-a)));
 function smooth(n,a,b){const x=span(n,a,b);return x*x*(3-2*x)}
 function mounted(c,w,h,d,now){
  let t=exchange?now-exchange.start:-1;
  const {moves=[-1,-1],winner=-1,block=false,focusWin=false,special=false}=exchange||{};
  const impact=block?1460:special?1380:930;
  const raw=t,freeze=reduceMotion.matches?0:special?130:95;
  if(t>impact)t=Math.max(impact,t-freeze); // rev2: 맞는 순간 잠깐 멈춘다(타격 멈춤)
  const quiet=winner<0&&moves[0]>0&&moves[0]!==3;
  const hits=quiet||!exchange?[]:block||special?[930,impact]:[impact];
  soundAt(t,hits,special,winner);
  const age=t-(hits.filter(n=>n<=t).pop()??-1000);
  const shock=Math.max(0,1-age/220);
  const tall=h>w; // rev2: 세로 화면에서는 장수와 말을 더 크게, 맞붙을 때 더 당긴다
  const scale=tall?Math.min(w/680,h/449):Math.min(w/798,h/449);
  const zoomIn=smooth(t,150,900)-smooth(t,impact+240,impact+910);
  const size=scale*(1+(tall?.15:.085)*zoomIn);
  const floor=h*(tall?.8:.84);
  c.setTransform(d,0,0,d,0,0);
  c.save();
  c.translate(w/2+shock*size*7*Math.sin(age*.12),floor+shock*size*5*Math.cos(age*.13));
  const bg=Math.max(w/pass.width,h/pass.height)*(1.04+.055*zoomIn);
  c.drawImage(pass,-pass.width*bg*.5,-pass.height*bg*.814,pass.width*bg,pass.height*bg);
  const shade=c.createLinearGradient(0,-floor,0,h-floor);
  shade.addColorStop(0,'#140a0866');shade.addColorStop(.44,'#eac79b05');shade.addColorStop(1,'#28130970');
  c.fillStyle=shade;c.fillRect(-w,-h,2*w,2*h);
  c.scale(size,size);
  const rest=Math.max(tall?170:0,Math.min(w/size*.5-186,430));
  const approach=smooth(t,160,885)-smooth(t,impact+440,impact+960);
  const distance=rest-(rest-144)*approach;
  const riposte=block&&t>1090;
  function glow(x,y,r,color){
   const g=c.createRadialGradient(x,y,0,x,y,r);
   g.addColorStop(0,color);g.addColorStop(1,'#ffbd3600');
   c.fillStyle=g;c.fillRect(x-r,y-r,r*2,r*2);
  }
  for(const i of [0,1]){
   const win=winner===i,loss=winner>=0&&!win,m=moves[i];
   const swing=block?(riposte?win:loss):win||winner<0;
   const beat=(riposte||special&&t>1090)?impact:930;
   const dt=t-beat;
   const recoil=loss?(smooth(t,impact,impact+285)-smooth(t,impact+305,impact+960)):0;
   const lunge=swing?(smooth(dt,-200,10)-smooth(dt,100,370)):0;
   const x=-distance+44*lunge-68*recoil;
   let pose=4;
   if(t>=0){
    if(t<180)pose=5;
    else if(t<725)pose=Math.floor((t-180)/69)%4;
    else if(t<impact+305){
     if(loss&&t>=impact)pose=t<impact+170?10:9;
     else if(quiet)pose=m===1?8:5;
     else if(focusWin&&win)pose=11;
     else if(swing)pose=dt< -90?5:dt<55?6:7;
     else pose=m===2?5:8;
    }else if(t<impact+480)pose=9;else if(t<impact+900)pose=3-Math.floor((t-impact-480)/105);
   }
   c.save();c.scale(i?-1:1,1);c.translate(x,i?-5:0);
   c.fillStyle='#341a10aa';c.beginPath();c.ellipse(0,-2,137,14,0,0,7);c.fill();
   if(m===2||m===3)glow(0,-155,192,i?'#ff4e19c9':'#38ffddce');
   const sh=(sheets||[DUEL_SHEETS.guanyu,DUEL_SHEETS.lubu])[i],atlas=sh.img,ratio=atlas.width/1448;
   const top=pose===9?sh.top9:362*Math.floor(pose/4);
   const height=sh.feet[pose]-top+4;
   const bob=reduceMotion.matches?0:pose===4?Math.sin(now*.004+i*3)*2:pose<4?-Math.abs(Math.sin(t*.023))*10:0;
   c.drawImage(atlas,((pose%4)*362+2)*ratio,top*ratio,358*ratio,height*ratio,-179,4-height+bob,358,height-bob*(pose===4?1:0));
   if(approach>0){
    for(let k=0;k<16;k++){
     const p=(t*.002+k*.618)%1;
     c.globalAlpha=approach*(1-p)*.42;
     glow(-80-p*165+Math.sin(k*9)*42,-p*(25+k*3),30+p*36,'#ffe6ba');
    }
   }
   c.restore();
  }
  if(!quiet&&exchange){
   for(const at of hits){
    const a=t-at;
    if(a< -155||a>350)continue;
    c.save();
    const deflect=at===930&&block;
    c.scale((winner===1)!==deflect?-1:1,1);
    const q=span(a,-155,100);
    if(a<100&&!focusWin){
     c.globalAlpha=Math.sin(q*Math.PI);
     c.shadowColor=special?'#ff9e22':'#fffddb';c.shadowBlur=18;
     c.fillStyle='#fffac7';c.beginPath();
     c.moveTo(-129,-309);c.quadraticCurveTo(44,-320,42+q*60,-290+q*225);
     c.quadraticCurveTo(2,-301,-129,-309);c.fill();
    }
    if(a>=0){
     const p=a/350;
     c.globalAlpha=1-p;
     c.translate(deflect||winner<0?0:62,-181);
     glow(0,0,(special?165:95)*(1-p),'#fffdeb');
     c.lineWidth=3;
     for(let k=0;k<34;k++){
      const r=p*(60+k%7*26),x=Math.cos(k*2.4),y=Math.sin(k*2.4);
      c.strokeStyle=k%2?'#ffd142':'white';c.beginPath();
      c.moveTo(x*r,y*r+p*p*42);c.lineTo(x*(r+22),y*(r+22)+p*p*42);c.stroke();
     }
    }
    c.restore();
   }
  }
  c.restore();
  // ---- rev2: 화면 위에 겹쳐 그리는 연출 (규칙과 무관) ----
  const F=(px,wt='900',serif=true)=>`${wt} ${Math.round(px)}px ${serif?'"Noto Serif KR",serif':'"Noto Sans KR",sans-serif'}`,cx=w/2,gy=floor;
  const word=(txt,x,y,px,col,a=1,sc=1)=>{c.save();c.translate(x,y);c.scale(sc,sc);c.globalAlpha=a;c.font=F(px);c.textAlign='center';c.textBaseline='middle';c.lineJoin='round';c.lineWidth=px*.16;c.strokeStyle='rgba(20,8,0,.9)';c.strokeText(txt,0,0);c.fillStyle=col;c.fillText(txt,0,0);c.restore()};
  // 승수: 세 합 가운데 누가 몇 번 이겼는지 큰 점으로 보여 준다
  for(const i of [0,1])for(let k=0;k<3;k++){const x=cx+(i?1:-1)*(26+k*19),y=h*.115;c.beginPath();c.arc(x,y,6.5,0,7);c.fillStyle=k<scores[i]?(i?'#ff6a4d':'#4fe3a8'):'rgba(10,8,6,.55)';c.fill();c.lineWidth=1.5;c.strokeStyle=i?'#ffb39f':'#b9ffe2';c.stroke()}
  word(round===4?'연장':round?round+'합':'', cx, h*.115, 13, '#ffe9b0');
  if(exchange&&t>=0){
   // 두 장수가 고른 수를 머리 위에 띄운다
   const chip=smooth(t,40,220)-smooth(t,700,880);
   if(chip>0)for(const i of [0,1])if(moves[i]>=0)word(labels[moves[i]],cx+(i?1:-1)*w*.27,gy-size*330,tall?19:16,moves[i]===3?'#ffd76a':i?'#ffc2b3':'#c9ffe9',chip,.8+.2*chip);
   // 필살기: 청룡(관우)은 푸른 용의 띠가 가로지르고, 무쌍(여포)은 붉은 칼날이 세 번 지나간다
   if(special&&!reduceMotion.matches){const q=span(raw,930,impact+freeze+120),dir=winner?-1:1,x0=cx-dir*w*.42,x1=cx+dir*w*.46,y0=gy-size*190;
    if(q>0&&q<1){c.save();c.globalCompositeOperation='lighter';c.lineCap='round';
     if(winner===0&&fxMine==='dragon'){for(const [lw,col] of [[26,'rgba(40,200,130,.35)'],[11,'rgba(170,255,215,.75)'],[3.5,'rgba(255,255,255,.95)']]){c.beginPath();for(let k=0;k<=24;k++){const u=k/24*q,x=x0+(x1-x0)*u,y=y0+Math.sin(u*9-raw*.012)*size*46*(1-u*.5);k?c.lineTo(x,y):c.moveTo(x,y)}c.strokeStyle=col;c.lineWidth=lw*size*1.6;c.stroke()}
      const hx=x0+(x1-x0)*q,hy=y0+Math.sin(q*9-raw*.012)*size*46*(1-q*.5);glow(hx,hy,size*120,'#c8ffe6');}
     else for(let k=0;k<3;k++){const u=span(q,k*.22,.5+k*.22);if(u<=0||u>=1)continue;c.beginPath();c.strokeStyle=winner?`rgba(255,${120+k*30},70,${Math.sin(u*Math.PI)})`:`rgba(${255-k*40},${225-k*10},${120+k*60},${Math.sin(u*Math.PI)})`;c.lineWidth=size*(14-k*3);c.arc(cx+dir*w*.1,gy-size*170,size*(210+k*26),Math.PI*(dir>0?1.15:-.15)+dir*u*1.5,Math.PI*(dir>0?1.15:-.15)+dir*(u*1.5+.75),dir<0);c.stroke()}
     c.restore()}}
   // 맞는 순간의 번쩍임과 판정
   const a=raw-impact;
   if(a>=0&&a<260&&!quiet){c.fillStyle=special?'#fff1cf':'#ffffff';c.globalAlpha=(1-a/260)*(special?.5:.3);c.fillRect(0,0,w,h);c.globalAlpha=1}
   if(a>=freeze+60){const p=Math.min(1,(a-freeze-60)/160),txt=winner<0?'맞대결':names[winner]+' 한 합 승리',col=winner<0?'#f1e3c2':winner?'#ff8a70':'#7ff0c8';
    word(txt,cx,h*.26,tall?30:26,col,p,2.1-1.1*(1-Math.pow(1-p,3)))}
  }
  // 승패 결과: 빛살과 큰 글자
  if(finale&&!exchange){const p=Math.min(1,(now-finale.start)/420),e=1-Math.pow(1-p,3);
   c.save();c.translate(cx,h*.3);c.globalCompositeOperation='lighter';if(!reduceMotion.matches)for(let k=0;k<14;k++){const an=k/14*6.283+now*.00025;c.fillStyle=finale.ray;c.globalAlpha=.16*e;c.beginPath();c.moveTo(0,0);c.arc(0,0,w*.7,an,an+.13);c.closePath();c.fill()}c.restore();
   c.fillStyle='rgba(8,6,4,.42)';c.globalAlpha=e;c.fillRect(0,h*.3-34,w,68);c.globalAlpha=1;c.fillStyle=finale.col;c.fillRect(0,h*.3-34,w*e,2);c.fillRect(w-w*e,h*.3+32,w*e,2);
   word(finale.txt,cx,h*.3-3,tall?38:32,finale.col,e,1.6-.6*e);word(finale.sub,cx,h*.3+52,13,'#f1e3c2',e)}
 }
 function renderMap(){
  if(root.hidden)return;
  const w=board.clientWidth,h=board.clientHeight,c=pen,d=Math.min(2,devicePixelRatio||1);
  if(board.width!==Math.round(w*d)||board.height!==Math.round(h*d)){
   board.width=Math.round(w*d);board.height=Math.round(h*d);
  }
  const t=performance.now();
  if(focus&&[green,red,pass].every(a=>a.naturalWidth)){
   mounted(c,w,h,d,t);return;
  }
  const from=iso(...hero,0),to=iso(...foe,0);
  const fac=focus?Math.min(3.3,w/175,h/99):Math.min(w/(Math.abs(from[0]-to[0])+220),h/(Math.abs(from[1]-to[1])+126),2.4);
  zoom=fac;
  const center=iso((hero[0]+foe[0])/2,(hero[1]+foe[1])/2,0);
  origin=[w/2-center[0]*fac,h*.57-center[1]*fac];
  c.setTransform(d*fac,0,0,d*fac,d*origin[0],d*origin[1]);
  for(let n=-12;n<29;n++)for(let x=-9;x<=16;x++){
   const y=n-x,[sx,sy]=iso(x,y,0);
   if(Math.abs(sx-center[0])>w/2/fac+36||Math.abs(sy-center[1])>h*.6/fac+58)continue;
   const k=land(x,y),v=Math.abs(x*31+y*17)%6;
   c.drawImage(ground(k,v,0),sx-34,sy-21,68,64);
   if(n===10){
    riverStrip(c,x-1,y+1,2,true);
    if(x===5||x===6)c.drawImage(ground('bridge',1,0),sx-34-(x===6?64:0),sy-21,68,64);
   }
   const valid=x>=0&&y>=0&&x<8&&y<8;
   if(valid){
    const active=phase==='map'&&paths.has(x+','+y),gold=active&&man(x,y,...foe)===1;
    diamond(c,sx,sy);c.lineWidth=gold?1.6:.75;
    if(active){c.fillStyle=gold?'#ffbf32b8':'#1880ac85';c.fill()}
    c.strokeStyle=gold?'#fff4a9':active?'#90faff':'#fff6c456';c.stroke();
    if(gold){c.fillStyle='#fff4ae';c.beginPath();c.arc(sx,sy,3,0,7);c.fill()}
   }
   if(scenery.naturalWidth&&(k==='hill'||k==='forest')){
    const i=k==='hill'?2:v%2,l=scenery.naturalWidth/3;
    c.drawImage(scenery,l*i,0,l,l*.92,sx-24,sy-35,48,43);
   }
  }
  const a=iso(...(walk||hero),0),b=iso(...foe,0);
  for(const [at,id,side] of [[a,0,-1],[b,5,1]]){
   const color=side<0?'#68ffae':'#ff7562';
   const dir=Math.sign(b[0]-a[0])||1;
   c.save();c.translate(...at);
   c.fillStyle='#16150d8a';c.strokeStyle=color;c.lineWidth=1.5;
   c.beginPath();c.ellipse(0,0,20,8,0,0,7);c.fill();c.stroke();
   if(figures.naturalWidth){
    c.translate(0,walk&&side<0?-Math.abs(Math.sin(t/60))*2:0);
    paintFigure(c,id,0,4,42,side*dir<0);
   }
   c.restore();
  }
 }
 drawPractice=renderMap;
 function clearDuel(){
  clearTimeout(timeout);cancelAnimationFrame(animation);

  clock.style.transform='scaleX(1)';
 }
 function button(text,action,primary=false,disabled=false){
  const b=document.createElement('button');
  b.innerHTML=text;b.disabled=disabled;b.onclick=action;
  if(primary)b.className='pri';
  panel.appendChild(b);
 }
 function screen(seal,title,detail,tip){
  clearDuel();

  $('#dRound').textContent=round===0?'일기토':round===4?'연장전':'제 '+round+'합';
  $('#dMe').textContent=battleMode?scores[0]+'승':'기력 '+hand+'　'+scores[0]+'승';
  $('#dFoe').textContent=battleMode?scores[1]+'승':scores[1]+'승　기력 '+enemy;
  $('#dText').innerHTML=title+'<small>'+detail+'</small>';
  $('#dTip').textContent=tip;
  $('#dHistory').innerHTML=logbook.map((s,i)=>'<span>'+(i+1)+'합 '+s+'</span>').join('');
  panel.replaceChildren();
 }
 function resetDuel(){
  hand=enemy=60;round=0;scores=[0,0];charged=[false,false];logbook=[];phase='invite';finale=null;
 }
 function menu(){
  button('다시 도전',()=>setup(),true);
  button('도전장 사용',()=>setup("item"));
  button('인접 연습',()=>setup('encounter'));
 }
 function encounter(){
  resetDuel();
  if(random(100)<15){offer();return}
  screen('우','관우와 여포가 마주쳤다','이번에는 여포가 도전하지 않았다.','인접 연습은 매번 새 상황이야. 도전장을 쓰면 바로 승부를 시작해.');
  button('다시 접근 · 15%',()=>setup('encounter'));
  button('도전장 사용',()=>accept(),true);
 }
 function offer(){
  resetDuel();
  screen('대','“관우, 나와 겨룰 배짱은 있느냐?”','여포가 일기토를 신청했다.','3합 승부 · 동점이면 연장 1합 · 연습 결과는 본편에 저장되지 않아.');
  button('도전 수락',accept,true);
  button('거절 · 기력 −15',()=>{
   hand-=15;
   screen('퇴','승부를 피했다','관우의 기력 60 → 45','거절해도 병력은 줄지 않아. 새 연습에서는 기력이 초기화돼.');
   menu();
  });
 }
 function accept(){round=1;choose()}
 function choose(){
  phase='choose';
  // Commit the opponent's action before enabling input.
  aiMove=charged[1]&&random(3)!==0?3:[0,0,1,2][random(4)];
  if(watch){
   reveal(charged[0]?3:[0,1,2][random(3)]);
   return;
  }
  screen(['','일','이','삼','결'][round],'다음 수를 골라라',
   '관우 '+(charged[0]?'필살기 준비':'대기')+'　·　여포 '+(charged[1]?'필살기 준비':'대기'),
   '5초 뒤 자동 방어 · 필살기는 공격과 집중을 이기지만 방어에 막혀.');
  ['집중 제압','공격 반격','방어 제압','집중 후 사용'].forEach((s,i)=>{
   button(labels[i]+'<small>'+s+'</small>',()=>reveal(i),i===3&&charged[0],i===3&&!charged[0]);
  });
  const start=performance.now();
  function tick(){
   const left=Math.max(0,5000-(performance.now()-start));
   clock.style.transform='scaleX('+(left/5000)+')';
   $('#dRound').textContent=(round===4?'연장전':round+'합')+'　'+Math.ceil(left/1000)+'초';
   if(left>0)animation=requestAnimationFrame(tick);
  }
  tick();timeout=setTimeout(()=>reveal(1,true),5000);
 }
 function beats(a,b){return a===3?b===0||b===2:b===3?a===1:counters[a]===b}
 function reveal(move,auto=false){
  if(phase!=='choose')return;
  phase='reveal';
  const win=move===aiMove?0:beats(move,aiMove)?1:-1;
  const moves=[move,aiMove],winner=win>0?0:win<0?1:-1;
  const block=moves[winner]===1,focusWin=moves[winner]===2,special=moves[winner]===3;
  const title=block?'막고 반격':focusWin?'빈틈 포착':special?(winner?'무쌍 난무':'청룡 승천'):win?'돌격':'맞대결';
  screen('',title,'관우 '+labels[move]+'　·　여포 '+labels[aiMove],watch?'자동 대결 중':'');
  exchange={last:0,start:performance.now(),moves,winner,block,focusWin,special};
  const finish=()=>{exchange=null;settle(move,auto,win)};
  button('연출 건너뛰기',finish);
  timeout=setTimeout(finish,reduceMotion.matches?200:(block||special?2500:1980)+(special?260:180)); // rev2: 타격 멈춤과 판정 글자만큼 길게
 }
 function settle(move,auto,win){
  if(win)scores[win>0?0:1]++;
  [move,aiMove].forEach((m,i)=>{if(m===2)charged[i]=true;if(m===3)charged[i]=false});
  const result=win>0?'승':win<0?'패':'무';
  logbook.push(result);
  screen(win>0?'승':win<0?'패':'무','관우 '+labels[move]+'　·　여포 '+labels[aiMove],
   (auto?'시간 초과로 자동 방어. ':'')+(win>0?'관우가 한 합을 따냈다.':win<0?'여포가 한 합을 따냈다.':'두 장수가 맞섰다.'),
   '관우 '+scores[0]+'승　·　여포 '+scores[1]+'승');
  const final=round===4||(round===3&&scores[0]!==scores[1]);
  const proceed=()=>{
   if(final)finishDuel();else{round++;choose()}
  };
  if(watch){
   button('직접 지휘',()=>{watch=false;proceed()});
   timeout=setTimeout(proceed,950);
  }else button(final?'결과 확인':round===3?'연장전 시작':'다음 합',proceed,true);
 }

 function finishDuel(){
  const diff=scores[0]-scores[1];
  finale={txt:diff>0?'관우 승리':diff<0?'여포 승리':'무승부',sub:`${scores[0]} 대 ${scores[1]}`,col:diff>0?'#ffe08a':diff<0?'#ff8a70':'#e6dcc6',ray:diff>0?'#ffd76a':diff<0?'#ff5a3a':'#cfc6b0',start:performance.now()};if(diff>0)sfx('banner',0,0);else if(diff<0)sfx('fall',0,0);
  hand+=diff>0?30:diff<0?-25:5;
  enemy+=diff<0?30:diff>0?-25:5;
  screen(diff>0?'승':diff<0?'패':'무',diff>0?'관우 승리':diff<0?'여포 승리':'무승부',
   '관우 기력 60 → '+hand+'　·　여포 기력 60 → '+enemy,
   '모의전에서는 행동의 상성으로만 판정해. 기력은 연습이 끝나면 초기화돼.');
  menu();
 }
 function closeDuel(){
  exchange=null;watch=false;token++;clearDuel();phase='closed';root.hidden=true;$('#title').inert=false;$('#duelBtn').focus();
 }

 // ---- rev3: 본편 전투의 일기토 화면 ----
 // 판정·저장은 rules/215-duel-battle.js 의 duelStep 이 한다. 이 화면은 수를 받아 넘기고 결과를 보여 줄 뿐이라, 연출을 건너뛰어도 결과가 같다.
 const headLabel=root.querySelector('.duelHeader span'),cards=[...root.querySelectorAll('.fighter')],card0=cards.map(c=>c.innerHTML),head0=headLabel.textContent,label0=root.getAttribute('aria-label');let bInert=[];
 function bSync(){const rec=battleMode.rec;scores=rec.scores.slice();charged=rec.charged.slice();round=Math.min(4,rec.picks.length+1);
  logbook=rec.picks.map((m,i)=>m===rec.foe[i]?'무':duelBeats(m,rec.foe[i])?'승':'패')}
 function stageBattle(rec,a,d){return new Promise(done=>{
  const key=a.key?pkOf(a.key):null,fi=FACE[key];
  token++;clearDuel();resetDuel();battleMode={rec,done,skipAll:false};names=[a.name,d.name];fxMine=key==='guanyu'?'dragon':'arcs';
  sheets=[duelSheet(key,0),duelSheet(d.boss?'zhangjiao':null,1)];
  headLabel.textContent=(B.cfg.title||'전투')+' · 일기토';
  cards[0].innerHTML=(Number.isInteger(fi)?`<i class="med face${fi>=8?' extra':''}" style="--face:${faceStyle(fi)}"></i>`:`<i class="med">${a.h||a.name[0]}</i>`)+`<strong></strong><output id="dMe"></output>`;
  cards[1].innerHTML=`<i class="med">${d.h||d.name[0]}</i><strong></strong><output id="dFoe"></output>`;
  cards.forEach((c,i)=>c.querySelector('strong').textContent=names[i]);
  // 본편 일기토 동안: 대화상자 이름을 바꾸고, 뒤쪽 전투 화면은 초점·입력을 받지 않게 한다(bClose 에서 되돌림)
  root.setAttribute('aria-label',(B.cfg.title||'전투')+' 일기토');
  bInert=[...document.body.children].filter(e=>e!==root&&!e.inert);bInert.forEach(e=>e.inert=true);
  root.classList.add('inBattle');root.hidden=false;watch=false;exchange=null;walk=null;focus=1;phase='battle';syncSound();bSync();
  screen('',rec.picks.length?`${names[0]} 대 ${names[1]} · 이어서 겨룬다`:`${names[0]}, ${names[1]}에게 일기토를 걸었다`,'3합 승부 · 동점이면 연장 1합 · 그래도 동점이면 무승부',
   `이기면 아군 사기가 오릅니다(${names[0]} +${DUEL_CFG.morSelf}, 그 밖의 아군 +${DUEL_CFG.morAll}). 지거나 비겨도 불이익은 없습니다.`);
  button('승부 시작',bChoose,true);button('자동 대결',()=>{watch=true;bChoose()});button('자동 · 연출 없이',()=>{watch=true;battleMode.skipAll=true;bChoose()});
  panel.firstElementChild.focus()})}
 function bChoose(){
  const rec=battleMode.rec;if(rec.done){bFinish();return}
  bSync();phase='choose';
  if(watch){bReveal(duelAutoPick(rec));return}
  screen('','다음 수를 골라라',names[0]+' '+(charged[0]?'필살기 준비':'대기')+'　·　'+names[1]+' '+(charged[1]?'필살기 준비':'대기'),'필살기는 공격과 집중을 이기지만 방어에 막힙니다. 시간 제한은 없습니다.');
  ['집중 제압','공격 반격','방어 제압','집중 후 사용'].forEach((t,i)=>button(labels[i]+'<small>'+t+'</small>',()=>bReveal(i),i===3&&charged[0],i===3&&!charged[0]))}
 function bReveal(move){
  if(phase!=='choose'||!battleMode)return;phase='reveal';
  const r=duelStep(battleMode.rec,move);if(!r){bFinish();return} // 여기서 결과가 확정되고 저장된다. 아래는 보여 주기
  if(r.pendingSave){bSaveFail(r,r.saveErr);return}
  bPlayRound(r);
 }
 // 저장 확인 실패 화면. 같은 합을 다시 계산하지 않는다. 저장이 확인되기 전에는 결과와 다음 수를 열지 않는다.
 // 쓰기 실패와 '썼지만 확인 못 함'이 같은 화면으로 온다. 이미 저장돼 있었으면 다시 시도할 때 쓰지 않고 넘어간다(duelPersist)
 function bSaveFail(r,err,retried=false){
  phase='save';
  const current=battleMode,pt=savedPoint(); // 시안: 불러올 수 있는 저장이 있을 때만 '저장 불러오기'
  screen('','일기토 저장을 확인하지 못했습니다',
   err==='conflict'?'저장 내용이 달라 덮어쓰지 않았습니다. 다른 창에서 같은 게임을 하고 있다면 그쪽을 확인해 주세요.'
   :err==='read'?'지금은 저장 기록을 확인할 수 없습니다. 저장 공간과 권한을 확인한 뒤 다시 시도해 주세요.'
   :'선택한 수는 이 화면에 남아 있습니다. 저장 공간과 권한을 확인한 뒤 다시 시도해 주세요.',
   (retried?'이번에도 저장을 확인하지 못했습니다. ':'')+
   (pt.raw?'계속 막히면 마지막 저장을 불러올 수 있습니다.'
   :pt.error?'지금은 저장 기록을 확인할 수 없어 불러오기를 할 수 없습니다.'
   :'돌아갈 저장이 없습니다. 저장이 확인될 때까지 다시 시도해 주세요.'));
  button('저장 다시 시도',()=>{
   if(phase!=='save'||current!==battleMode)return;
   if(!duelPersist()){bSaveFail(r,duelSaveErr,true);return}
   phase='reveal';bPlayRound(r);
  },true);
  if(pt.raw)button('저장 불러오기',()=>{if(phase==='save'&&current===battleMode)bRestoreAsk(r,err)});
  panel.firstElementChild.focus();
 }
 // 시안(저장소 주인 결정 전): 확인을 한 번 더 받고, 실패한 합을 저장하거나 무승부로 바꾸지 않은 채 화면을 다시 불러온다 → 타이틀에서 이어하기.
 // 보여 준 저장과 누르는 순간의 저장이 다르면(다른 탭 등) 불러오지 않고 바뀐 시점으로 다시 묻는다
 function bRestoreAsk(r,err,before){
  const current=battleMode,pt=savedPoint();
  if(!pt.raw){bSaveFail(r,err);return}   // 그사이 저장이 사라졌으면 불러올 곳이 있는 것처럼 안내하지 않는다
  phase='restore';
  screen('','마지막 저장을 불러올까요?',pt.t+'시간 · '+(pt.round!=null?'전투 '+pt.round+'라운드':'세계 지도'),
   (before&&before!==pt.raw?'저장이 바뀌어 시점을 다시 확인했습니다. ':'')+
   '저장되지 않은 진행은 사라집니다. 이번 합을 무승부로 바꾸지는 않습니다. 타이틀에서 \'이어하기\'를 눌러 주세요.');
  button('타이틀로',()=>{
   if(phase!=='restore'||current!==battleMode)return;
   const now=savedPoint();
   if(!now.raw){bSaveFail(r,err);return}
   if(now.raw!==pt.raw){bRestoreAsk(r,err,pt.raw);return}
   phase='closed';location.reload();
  });
  button('취소',()=>{if(phase==='restore'&&current===battleMode)bSaveFail(r,err)},true);
  panel.lastElementChild.setAttribute('aria-describedby','dTip');panel.lastElementChild.focus();
 }
 function bPlayRound(r){
  const moves=r.moves,winner=r.winner,block=winner>=0&&moves[winner]===1,focusWin=winner>=0&&moves[winner]===2,special=winner>=0&&moves[winner]===3;
  round=r.i===3?4:r.i+1;
  screen('',block?'막고 반격':focusWin?'빈틈 포착':special?(winner?'적장의 필살':fxMine==='dragon'?'청룡 승천':'필살 일격'):winner<0?'맞대결':'돌격',
   names[0]+' '+labels[moves[0]]+'　·　'+names[1]+' '+labels[moves[1]],watch?'자동 대결 중':'');
  const finish=()=>{exchange=null;bSettle(r)};
  if(battleMode.skipAll){finish();return}
  exchange={last:0,start:performance.now(),moves,winner,block,focusWin,special};
  button('연출 건너뛰기',finish);button('끝까지 건너뛰기',()=>{battleMode.skipAll=true;if(!watch)watch=true;finish()});
  timeout=setTimeout(finish,reduceMotion.matches?200:(block||special?2500:1980)+(special?260:180))}
 function bSettle(r){
  const rec=battleMode.rec;bSync();round=rec.picks.length;
  screen('',names[0]+' '+labels[r.moves[0]]+'　·　'+names[1]+' '+labels[r.moves[1]],r.winner===0?names[0]+'이(가) 한 합을 따냈다.':r.winner===1?names[1]+'이(가) 한 합을 따냈다.':'두 장수가 맞섰다.',names[0]+' '+scores[0]+'승　·　'+names[1]+' '+scores[1]+'승');
  const next=rec.done?bFinish:bChoose;
  if(watch){if(battleMode.skipAll){next();return}button('직접 고르기',()=>{watch=false;next()});timeout=setTimeout(next,950)}
  else button(rec.done?'결과 확인':rec.picks.length===3?'연장전 시작':'다음 합',next,true)}
 function bFinish(){
  const rec=battleMode.rec,diff=rec.win;bSync();round=rec.picks.length;
  if(battleMode.skipAll){bClose();return}
  finale={txt:diff>0?names[0]+' 승리':diff<0?names[1]+' 승리':'무승부',sub:`${scores[0]} 대 ${scores[1]}`,col:diff>0?'#ffe08a':diff<0?'#ff8a70':'#e6dcc6',ray:diff>0?'#ffd76a':diff<0?'#ff5a3a':'#cfc6b0',start:performance.now()};if(diff>0)sfx('banner',0,0);
  screen('',finale.txt,diff>0?`아군 사기가 오릅니다 · ${names[0]} +${DUEL_CFG.morSelf}, 그 밖의 아군 +${DUEL_CFG.morAll}`:'전투에는 영향이 없습니다.','전장으로 돌아가 원래 공격을 이어 갑니다.');
  button('전장으로',bClose,true);panel.firstElementChild.focus()}
 function bClose(){
  const m=battleMode;if(!m)return;battleMode=null;exchange=null;watch=false;token++;clearDuel();phase='closed';finale=null;focus=0;
  bInert.forEach(e=>e.inert=false);bInert=[];root.setAttribute('aria-label',label0);
  root.hidden=true;root.classList.remove('inBattle');names=['관우','여포'];sheets=null;fxMine='dragon';headLabel.textContent=head0;cards.forEach((c,i)=>c.innerHTML=card0[i]);m.done()}
 duelStage=stageBattle;
 $('#duelBtn').onclick=()=>{
  root.hidden=false;$('#title').inert=true;syncSound();setup();$('#dExit').focus();
 };
 $('#dExit').onclick=closeDuel;
 root.onkeydown=e=>{if(e.key==='Escape'&&!battleMode)closeDuel()};
}
