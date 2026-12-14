/* ---- 전투 무대 rev3 (전투 화면 전면 개선 · docs/전투화면_개선.md) ----
   rev3 (2차 개선): 떠오르는 글자가 서로 겹치지 않게 자리를 잡는다. 사기 변화는 군기 옆에 작게. 격자선 세기(ST.grid), 느린 기기용 품질 낮춤(ST.q)
   rev2: 필살기 효과 보강 — 충격파(fxWave), 방사선(fxStreaks), 빛기둥(fxPillar), 잔상(fxGhost), 솟는 바위(fxSpike), 바닥 문양(fxRune), 칼날의 호(fxArc)
   연출 시계, 카메라 연출, 효과(먼지·불꽃·베기·화살·숫자·낙뢰·용), 화면 전체 효과(섬광·필살기 컷인·차례 띠).
   이 파일의 어떤 것도 전투 규칙이나 규칙용 난수(rnd)를 건드리지 않는다. 효과의 무작위는 Math.random 만 쓴다.
   좌표는 전장 좌표(iso() 가 돌려주는 값)다. 보이지 않는 칸에서는 효과를 만들지 않는다(안개 속 적 위치 보호). */
const ST={t:0,last:0,hitstop:0,slow:0,skip:false,shake:0,punch:0,flash:0,flashC:'#fff',dark:0,dk:0,cut:null,banner:null,cutSeen:new Set(),focus:[],fk:0,grid:.03,q:0,ft:16,slowT:0,fastT:0,bigAt:'',drawn:{tiles:0,figs:0,fog:0},
 parts:[],texts:[],rings:[],slashes:[],arrows:[],stamps:[],bolts:[],ribbons:[],cracks:[],waves:[],streaks:[],pillars:[],ghosts:[],spikes:[],runes:[],arcs:[],waiters:[],frames:[]};
const FX_LISTS=['parts','texts','rings','slashes','arrows','stamps','bolts','ribbons','cracks','waves','streaks','pillars','ghosts','spikes','runes','arcs'];
const rr=(a,b)=>a+Math.random()*(b-a);
const lerp=(a,b,t)=>a+(b-a)*t;
const easeIO=t=>t<.5?2*t*t:1-Math.pow(-2*t+2,2)/2;
const easeOut=t=>1-Math.pow(1-t,3);
const easeIn=t=>t*t;
const backOut=t=>{const c=1.70158;return 1+(c+1)*Math.pow(t-1,3)+c*Math.pow(t-1,2)};
// 연출을 실제로 보여 주는가. 연출 끔·움직임 줄이기·시뮬레이션·건너뛰기 중에는 보여 주지 않는다
const fxOn=()=>!SIM.fast&&!ST.skip&&effectsOn();
function stageReset(){for(const k of FX_LISTS)ST[k].length=0;
 ST.hitstop=ST.slow=ST.shake=ST.punch=ST.flash=ST.dark=ST.dk=ST.fk=0;ST.focus=[];ST.cut=null;ST.banner=null;ST.skip=false;ST.cutSeen=new Set();CAMFX.on=false;CAMFX.saved=null;
 const w=ST.waiters.splice(0),f=ST.frames.splice(0);w.forEach(x=>x.r());f.forEach(r=>r())}
/* ---- 연출 시계: 타격 멈춤(hitstop) 동안에는 시간이 흐르지 않아 움직임 전체가 잠깐 멎는다 ---- */
// 연출 시간으로 ms 만큼 기다린다. 화면이 그려지지 않는 상황(탭이 가려짐)에서도 멈추지 않도록 실제 시간 상한을 둔다
function vwait(ms,tag){
 if(!fxOn()||ms<=0)return Promise.resolve();
 return new Promise(r=>{const w={t:ST.t+ms,r,done:false,tag};const fin=()=>{if(!w.done){w.done=true;r()}};w.r=fin;ST.waiters.push(w);setTimeout(fin,ms+700)})}
// 화면이 그려지지 않는 동안(탭이 가려짐)에도 연출 시계가 멈추지 않게 한다
function vframe(){return new Promise(r=>{let done=false;const fin=()=>{if(!done){done=true;r()}};ST.frames.push(fin);setTimeout(()=>{if(!done&&performance.now()-ST.last>120)ST.t+=60;fin()},60)})}
// ms 동안 f(0→1) 을 매 화면마다 부른다. 연출을 보여 주지 않을 때는 끝 값만 한 번 부른다
async function tween(ms,f,ease=easeIO){
 if(!fxOn()){f(1);return}
 const t0=ST.t;for(;;){if(!fxOn()){f(1);return}const k=Math.min(1,(ST.t-t0)/ms);f(ease(k));if(k>=1)return;await vframe()}}
function hitStop(ms){if(fxOn())ST.hitstop=Math.max(ST.hitstop,ms)}
// 화면 흔들림. 과하지 않게 상한을 둔다
function shake(a){if(fxOn())ST.shake=Math.min(.8,ST.shake+a)}
function punch(a){if(fxOn())ST.punch=Math.max(ST.punch,a)}
function flash(a=.5,c='#fff'){if(fxOn()){ST.flash=Math.max(ST.flash,a);ST.flashC=c}}
/* ---- 카메라 연출: 목표를 정하면 매 화면 부드럽게 따라간다. 사람이 화면을 끌면 바로 손을 뗀다 ---- */
const CAMFX={on:false,tx:0,ty:0,tz:1,wx:0,wy:0,wz:0,saved:null,user:false};
function camGo(x,y,z){
 z=z||camB.z;const w=B.N*TW/2;x=clamp(x,-w,w);y=clamp(y,portrait()?-VH/(4*z):-40,B.N*TH);
 if(!fxOn()){camB.x=x;camB.y=y;camB.z=z;clampCam();CAMFX.on=false;return}
 CAMFX.tx=x;CAMFX.ty=y;CAMFX.tz=z;CAMFX.on=true;CAMFX.wx=camB.x;CAMFX.wy=camB.y;CAMFX.wz=camB.z}
// 행동 전의 시점을 기억해 두었다가 끝난 뒤 되돌린다. 그 사이 사람이 화면을 옮겼으면 되돌리지 않는다
function camSave(){if(fxOn()&&!CAMFX.saved){CAMFX.saved={x:CAMFX.on?CAMFX.tx:camB.x,y:CAMFX.on?CAMFX.ty:camB.y,z:CAMFX.on?CAMFX.tz:camB.z};CAMFX.user=false}}
function camRestore(){const s=CAMFX.saved;CAMFX.saved=null;if(!s||CAMFX.user)return;if(fxOn())camGo(s.x,s.y,s.z);else{CAMFX.on=false}}
function camStep(dt){
 if(!CAMFX.on)return;
 if(camB.x!==CAMFX.wx||camB.y!==CAMFX.wy||camB.z!==CAMFX.wz){CAMFX.on=false;CAMFX.user=true;return} // 다른 곳(끌기·확대·시험)에서 화면을 옮겼다
 const k=1-Math.pow(.0012,dt/1000);
 camB.x=lerp(camB.x,CAMFX.tx,k);camB.y=lerp(camB.y,CAMFX.ty,k);camB.z=lerp(camB.z,CAMFX.tz,k);
 if(Math.abs(camB.x-CAMFX.tx)<.4&&Math.abs(camB.y-CAMFX.ty)<.4&&Math.abs(camB.z-CAMFX.tz)<.004){camB.x=CAMFX.tx;camB.y=CAMFX.ty;camB.z=CAMFX.tz;CAMFX.on=false}
 clampCam();CAMFX.wx=camB.x;CAMFX.wy=camB.y;CAMFX.wz=camB.z}
// 두 칸 사이를 조금 당겨 본다(교전·필살기)
function camFocus(x0,y0,x1,y1,zoom=1.12){
 const a=iso(x0,y0,T(x0,y0).h),b=iso(x1,y1,T(x1,y1).h);const z=clamp(Math.max(camB.z,camHome())*zoom,camB.z,2.3);
 const [cx,cy]=camAim((a[0]+b[0])/2,(a[1]+b[1])/2,z);camGo(cx,cy,z)}
// 조명: 맞붙은 부대만 밝게 두고 나머지 전장을 살짝 어둡게 한다(빽빽한 전열에서도 누가 싸우는지 보이게)
function focusOn(...us){if(fxOn())ST.focus=[...new Set([...ST.focus,...us.filter(Boolean)])]}
function focusOff(){ST.focus=[]}
/* ---- 보이는 칸인가 ---- */
const seenTile=(x,y)=>inB(Math.round(x),Math.round(y))&&!!B.vis[Math.round(y)*B.N+Math.round(x)];
/* ---- 효과 만들기 (전장 좌표) ---- */
const ROOM=()=>ST.parts.length<(ST.q?200:460);
function fxDust(x,y,n=4,sp=1){if(!fxOn()||!ROOM())return;for(let i=0;i<n;i++)ST.parts.push({k:'dust',x:x+rr(-6,6),y:y+rr(-2,2),vx:rr(-18,18)*sp,vy:rr(-15,-3)*sp,r:rr(2.4,5.2),life:rr(.45,.85),t:0})}
function fxSparks(x,y,n=10,dir=0,c='#ffe9a8',spread=1.25){if(!fxOn()||!ROOM())return;for(let i=0;i<n;i++){const a=dir+rr(-spread,spread),v=rr(80,230);ST.parts.push({k:'spark',x,y,vx:Math.cos(a)*v,vy:Math.sin(a)*v*.6-rr(20,80),life:rr(.16,.36),t:0,c})}}
function fxDebris(x,y,n=6,cs=['#6f8a3a','#8a6b3e']){if(!fxOn()||!ROOM())return;for(let i=0;i<n;i++)ST.parts.push({k:'deb',x,y,vx:rr(-60,60),vy:rr(-120,-45),life:rr(.45,.85),t:0,r:rr(1,2.2),c:cs[i%cs.length],g:300})}
function fxGlow(x,y,r,c='255,240,200',life=.28){if(fxOn())ST.parts.push({k:'glow',x,y,r,c,life,t:0,vx:0,vy:0})}
function fxEmber(x,y,n=3){if(!fxOn()||!ROOM())return;for(let i=0;i<n;i++)ST.parts.push({k:'ember',x:x+rr(-9,9),y:y-rr(2,10),vx:rr(-14,14),vy:rr(-70,-30),life:rr(.5,1),t:0})}
function fxFlame(x,y,n=2,pw=1){if(!fxOn()||!ROOM())return;for(let i=0;i<n;i++)ST.parts.push({k:'flame',x:x+rr(-13,13),y:y+rr(-4,3),vx:rr(-8,8),vy:rr(-46,-20),r:rr(4.5,8)*(.6+pw*.5),life:rr(.3,.55),t:0})}
function fxSmoke(x,y,n=1){if(!fxOn()||!ROOM())return;for(let i=0;i<n;i++)ST.parts.push({k:'smoke',x:x+rr(-6,6),y:y-16,vx:rr(2,14),vy:rr(-26,-13),r:rr(7,11),life:rr(1,1.7),t:0})}
function fxLeaf(x,y,n=5,c='#9fe8b4'){if(!fxOn()||!ROOM())return;for(let i=0;i<n;i++)ST.parts.push({k:'leaf',x:x+rr(-14,14),y:y-rr(0,30),vx:rr(-12,12),vy:rr(-34,-10),life:rr(.7,1.3),t:0,c,r:rr(1.2,2.4),ph:rr(0,6)})}
function fxRing(x,y,r=36,c='#fff3c4',w=3,dur=.42,delay=0){if(fxOn())ST.rings.push({x,y,r,c,w,dur,t:-delay})}
function fxSlash(x,y,ang,len=46,c='#fff1c9',dur=.24,delay=0){if(fxOn())ST.slashes.push({x,y,ang,len,c,dur,t:-delay})}
function fxCrack(x,y,ang,len=30){if(fxOn())ST.cracks.push({x,y,a:ang,len,seed:Math.floor(rr(1,9999)),t:0,life:1.6})}
function fxBolt(x,y,c='255,240,150',h=150){if(!fxOn())return;const pts=[];let px=x+rr(-18,18),py=y-h;pts.push([px,py]);while(py<y-8){py+=rr(12,22);px+=(x-px)*.35+rr(-9,9);pts.push([px,Math.min(py,y)])}ST.bolts.push({pts,c,t:0,life:.34});fxGlow(x,y-6,34,c,.3);fxSparks(x,y-4,10,-1.57,'#fff7c4',3.14)}
// 화살·기탄. kind: arrow 화살 · orb 기탄(책사) · mote 치유의 기운
function fxArrow(x0,y0,x1,y1,h=26,dur=.3,delay=0,kind='arrow',c='#f6ecc8'){if(fxOn())ST.arrows.push({x0,y0,x1,y1,h,dur,t:-delay,kind,c,hit:false})}
// 충격파: 둘레가 밝은 고리가 퍼져 나간다. 부대 위에 그려서 전장에서 또렷이 보인다
function fxWave(x,y,r,c='255,235,190',dur=.5,delay=0,th=24){if(fxOn())ST.waves.push({x,y,r,c,dur,th,t:-delay})}
// 방사선: 바깥으로 터져 나가는 선
function fxStreaks(x,y,n,r0,r1,c='255,240,200',dur=.4,delay=0){if(!fxOn())return;const L=[];for(let i=0;i<n;i++)L.push([i/n*6.283+rr(-.12,.12),rr(.7,1.15),rr(.25,.5)]);ST.streaks.push({x,y,L,r0,r1,c,dur,t:-delay})}
// 빛기둥
function fxPillar(x,y,h=120,w=26,c='255,230,150',dur=.6,delay=0){if(fxOn())ST.pillars.push({x,y,h,w,c,dur,t:-delay})}
// 잔상: 장수 그림을 그 자리에 잠깐 남긴다
function fxGhost(art,x,y,h,flip,life=.3){if(fxOn()&&art&&art.img)ST.ghosts.push({img:art.img,sx:art.sx,sy:art.sy,sw:art.sw,x,y,h,flip,life,t:0})}
// 땅에서 솟는 바위
function fxSpike(x,y,h=26,delay=0){if(fxOn())ST.spikes.push({x:x+rr(-9,9),y:y+rr(-4,4),h:h*rr(.75,1.2),tilt:rr(-.25,.25),w:rr(7,11),t:-delay,life:.95})}
// 바닥의 문양
function fxRune(x,y,r,c='140,200,255',dur=1,delay=0){if(fxOn())ST.runes.push({x,y,r,c,dur,t:-delay})}
// 휘두르는 칼날의 호. turns: 도는 바퀴 수(음수면 반대로)
function fxArc(x,y,r,a0,turns,c='255,240,200',dur=.42,delay=0){if(fxOn())ST.arcs.push({x,y,r,a0,turns,c,dur,t:-delay})}
// 큰 글자 도장 (격파, 기습 같은 짧은 말)
function fxStamp(x,y,txt,c='#ffd76a',sz=13){if(fxOn())ST.stamps.push({x,y,txt,c,sz,t:0,life:1.15})}
/* ---- 떠오르는 글자: 피해·회복 숫자와 짧은 말. 새 글자는 이미 떠 있는 글자(옆 칸 포함)와 겹치지 않는 자리로 올라간다 ---- */
const textZoom=()=>clamp(1.5/camB.z,.8,1.5); // 화면을 물려도 읽을 수 있게 글자를 키운다
const TEXT_PX={dmg:12.6,stamp:12.5,label:9.2,mor:7.8};
function textBox(t){const px=TEXT_PX[t.kind]*(t.kind==='dmg'&&t.big?1.4:1)*textZoom(),w=Math.max(10,[...t.txt].length*px*.66+4),h=px*1.22;return{x:t.x-w/2,y:t.y-h*.8,w,h}}
function fxText(gx,gy,txt,c,kind='label',big=false){
 if(SIM.fast||scene!=='battle'||!inB(gx,gy)||!B.vis[gy*B.N+gx])return;
 const o=B.units.find(u=>!u.dead&&u.x===gx&&u.y===gy);if(o&&!unitVisible(o))return;
 const [sx,sy]=iso(gx,gy,T(gx,gy).h),mm=/^사기 ([+-]\d+)$/.exec(txt);
 if(mm){ // 사기 변화: 같은 칸은 한 줄로 합치고, 군기 옆에 작게 띄운다(피해 숫자와 섞이지 않게)
  const old=ST.texts.find(t=>t.mor!=null&&t.gx===gx&&t.gy===gy&&t.t<.7);
  if(old){old.mor+=+mm[1];old.txt=`사기 ${old.mor>0?'+':''}${old.mor}`;old.c=old.mor>0?'#9fe0ff':'#ffb27a';return}
  kind='mor'}
 if(kind==='dmg'&&ST.bigAt===gx+','+gy){big=true;ST.bigAt=''}
 if(txt==='대장 격파!')ST.texts=ST.texts.filter(t=>!(t.gx===gx&&t.gy===gy&&t.txt==='퇴각'&&t.t<.5)); // 대장이 쓰러지면 '퇴각' 대신 '대장 격파!' 하나만 띄운다
 const live=ST.texts.filter(t=>t.t<.9),near=live.filter(t=>t.gx===gx&&t.gy===gy&&t.kind!=='mor').length;
 const n={gx,gy,x:sx+(kind==='mor'?33*textZoom():0),y:kind==='mor'?sy-57:sy-74,txt,c,kind,big,mor:mm?+mm[1]:null,t:kind==='mor'?0:-near*.12,vy:kind==='dmg'?-20:kind==='mor'?-7:-11,life:kind==='dmg'?(big?1.3:1.05):kind==='stamp'?1.3:1.1};
 for(let i=0;i<10;i++){const a=textBox(n);if(!live.some(t=>{const b=textBox(t);return a.x<b.x+b.w&&b.x<a.x+a.w&&a.y<b.y+b.h+1&&b.y<a.y+a.h+1}))break;n.y-=a.h+1.5}
 ST.texts.push(n);if(ST.texts.length>40)ST.texts.shift()}
/* ---- 매 화면: 시계, 카메라, 효과 나이 먹이기 ---- */
function stageStep(){
 const tn=performance.now();let dt=ST.last?Math.min(50,tn-ST.last):16;ST.last=tn;
 ST.ft=lerp(ST.ft,dt,.06); // 느린 기기: 1.5초 넘게 화면이 초당 37장 아래면 효과 수를 줄이고, 4초 넘게 빠르면 되돌린다
 if(ST.ft>27){ST.slowT+=dt;if(ST.slowT>1500)ST.q=1}else ST.slowT=0;
 if(ST.q&&ST.ft<17.5){ST.fastT+=dt;if(ST.fastT>4000){ST.q=0;ST.fastT=0}}else ST.fastT=0;
 ST.grid=lerp(ST.grid,B.selU||(B.state&&B.state!=='idle'&&B.state!=='info')?.26:.03,1-Math.pow(.004,dt/1000));
 if(ST.hitstop>0){ST.hitstop-=dt;dt=0}else if(ST.slow>0){ST.slow-=dt;dt*=.3}
 ST.t+=dt;const s=dt/1000;
 for(let i=ST.waiters.length-1;i>=0;i--){const w=ST.waiters[i];if(w.done||ST.t>=w.t||ST.skip){ST.waiters.splice(i,1);w.r()}}
 const fr=ST.frames.splice(0);for(const f of fr)f();
 camStep(dt||16);
 ST.shake=Math.max(0,ST.shake-s*2.4);ST.punch=Math.max(0,ST.punch-s*.6);ST.flash=Math.max(0,ST.flash-s*3.4);ST.dk=lerp(ST.dk,ST.dark,1-Math.pow(.002,s));ST.fk=lerp(ST.fk,ST.focus.length&&fxOn()?1:0,1-Math.pow(.0015,Math.max(s,.016)));
 const step=(arr,f)=>{for(let i=arr.length-1;i>=0;i--){const p=arr[i];p.t+=s;if(p.t<0)continue;if(f)f(p);if(p.t>=(p.life||p.dur))arr.splice(i,1)}};
 step(ST.parts,p=>{p.x+=p.vx*s;p.y+=p.vy*s;if(p.k==='dust'||p.k==='smoke'){p.vx*=.94;p.vy*=.96}else if(p.k==='spark'){p.vy+=300*s}else if(p.k==='deb'){p.vy+=p.g*s}else if(p.k==='ember'){p.vx+=rr(-40,40)*s}else if(p.k==='leaf'){p.vx+=Math.sin(ST.t/200+p.ph)*40*s}});
 step(ST.texts,p=>{p.y+=p.vy*s;p.vy*=.9});for(const k of['rings','slashes','stamps','bolts','ribbons','cracks','waves','streaks','pillars','ghosts','spikes','runes','arcs'])step(ST[k]);
 for(let i=ST.arrows.length-1;i>=0;i--){const a=ST.arrows[i];a.t+=s;if(a.t>=a.dur&&!a.hit){a.hit=true;if(a.kind==='arrow')fxDust(a.x1,a.y1,1,.5);else fxGlow(a.x1,a.y1-8,14,a.kind==='mote'?'150,255,190':'170,240,255',.22)}if(a.t>a.dur+.04)ST.arrows.splice(i,1)}
 if(ST.cut){ST.cut.t+=s;if(ST.cut.t>=ST.cut.life)ST.cut=null}
 if(ST.banner){ST.banner.t+=s;if(ST.banner.t>=ST.banner.life)ST.banner=null}
 B.fx=B.fx.filter(f=>tn-f.t0<f.dur);
 return s}
/* ---- 그리기: 땅 위 효과(부대 아래) ---- */
function drawGroundFx(c){
 for(const k of ST.cracks){const g=Math.min(1,k.t/.16),a=k.t>1?1-(k.t-1)/.6:1;c.save();c.translate(k.x,k.y);c.scale(1,.5);c.rotate(k.a);c.beginPath();c.moveTo(6,0);let sd=k.seed;const rn=()=>{sd=(sd*9301+49297)%233280;return sd/233280};const n=8;for(let i=1;i<=n*g;i++)c.lineTo(6+k.len*i/n,(rn()-.5)*9);
  c.strokeStyle=`rgba(20,12,6,${.7*a})`;c.lineWidth=2.4;c.stroke();c.globalCompositeOperation='lighter';c.strokeStyle=`rgba(255,200,120,${.8*a*(1-Math.min(1,k.t/.5))})`;c.lineWidth=1.2;c.stroke();c.restore()}
 for(const q of ST.runes){if(q.t<0)continue;const k=q.t/q.dur,a=Math.sin(Math.min(1,k)*Math.PI),rot=ST.t/650;c.save();c.translate(q.x,q.y);c.scale(1,.5);c.globalCompositeOperation='lighter';c.strokeStyle=`rgba(${q.c},${.9*a})`;
  c.lineWidth=1.7;c.beginPath();c.arc(0,0,q.r,0,7);c.stroke();c.setLineDash([6,5]);c.lineWidth=1.2;c.beginPath();c.arc(0,0,q.r*.84,rot,rot+6.283);c.stroke();c.setLineDash([]);
  for(const o of[0,3.1416]){c.beginPath();for(let i=0;i<=3;i++){const an=-rot*1.3+o+i*2.0944,px=Math.cos(an)*q.r*.84,py=Math.sin(an)*q.r*.84;i?c.lineTo(px,py):c.moveTo(px,py)}c.stroke()}
  const g=c.createRadialGradient(0,0,0,0,0,q.r);g.addColorStop(0,`rgba(${q.c},${.22*a})`);g.addColorStop(1,`rgba(${q.c},0)`);c.fillStyle=g;c.beginPath();c.arc(0,0,q.r,0,7);c.fill();c.restore()}
 for(const r of ST.rings){if(r.t<0)continue;const k=r.t/r.dur,rad=r.r*easeOut(k);c.save();c.translate(r.x,r.y);c.scale(1,.5);c.globalCompositeOperation='lighter';c.globalAlpha=1-k;c.strokeStyle=r.c;c.lineWidth=r.w*(1-k)+.6;c.beginPath();c.arc(0,0,rad,0,7);c.stroke();c.restore()}}
/* ---- 그리기: 부대 위 효과 ---- */
function drawAirFx(c){
 for(const q of ST.ghosts){const a=1-q.t/q.life;c.save();c.globalCompositeOperation='lighter';drawFigure(c,q.img,q.sx,q.sy,q.sw,q.x,q.y,q.h,q.flip,a*.5);c.restore()}
 for(const q of ST.spikes){if(q.t<0)continue;const g=backOut(Math.min(1,q.t/.14)),a=q.t>q.life-.3?Math.max(0,(q.life-q.t)/.3):1,h=q.h*g;c.save();c.translate(q.x,q.y);c.rotate(q.tilt);c.globalAlpha=a;
  c.beginPath();c.moveTo(-q.w/2,0);c.lineTo(0,-h);c.lineTo(q.w/2,0);c.closePath();const gr=c.createLinearGradient(-q.w/2,0,q.w/2,0);gr.addColorStop(0,'#9a8a68');gr.addColorStop(.5,'#5e513b');gr.addColorStop(1,'#2e261a');c.fillStyle=gr;c.fill();
  c.strokeStyle='rgba(255,232,190,.6)';c.lineWidth=.7;c.beginPath();c.moveTo(-q.w/2,0);c.lineTo(0,-h);c.stroke();c.restore()}
 for(const p of ST.pillars){if(p.t<0)continue;const k=p.t/p.dur,a=Math.sin(Math.min(1,k*1.1)*Math.PI),w=p.w*(1.15-k*.45);c.save();c.globalCompositeOperation='lighter';
  const g=c.createLinearGradient(p.x-w/2,0,p.x+w/2,0);g.addColorStop(0,`rgba(${p.c},0)`);g.addColorStop(.32,`rgba(${p.c},.5)`);g.addColorStop(.5,'rgba(255,255,255,.9)');g.addColorStop(.68,`rgba(${p.c},.5)`);g.addColorStop(1,`rgba(${p.c},0)`);c.fillStyle=g;
  for(let i=0;i<6;i++){c.globalAlpha=a*(1-i/6.5);c.fillRect(p.x-w/2,p.y-p.h*(i+1)/6,w,p.h/6+.5)}
  c.globalAlpha=1;const b=c.createRadialGradient(p.x,p.y,0,p.x,p.y,w*1.4);b.addColorStop(0,`rgba(${p.c},${.75*a})`);b.addColorStop(1,`rgba(${p.c},0)`);c.fillStyle=b;c.save();c.translate(p.x,p.y);c.scale(1,.5);c.beginPath();c.arc(0,0,w*1.4,0,7);c.restore();c.fill();c.restore()}
 for(const w of ST.waves){if(w.t<0)continue;const k=w.t/w.dur,rad=Math.max(1,w.r*easeOut(k)),a=1-k;c.save();c.translate(w.x,w.y);c.scale(1,.5);c.globalCompositeOperation='lighter';
  const g=c.createRadialGradient(0,0,Math.max(0,rad-w.th),0,0,rad+2);g.addColorStop(0,`rgba(${w.c},0)`);g.addColorStop(.72,`rgba(${w.c},${.4*a})`);g.addColorStop(.93,`rgba(255,255,255,${.85*a})`);g.addColorStop(1,`rgba(${w.c},0)`);
  c.fillStyle=g;c.beginPath();c.arc(0,0,rad+2,0,7);c.fill();c.restore()}
 for(const q of ST.arcs){if(q.t<0)continue;const k=q.t/q.dur,sg=Math.sign(q.turns)||1,head=q.a0+q.turns*6.283*easeOut(k),a=k<.75?1:1-(k-.75)/.25;c.save();c.translate(q.x,q.y);c.scale(1,.5);c.globalCompositeOperation='lighter';c.lineCap='round';
  for(let i=0;i<7;i++){const f=i/7;c.strokeStyle=`rgba(${q.c},${a*(1-f)*.75})`;c.lineWidth=7.5-i*.9;c.beginPath();c.arc(0,0,q.r,head-sg*(f+.15)*1.7,head-sg*f*1.7,sg<0);c.stroke()}
  c.strokeStyle=`rgba(255,255,255,${a})`;c.lineWidth=2.2;c.beginPath();c.arc(0,0,q.r,head-sg*.32,head,sg<0);c.stroke();c.restore()}
 for(const q of ST.streaks){if(q.t<0)continue;const k=q.t/q.dur,e=easeOut(k),a=1-k;c.save();c.translate(q.x,q.y);c.scale(1,.62);c.globalCompositeOperation='lighter';c.lineCap='round';c.strokeStyle=`rgba(${q.c},${a*.85})`;c.lineWidth=1.7;c.beginPath();
  for(const [an,m,len] of q.L){const r1=lerp(q.r0,q.r1,e)*m,r0=Math.max(q.r0*.6,r1-(q.r1-q.r0)*len*(1-k*.5));c.moveTo(Math.cos(an)*r0,Math.sin(an)*r0);c.lineTo(Math.cos(an)*r1,Math.sin(an)*r1)}c.stroke();c.restore()}
 for(const rb of ST.ribbons){const P=rb.pts;if(P.length<3)continue;const a=1-Math.max(0,(rb.t-rb.hold)/(rb.life-rb.hold)),W=rb.w||1;c.save();c.globalCompositeOperation='lighter';c.lineCap='round';c.lineJoin='round';
  for(const [w0,col] of [[13*W,`rgba(${rb.c1},${.42*a})`],[6*W,`rgba(${rb.c2},${.75*a})`],[2*W,`rgba(255,255,255,${.95*a})`]]){c.beginPath();for(let i=0;i<P.length;i++){const k=i/(P.length-1),wob=rb.wob?Math.sin(k*17-ST.t/55)*rb.wob*(1-k*.5):0;i?c.lineTo(P[i][0],P[i][1]+wob):c.moveTo(P[i][0],P[i][1]+wob)}c.strokeStyle=col;c.lineWidth=w0;c.stroke()}
  if(rb.head&&rb.t<rb.hold+.1){const [hx,hy]=P[P.length-1];const g=c.createRadialGradient(hx,hy,0,hx,hy,15);g.addColorStop(0,'rgba(255,255,255,.95)');g.addColorStop(.4,`rgba(${rb.c2},.8)`);g.addColorStop(1,`rgba(${rb.c1},0)`);c.fillStyle=g;c.beginPath();c.arc(hx,hy,15,0,7);c.fill();
   const q=P[Math.max(0,P.length-4)],an=Math.atan2(hy-q[1],hx-q[0]);c.strokeStyle=`rgba(${rb.c2},.9)`;c.lineWidth=1.4;for(const d of[-.9,.9]){c.beginPath();c.moveTo(hx,hy);c.quadraticCurveTo(hx-Math.cos(an+d)*9,hy-Math.sin(an+d)*9-5,hx-Math.cos(an+d*.5)*19,hy-Math.sin(an+d*.5)*19-9);c.stroke()}}
  c.restore()}
 for(const a of ST.arrows){if(a.t<0)continue;const k=Math.min(1,a.t/a.dur),x=lerp(a.x0,a.x1,k),gy=lerp(a.y0,a.y1,k),y=gy-Math.sin(k*Math.PI)*a.h,k2=Math.min(1,k+.04),x2=lerp(a.x0,a.x1,k2),y2=lerp(a.y0,a.y1,k2)-Math.sin(k2*Math.PI)*a.h,ang=Math.atan2(y2-y,x2-x);
  if(a.kind==='arrow'){c.fillStyle='rgba(0,0,0,.2)';c.beginPath();c.ellipse(x,gy,2.6,.9,0,0,7);c.fill();
   c.save();c.translate(x,y);c.rotate(ang);c.strokeStyle=a.c;c.lineWidth=1.05;c.beginPath();c.moveTo(-7,0);c.lineTo(1.5,0);c.stroke();c.fillStyle='#d9dde0';c.beginPath();c.moveTo(3.2,0);c.lineTo(.6,-1.2);c.lineTo(.6,1.2);c.fill();c.globalCompositeOperation='lighter';c.strokeStyle='rgba(255,250,220,.3)';c.lineWidth=.6;c.beginPath();c.moveTo(-15,0);c.lineTo(-6,0);c.stroke();c.restore()}
  else{const col=a.kind==='mote'?'150,255,190':'170,240,255';c.save();c.globalCompositeOperation='lighter';const g=c.createRadialGradient(x,y,0,x,y,7);g.addColorStop(0,`rgba(255,255,255,.95)`);g.addColorStop(.35,`rgba(${col},.8)`);g.addColorStop(1,`rgba(${col},0)`);c.fillStyle=g;c.beginPath();c.arc(x,y,7,0,7);c.fill();
   c.strokeStyle=`rgba(${col},.5)`;c.lineWidth=1.6;c.beginPath();c.moveTo(x,y);c.lineTo(x-Math.cos(ang)*11,y-Math.sin(ang)*11);c.stroke();c.restore()}}
 for(const p of ST.parts){if(p.t<0)continue;const a=1-p.t/p.life;
  if(p.k==='dust'){c.fillStyle=`rgba(222,204,164,${.4*a})`;c.beginPath();c.arc(p.x,p.y,p.r*(1+p.t*1.5),0,7);c.fill()}
  else if(p.k==='smoke'){const r=p.r*(1+p.t*1.1),g=c.createRadialGradient(p.x,p.y,0,p.x,p.y,r);g.addColorStop(0,`rgba(52,46,42,${.2*a})`);g.addColorStop(1,'rgba(52,46,42,0)');c.fillStyle=g;c.beginPath();c.arc(p.x,p.y,r,0,7);c.fill()}
  else if(p.k==='spark'){c.save();c.globalCompositeOperation='lighter';c.strokeStyle=p.c;c.globalAlpha=a;c.lineWidth=1.1;c.beginPath();c.moveTo(p.x,p.y);c.lineTo(p.x-p.vx*.035,p.y-p.vy*.035);c.stroke();c.restore()}
  else if(p.k==='deb'){c.fillStyle=p.c;c.globalAlpha=a;c.fillRect(p.x,p.y,p.r,p.r);c.globalAlpha=1}
  else if(p.k==='flame'){const k=p.t/p.life,r=Math.max(.8,p.r*(1.25-k*.8)),col=k<.25?'255,214,120':k<.6?'255,128,36':'200,48,16';c.save();c.globalCompositeOperation='lighter';c.translate(p.x,p.y);c.scale(.8,1.25);const g=c.createRadialGradient(0,r*.3,0,0,0,r);g.addColorStop(0,`rgba(${col},${.62*a})`);g.addColorStop(.55,`rgba(${col},${.3*a})`);g.addColorStop(1,`rgba(${col},0)`);c.fillStyle=g;c.beginPath();c.arc(0,0,r,0,7);c.fill();c.restore()}
  else if(p.k==='ember'){c.save();c.globalCompositeOperation='lighter';c.fillStyle=`rgba(255,190,90,${a})`;c.fillRect(p.x,p.y,1,1);c.restore()}
  else if(p.k==='leaf'){c.save();c.globalAlpha=a;c.translate(p.x,p.y);c.rotate(ST.t/260+p.ph);c.fillStyle=p.c;c.beginPath();c.ellipse(0,0,p.r,p.r*.5,0,0,7);c.fill();c.restore()}
  else if(p.k==='glow'){const g=c.createRadialGradient(p.x,p.y,0,p.x,p.y,p.r);g.addColorStop(0,`rgba(${p.c},${.55*a})`);g.addColorStop(1,`rgba(${p.c},0)`);c.save();c.globalCompositeOperation='lighter';c.fillStyle=g;c.beginPath();c.arc(p.x,p.y,p.r,0,7);c.fill();c.restore()}}
 for(const s of ST.slashes){if(s.t<0)continue;const k=s.t/s.dur,head=easeOut(Math.min(1,k*1.6)),tail=easeOut(Math.max(0,k*1.6-.6));c.save();c.translate(s.x,s.y);c.rotate(s.ang);c.globalCompositeOperation='lighter';
  const x0=lerp(-s.len/2,s.len/2,tail),x1=lerp(-s.len/2,s.len/2,head);const g=c.createLinearGradient(x0,0,x1+.01,0);g.addColorStop(0,'rgba(255,255,255,0)');g.addColorStop(.6,s.c);g.addColorStop(1,'#ffffff');c.fillStyle=g;const w=4.6*(1-k*.6);
  c.beginPath();c.moveTo(x0,0);c.quadraticCurveTo((x0+x1)/2,-w,x1,0);c.quadraticCurveTo((x0+x1)/2,w*.35,x0,0);c.fill();c.restore()}
 for(const b of ST.bolts){const a=1-b.t/b.life;c.save();c.globalCompositeOperation='lighter';c.lineJoin='round';for(const [w,al] of [[5,.35],[2,.9]]){c.strokeStyle=`rgba(${b.c},${al*a})`;c.lineWidth=w;c.beginPath();b.pts.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.stroke()}c.restore()}}
function drawTextFx(c){
 const z=textZoom();
 for(const t of ST.texts){if(t.t<0||!seenTile(t.gx,t.gy))continue;const k=t.t/t.life,pop=t.kind==='dmg'?backOut(Math.min(1,t.t/.16)):easeOut(Math.min(1,t.t/.14)),sc=(t.kind==='dmg'?(t.big?1.4:1.05):1)*pop*z;c.save();c.translate(t.x,t.y);c.scale(sc,sc);c.globalAlpha=k>.72?1-(k-.72)/.28:1;
  if(t.kind==='stamp'){const q=lerp(2.1,1,easeOut(Math.min(1,t.t/.16)));c.rotate(-.06);c.scale(q,q)}
  c.font=t.kind==='dmg'?'900 12px "Noto Sans KR",sans-serif':t.kind==='stamp'?'900 12.5px "Noto Serif KR",serif':t.kind==='mor'?'800 7.8px "Noto Sans KR",sans-serif':'800 9px "Noto Sans KR",sans-serif';c.textAlign='center';c.lineJoin='round';c.lineWidth=t.kind==='dmg'||t.kind==='stamp'?3.2:2.4;c.strokeStyle='rgba(20,8,0,.9)';c.strokeText(t.txt,0,0);
  if(t.big&&t.kind==='dmg'){const g=c.createLinearGradient(0,-10,0,2);g.addColorStop(0,'#fff8d8');g.addColorStop(1,t.c);c.fillStyle=g}else c.fillStyle=t.c;c.fillText(t.txt,0,0);c.restore()}
 for(const s of ST.stamps){const k=s.t/s.life,inn=Math.min(1,s.t/.14),sc=lerp(2.4,1,easeOut(inn))*z;c.save();c.translate(s.x,s.y);c.rotate(-.07);c.scale(sc,sc);c.globalAlpha=k>.75?1-(k-.75)/.25:inn;
  c.font=`900 ${s.sz}px "Noto Serif KR",serif`;c.textAlign='center';c.lineJoin='round';c.lineWidth=3.4;c.strokeStyle='rgba(24,10,0,.92)';c.strokeText(s.txt,0,0);c.fillStyle=s.c;c.fillText(s.txt,0,0);c.restore()}}
/* ---- 그리기: 화면 전체 (화면 좌표) ---- */
function drawScreenFx(c){
 if(ST.dk>.01){c.fillStyle=`rgba(4,8,10,${ST.dk})`;c.fillRect(0,0,VW,VH)}
 if(ST.flash>0){c.fillStyle=ST.flashC;c.globalAlpha=ST.flash*.55;c.fillRect(0,0,VW,VH);c.globalAlpha=1}
 if(ST.banner)drawBanner(c,ST.banner);
 if(ST.cut)drawCut(c,ST.cut)}
function drawBanner(c,b){const k=b.t/b.life,inn=easeOut(Math.min(1,b.t/.2)),out=k>.75?(k-.75)/.25:0,h=Math.min(54,VH*.075),y=VH*.4;
 c.save();c.globalAlpha=1-out;const w=VW*inn;const g=c.createLinearGradient(0,0,VW,0);g.addColorStop(0,'rgba(8,10,9,0)');g.addColorStop(.18,'rgba(8,10,9,.88)');g.addColorStop(.82,'rgba(8,10,9,.88)');g.addColorStop(1,'rgba(8,10,9,0)');c.fillStyle=g;c.fillRect((VW-w)/2,y-h/2,w,h);
 c.fillStyle=b.c;c.fillRect((VW-w)/2,y-h/2,w,1.5);c.fillRect((VW-w)/2,y+h/2-1.5,w,1.5);
 c.font=`900 ${Math.round(h*.46)}px "Noto Serif KR",serif`;c.textAlign='center';c.textBaseline='middle';c.lineJoin='round';c.lineWidth=5;c.strokeStyle='rgba(0,0,0,.8)';const tx=VW/2+(1-inn)*90-out*50;c.strokeText(b.txt,tx,y+1);c.fillStyle=b.c;c.fillText(b.txt,tx,y+1);
 if(b.sub){c.font=`700 ${Math.round(h*.24)}px "Noto Sans KR",sans-serif`;c.fillStyle='#e9dfc6';c.lineWidth=3;c.strokeText(b.sub,tx,y+h*.86);c.fillText(b.sub,tx,y+h*.86)}
 c.restore()}
async function turnBanner(txt,c='#f3d98f',sub=''){if(!fxOn()||scene!=='battle')return;sfx('banner',0,200);ST.banner={t:0,txt,c,sub,life:.95};await vwait(760)}
// 필살기 컷인: 비스듬한 띠 안에 장수 원화와 필살기 이름. short 면 짧은 띠만 지나간다(같은 전투에서 다시 쓸 때)
function drawCut(c,q){
 const t=q.t,L=q.life,inn=easeOut(Math.min(1,t/(q.short?.14:.24))),out=t>L-.2?easeOut(Math.min(1,(t-(L-.2))/.2)):0;
 const bandH=q.short?Math.min(VH*.16,150):Math.min(VH*.34,Math.max(210,VW*.62)),y=(q.short?VH*.3:VH*.42)-bandH/2,sk=VW*.035;
 c.save();c.globalAlpha=1-out;
 if(!q.short){c.fillStyle=`rgba(3,5,6,${.5*inn})`;c.fillRect(0,0,VW,VH)}
 c.save();c.beginPath();c.moveTo(0,y+sk);c.lineTo(VW,y-sk);c.lineTo(VW,y+bandH-sk);c.lineTo(0,y+bandH+sk);c.closePath();c.clip();
 const g=c.createLinearGradient(0,0,VW,0);g.addColorStop(0,'#070807');g.addColorStop(.5,q.col);g.addColorStop(1,'#060706');c.fillStyle=g;c.globalAlpha*=inn;c.fillRect(0,y-sk-4,VW,bandH+2*sk+8);
 const art=q.art;
 if(art&&art.img&&art.img.naturalWidth){
  if(art.full){const s=bandH*1.5/art.img.naturalHeight,w=art.img.naturalWidth*s,h=art.img.naturalHeight*s,px=lerp(-w,Math.min(VW*.02,14),inn)+t*10;c.drawImage(art.img,px,y-h*.07,w,h);
   const fg=c.createLinearGradient(px+w*.55,0,px+w,0);fg.addColorStop(0,'rgba(0,0,0,0)');fg.addColorStop(1,q.col);c.fillStyle=fg;c.fillRect(px+w*.5,y-sk-4,w*.52,bandH+2*sk+8)}
  else{const s=bandH*1.2,px=lerp(-s,Math.min(VW*.04,30),inn)+t*10;c.drawImage(art.img,art.sx,art.sy,art.sw,art.sw,px,y-(s-bandH)/2,s,s);
   const fg=c.createLinearGradient(px+s*.55,0,px+s,0);fg.addColorStop(0,'rgba(0,0,0,0)');fg.addColorStop(1,q.col);c.fillStyle=fg;c.fillRect(px+s*.5,y-sk-4,s*.52,bandH+2*sk+8)}}
 c.globalCompositeOperation='lighter';c.strokeStyle='rgba(255,240,210,.2)';for(let i=0;i<22;i++){const yy=y+((i*37+t*900)%(bandH+20)),xx=((i*173-t*1900)%(VW+500)+VW+500)%(VW+500)-250;c.lineWidth=1+(i%3);c.beginPath();c.moveTo(xx,yy);c.lineTo(xx+140+i*8,yy-5);c.stroke()}
 c.restore();
 c.strokeStyle='rgba(233,198,107,.9)';c.lineWidth=2;c.beginPath();c.moveTo(0,y+sk);c.lineTo(VW,y-sk);c.moveTo(0,y+bandH+sk);c.lineTo(VW,y+bandH-sk);c.stroke();
 const tx=lerp(VW+160,VW*(art?.66:.5),easeOut(Math.min(1,t/.3)))-t*8,n=[...q.title].length,fs=Math.min(bandH*(q.short?.44:.26),VW*.56/Math.max(3,n));c.textAlign='center';c.textBaseline='middle';
 c.font=`700 ${Math.round(Math.max(11,fs*.36))}px "Noto Serif KR",serif`;c.lineJoin='round';c.lineWidth=3;c.strokeStyle='rgba(6,6,4,.85)';c.fillStyle='#f4e6c8';c.strokeText(q.name,tx,y+bandH/2-fs*.78);c.fillText(q.name,tx,y+bandH/2-fs*.78);
 const pop=t<.3?1:1+Math.max(0,.5-(t-.3)*5)*.22;c.save();c.translate(tx,y+bandH/2+fs*.16);c.scale(pop,pop);c.font=`900 ${Math.round(fs)}px "Noto Serif KR",serif`;c.lineWidth=fs*.13;c.strokeStyle='rgba(6,6,4,.9)';c.strokeText(q.title,0,0);const tg=c.createLinearGradient(0,-fs/2,0,fs/2);tg.addColorStop(0,'#fff6cf');tg.addColorStop(1,'#e2b54b');c.fillStyle=tg;c.fillText(q.title,0,0);c.restore();
 if(!q.short&&t>.25){c.font='600 11px "Noto Sans KR",sans-serif';c.fillStyle='rgba(244,236,217,.6)';c.fillText('화면을 누르면 건너뜁니다',VW/2,y+bandH+sk+16)}
 c.restore()}
// 시험용: 지금 연출 상태
expose({get stage(){return{t:ST.t,on:fxOn(),cut:!!ST.cut,cutShort:!!(ST.cut&&ST.cut.short),banner:ST.banner?ST.banner.txt:'',parts:ST.parts.length,arrows:ST.arrows.length,texts:ST.texts.map(t=>({txt:t.txt,x:t.gx,y:t.gy,kind:t.kind})),textBoxes:ST.texts.filter(t=>t.t>=0).map(t=>({...textBox(t),txt:t.txt})),grid:ST.grid,q:ST.q,ft:ST.ft,drawn:{...ST.drawn},camAuto:CAMFX.on,camSaved:!!CAMFX.saved,hitstop:ST.hitstop>0}}});
