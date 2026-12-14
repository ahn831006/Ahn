/* ---- 전투 움직임 rev4 (전투 화면 전면 개선 · docs/전투화면_개선.md) ----
   rev4: 효과음 연결(gfx/196-battle-sound.js). 화면에 보이는 움직임에만 소리를 낸다
   rev3: 필살기 효과 보강. 둘레를 치는 필살기(장비의 포효 등)는 범위 전체가 화면에 들어오게 카메라를 맞추고, 충격파·빛기둥·바위·문양·칼날의 호를 전장 위에 또렷하게 그린다
   규칙(rules/)은 여기의 함수를 불러 "보여 주기"만 맡긴다. 여기서는 병력·기력·사기·난수(rnd)를 건드리지 않는다.
   연출을 보여 주지 않을 때(연출 끔, 움직임 줄이기, 시뮬레이션, 보이지 않는 부대)에는 rev1 과 같은 시간만 기다린다. */
const now=()=>performance.now();
const reduceMotion=matchMedia('(prefers-reduced-motion: reduce)');
const effectsOn=()=>!B.skipCut&&!reduceMotion.matches;
// 떠오르는 글자. 숫자는 피해·회복, 아래 낱말은 도장처럼 크게, 나머지는 작은 말
const STAMP_WORDS=new Set(['퇴각','붕괴!','대장 격파!','연쇄!','성문 돌파!','복귀!']);
function floatText(x,y,t,c){fxText(x,y,t,c,/^[-+][\d,]/.test(t)?'dmg':STAMP_WORDS.has(t)?'stamp':'label',false)}
// 연출을 보여 줄 때는 연출 시계로 fxMs, 아니면 rev1 과 같이 ms 를 기다린다
const stagePause=(ms,fxMs=ms)=>fxOn()?vwait(fxMs):ms>0?sleep(ms):Promise.resolve();
const tileP=(x,y)=>iso(x,y,T(x,y).h);
const shownUnit=u=>fxOn()&&unitVisible(u);
/* ---- 카메라 ---- */
// Quarter-view depth is x+y. Keep more of the screen free in front of the player.
const defending=()=>B.cfg.kind==='defense';
const camHome=()=>portrait()?clamp(VW/270,1.15,1.8):clamp(Math.min(VW,VH)/240,1.25,2.1);
// 세로 화면에서 전장으로 쓰는 구역(위 막대와 아래 명령 창 사이)
function fieldBox(){if(!portrait())return{top:56,bot:VH-96};return{top:$('#top').getBoundingClientRect().bottom,bot:$('#orders').getBoundingClientRect().top}}
// 전장 좌표 (wx,wy) 를 전장 구역 한가운데에 두는 카메라 위치
function camAim(wx,wy,z){const f=fieldBox();return[wx,wy+(VH/2-(f.top+f.bot)/2)/z]}
function frameArmy(resetZoom=false){
 const u=B.selU||B.units.find(v=>v.side==='p'&&!v.dead&&!v.acted)||B.units.find(v=>v.side==='p'&&!v.dead);
 if(!u)return;
 if(resetZoom)camB.z=camHome();
 centerOn(u.x,u.y);
}
function centerAt(x,y){
 const [px,py]=iso(x,y,T(x,y).h);let cy=py-32;
 if(portrait()){
  const f=fieldBox(),room=f.bot-f.top;
  const line=defending()?Math.max(f.top+115,f.top+room*.32):f.top+room*.7;
  cy=py+(VH/2-line)/camB.z;
 }
 return[px,cy]}
// 바로 옮긴다(배치·화면 회전·사람이 고른 부대)
function centerOn(x,y){const [cx,cy]=centerAt(x,y);camB.x=cx;camB.y=cy;clampCam()}
// 부드럽게 옮긴다(상대 차례의 움직임을 따라갈 때)
function panTo(x,y){const [px,py]=tileP(x,y),[cx,cy]=camAim(px,py-14,camB.z);camGo(cx,cy,camB.z)}
const panWait=()=>fxOn()&&CAMFX.on?vwait(240):Promise.resolve();
function onScreen(x,y){const s=iso(x,y,0);const px=(s[0]-camB.x)*camB.z+VW/2,py=(s[1]-camB.y)*camB.z+VH/2;if(portrait()){const f=fieldBox();return px>38&&px<VW-38&&py>f.top+98&&py<f.bot-22}
 return px>80&&px<VW-80&&py>90&&py<VH-120}
// 움직이는 부대가 전장 구역 가장자리로 나가려 하면 카메라가 따라간다
function followCam(x,y){
 if(!fxOn())return;const [px,py]=iso(x,y,0),f=fieldBox(),sx=(px-camB.x)*camB.z+VW/2,sy=(py-camB.y)*camB.z+VH/2;
 if(sx<64||sx>VW-64||sy<f.top+112||sy>f.bot-40){const [cx,cy]=camAim(px,py-12,camB.z);camGo(cx,cy,camB.z)}}
/* ---- 이동: 병종마다 빠르기가 다르고, 칸과 칸 사이를 끊지 않고 달린다 ---- */
const STEP_MS={cav:102,inf:166,arc:158,str:180,heal:180};
async function moveAnim(u,path){
 if(path.length)BEV.emit('move',{unit:uref(u),from:[u.x,u.y],to:path[path.length-1],path:path.map(p=>[p[0],p[1]])});
 const n=path.length;let i=0,dustT=0,r=null;
 for(const [x,y] of path){
  const sx=u.fx,sy=u.fy;setFace(u,x-u.x,y-u.y);
  if(unitVisible(u)&&fxOn()){
   const mounted=u.cls==='cav',ms=(STEP_MS[u.cls]||170)*(tcost(u,x,y)>1?1.3:1)*(n===1?1.3:1);
   r=rigOf(u);r.state='run';followCam(x,y);
   const ease=n===1?easeIO:i===0?(t=>Math.pow(t,1.5)):i===n-1?(t=>1-Math.pow(1-t,1.5)):(t=>t);
   await tween(ms,k=>{u.fx=sx+(x-sx)*k;u.fy=sy+(y-sy)*k;
    sfx(mounted?'hoof':'step',0,mounted?92:165);
    if(ST.t-dustT>(mounted?48:115)){dustT=ST.t;const [px,py]=unitPoint(u);fxDust(px-r.F[0]*.3,py-r.F[1]*.3,mounted?2:1,mounted?1.25:.7)}},ease);
  }
  u.fx=u.x=x;u.fy=u.y=y;i++;
  if(u.side!=='e')computeVision();
 }
 if(r)r.state='idle';
}
/* ---- 일반 공격: 접근 → 타격. 이 함수는 "맞는 순간"에 돌아가고, 규칙이 피해를 넣으면 hitFx 가 피격을 보여 준다.
   제자리로 돌아가는 것은 settle 이 맡는다(공격과 반격이 모두 끝난 뒤). ---- */
async function lunge(a,tx,ty,hit=0,look=null){
 if(!fxOn()||!unitVisible(a)||!B.vis[ty*B.N+tx])return;
 const target=unitAt(tx,ty);
 if(target&&!unitVisible(target))return;
 const ra=rigOf(a),rt=target?rigOf(target):null,from=unitPoint(a),to=tileP(tx,ty);
 const ranged=['arc','str','heal'].includes(a.cls),mounted=a.cls==='cav',dx=tx-a.x,dy=ty-a.y;
 const ang=Math.atan2(to[1]-from[1],to[0]-from[0]),col=look?`rgb(${look.c1})`:'#fff1c9';
 camSave();camFocus(a.x,a.y,tx,ty,1.1);focusOn(a,target);
 if(ranged){
  ra.atkT=.5;await vwait(130);
  volley(a,ra,from,target&&target.ox?unitPoint(target):to);sfx(a.cls==='arc'?'arrow':a.cls==='heal'?'heal':'orb');
  await vwait(a.cls==='arc'?340:300);
 }else{
  const close=Math.hypot(a.ox,a.oy)>.2||(target&&Math.hypot(target.ox,target.oy)>.2); // 이미 맞붙어 있다(반격·연속 공격)
  if(!close){
   const reach=mounted?.6:.52;let dustT=0;
   ra.state='run';
   await tween(120,k=>{a.ox=-dx*.13*k;a.oy=-dy*.13*k},easeOut);               // 한 발 물렀다가
   await tween(mounted?165:205,k=>{const q=lerp(-.13,reach,k);a.ox=dx*q;a.oy=dy*q; // 달려든다
    sfx(mounted?'hoof':'step',0,mounted?70:110);
    if(ST.t-dustT>45){dustT=ST.t;const [px,py]=unitPoint(a);fxDust(px,py,mounted?2:1,1.2)}},easeIn);
   ra.state='idle';
  }else{
   const bx=a.ox,by=a.oy,n=Math.hypot(dx,dy)||1;
   await tween(95,k=>{a.ox=bx-dx/n*.12*k;a.oy=by-dy/n*.12*k},easeOut);
   await tween(85,k=>{const q=lerp(-.12,.07,k);a.ox=bx+dx/n*q;a.oy=by+dy/n*q},easeIn);
  }
  ra.atkT=.36;if(rt)rt.atkT=Math.max(rt.atkT,.3);sfx(look?'thrust':'slash',0,0); // 양쪽 병사가 맞붙는다
  const [hx,hy]=[lerp(from[0],to[0],.82),lerp(from[1],to[1],.82)-17];
  fxSlash(hx,hy,ang+[-.75,.62,-1.25][hit%3],mounted?58:50,col,.22);
  if(mounted)fxSlash(hx,hy+4,ang+.2,40,'#ffffff',.18,.04);
  fxSparks(hx,hy,7,ang,'#ffe9a8');
  if(look){const q=unitPoint(a);fxGhost(ra.art.mv,q[0]-dx*9,q[1]-dy*4.5,ra.art.h,ra.face>0,.26);fxStreaks(hx,hy,10,6,42,look.c1,.28);fxSlash(hx,hy,ang+[.9,-.8,1.4][hit%3],46,'#ffffff',.2,.05);fxWave(to[0],to[1],26,look.c1,.3,0,12)}
 }
 if(a.cls!=='heal')B.fx.push({k:'impact',t0:now(),dur:900});                    // 타격 표지(시험·기록용)
}
// 화살·기탄·치유의 기운을 날린다. 궁병은 남은 병사 수만큼 쏜다
function volley(a,ra,from,to){
 if(a.cls==='arc'){const sh=liveSol(ra);const n=Math.max(3,sh.length+1);
  for(let i=0;i<n;i++){const m=sh[i%Math.max(1,sh.length)],sx=m?m.x:from[0],sy=m?m.y:from[1];fxArrow(sx,sy-17,to[0]+rr(-13,13),to[1]+rr(-7,6)-8,rr(24,36),rr(.27,.34),i*.022)}
 }else{const kind=a.cls==='heal'?'mote':'orb';for(let i=0;i<(a.cls==='heal'?4:3);i++)fxArrow(from[0],from[1]-30,to[0]+rr(-7,7),to[1]-14+rr(-5,5),rr(10,22),rr(.24,.3),i*.045,kind);
  fxGlow(from[0],from[1]-30,18,a.cls==='heal'?'150,255,190':'170,240,255',.3)}}
// 맞붙었던 부대들이 제자리로 돌아가고, 카메라도 원래 시점으로 돌아간다
async function settle(...us){
 const back=us.filter(u=>u&&(u.ox||u.oy));
 if(back.length&&fxOn()){const s=back.map(u=>[u,u.ox,u.oy]);await vwait(150);
  await tween(240,k=>{for(const [u,ox,oy] of s){u.ox=ox*(1-k);u.oy=oy*(1-k)}},easeIO)}
 for(const u of us)if(u){u.ox=0;u.oy=0;const r=RIGS.get(u);if(r)r.lookAt=null}
 focusOff();camRestore();
}
// 피해를 입는 순간(규칙의 hurt 가 부른다): 번쩍임, 밀려남, 불꽃, 타격 멈춤, 화면 흔들림. 병사가 쓰러지는 것은 부대 그림이 병력에 맞춰 스스로 한다
function hitFx(d,n,src,seen){
 if(SIM.fast)return;
 const r=rigOf(d),big=n>=d.max*.2||d.troops<=0,p=unitPoint(d);let dir=[0,-1];
 if(src){const q=unitPoint(src),l=Math.hypot(p[0]-q[0],p[1]-q[1])||1;dir=[(p[0]-q[0])/l,(p[1]-q[1])/l]}
 r.big=big;r.dir=dir;ST.bigAt=big&&seen?d.x+','+d.y:'';
 if(seen)sfx(d.troops<=0?'fall':'hit',big,40);
 if(!seen||!fxOn())return;
 r.flash=1;r.kx+=dir[0]*(big?10:5.5);r.ky+=dir[1]*(big?10:5.5);
 fxSparks(p[0],p[1]-17,big?16:8,Math.atan2(dir[1],dir[0]),'#ffe9a8');fxDust(p[0],p[1],big?6:3,1.1);
 fxRing(p[0],p[1],big?42:27,'#fff3c4',big?3:2,.32);
 hitStop(big?92:52);shake(big?.4:.2);if(big)punch(.022);
}
// 치유
function healFx(x,y,c='150,255,190'){if(seenTile(x,y))sfx('heal',0,120);if(!fxOn()||!seenTile(x,y))return;const [px,py]=tileP(x,y);fxRing(px,py,30,`rgb(${c})`,2.5,.6);fxGlow(px,py-18,34,c,.7);fxPillar(px,py,110,24,c,.85);fxWave(px,py,34,c,.6,.1,16);fxLeaf(px,py-6,9,`rgb(${c})`);for(let i=0;i<5;i++)fxArrow(px+rr(-16,16),py-2,px+rr(-10,10),py-46,2,rr(.5,.8),i*.06,'mote')}
// 성문이 맞았을 때, 부서졌을 때
function gateFx(g,broken){
 if(!B.vis[g.y*B.N+g.x])return;sfx('gate',broken,0);
 if(!fxOn())return;const [gx,gy]=iso(g.x,g.y,2),x=gx+(g.x===8?8:-8),y=gy+22;
 fxDebris(x,y,broken?22:8,['#8a6b3e','#5a4226','#b08a52']);fxDust(x,y+8,broken?14:5,1.4);fxSparks(x,y,broken?14:7,-1.57,'#ffd9a0',2.4);fxCrack(x,y+12,rr(-.4,.4),18);
 hitStop(broken?110:60);shake(broken?.6:.3);
 if(broken){fxRing(x,y+10,70,'#ffe2a8',4,.6);flash(.32,'#fff2d0');fxSmoke(x,y,4)}}
// 방어탑 사격
function towerFx(g,tg){if(!fxOn()||!unitVisible(tg)||!B.vis[g.y*B.N+g.x])return;sfx('arrow');const [gx,gy]=iso(g.x,g.y,2),p=unitPoint(tg);for(let i=0;i<6;i++)fxArrow(gx+rr(-8,8),gy-26,p[0]+rr(-12,12),p[1]-8+rr(-6,6),rr(16,26),rr(.2,.27),i*.03);fxGlow(gx,gy-26,16,'255,230,160',.25)}
/* ---- 필살기 ---- */
// 장수마다의 필살기 모습. fx: 효과 종류, c1·c2: 빛깔(r,g,b), col: 컷인 띠 색. 없는 장수는 유형과 병종으로 정한다
const SKILL_LOOK={
 guanyu:{fx:'dragon',c1:'40,170,110',c2:'190,255,220',col:'#1c5e42'},machao:{fx:'charge',c1:'210,225,240',c2:'255,255,255',col:'#4d5866'},
 sunce:{fx:'charge',c1:'255,120,60',c2:'255,225,160',col:'#8a3a22'},yuanshao:{fx:'charge',c1:'230,190,80',c2:'255,240,190',col:'#6e5a1f'},
 huangzhong:{fx:'arrow',c1:'255,190,80',c2:'255,245,200',col:'#73561c'},xiahouyuan:{fx:'arrow',c1:'120,185,255',c2:'230,245,255',col:'#2b4a75'},
 zhangfei:{fx:'roar',c1:'255,190,90',col:'#553619'},xuchu:{fx:'roar',c1:'255,140,60',col:'#653712'},
 liubei:{fx:'aura',c1:'255,225,140',col:'#62531e'},sunquan:{fx:'aura',c1:'120,225,205',col:'#1c544c'},
 lubu:{fx:'whirl',c1:'255,90,70',col:'#651a1a'},dianwei:{fx:'whirl',c1:'215,222,235',col:'#40464f'},huanggai:{fx:'whirl',c1:'255,150,60',col:'#653112',ember:1},
 caocao:{fx:'quake',c1:'190,150,255',col:'#372862'},dongzhuo:{fx:'quake',c1:'255,100,80',col:'#511616'},
 guojia:{fx:'seal',c1:'140,200,255',col:'#223d66'},diaochan:{fx:'seal',c1:'255,170,210',col:'#652848',petal:1},
 zhaoyun:{c1:'190,225,255',col:'#2b4a75'},ganning:{c1:'150,170,255',col:'#20244c'},xiahoudun:{c1:'255,210,150',col:'#51371a'},zhangliao:{c1:'200,220,255',col:'#283c62'},
 zhuge:{fx:'fire',wind:1,col:'#37305f'},zhouyu:{fx:'fire',col:'#662216'},pangtong:{fx:'fire',col:'#5a3a16'},simayi:{fx:'fire',col:'#3a2a52'},luxun:{fx:'fire',col:'#66301a'},xiaoqiao:{fx:'fire',col:'#662848'},zhangjiao:{fx:'fire',col:'#5e5216'},
 lubu_mage:{fx:'storm',c1:'190,150,255',col:'#372062'},
 huatuo:{fx:'heal',c1:'150,255,190',col:'#1c5440'},daqiao:{fx:'heal',c1:'255,190,220',col:'#652848'}};
const SKILL_ART={guanyu:'asset:skill-guanyu.webp',liubei:'asset:skill-liubei.webp',lubu:'asset:skill-lubu.webp',lubu_mage:'asset:skill-lubu_mage.webp',zhangfei:'asset:skill-zhangfei.webp',zhaoyun:'asset:skill-zhaoyun.webp',zhuge:'asset:skill-zhuge.webp'};
const skillImgs={};
for(const k in SKILL_ART){skillImgs[k]=new Image();skillImgs[k].src=SKILL_ART[k]}
const artKey=u=>u.key?(R[u.key]?.variant||pkOf(u.key)):u.boss?'zhangjiao':null;
function skillLook(u){
 const sk=u.sk,own=SKILL_LOOK[artKey(u)]||{};
 const fx=own.fx||(sk.type==='line'?(u.cls==='arc'?'arrow':'charge'):sk.type==='self'?(sk.stun?'roar':sk.r>1?'quake':'whirl'):sk.type==='area'?(sk.burn?'fire':'storm'):sk.type==='revive'?'heal':sk.type==='bolt'?'bolt':'thrust');
 return{c1:'255,225,150',c2:'255,250,225',col:'#5a4a22',...own,fx}}
// 컷인에 쓸 그림: 필살기 원화가 있으면 그것, 없으면 얼굴 그림, 그것도 없으면 전장 그림
function cutArt(u){
 const k=artKey(u),img=skillImgs[k];if(img&&img.naturalWidth)return{img,full:true};
 const pk=portraitKey(u),i=FACE[pk];
 if(Number.isInteger(i)){const big=i>=8,j=big?i-8:i,f=faceImages[+big],n=big?5:4,l=f.naturalWidth/n;if(l)return{img:f,sx:(j%n)*l,sy:Math.floor(j/n)*l,sw:l}}
 const a=heroArt(u).st;return{img:a.img,sx:a.sx,sy:a.sy,sw:a.sw}}
// 컷인: 처음에는 길게, 같은 전투에서 다시 쓰면 짧게. 화면을 누르면 건너뛴다
async function skillIntro(u){
 if(!shownUnit(u))return null;
 const look=skillLook(u),short=ST.cutSeen.has(u.id),[x,y]=unitPoint(u);ST.cutSeen.add(u.id);
 camSave();const fit=u.sk.type==='self'?Math.min(camB.z,VW/((2*u.sk.r+1)*64*.95)):0; // 둘레를 치는 필살기: 화면을 당기지 않는다. 범위가 화면보다 넓을 때만 그만큼 물린다
 const z=fit||clamp(Math.max(camB.z,camHome())*1.12,camB.z,2.3),[cx,cy]=camAim(x,y-(fit?4:20),z);camGo(cx,cy,z);
 focusOn(u);fxRing(x,y,36,`rgb(${look.c1})`,3,.55);fxRing(x,y,52,`rgb(${look.c1})`,2,.7,.12);fxGlow(x,y-20,46,look.c1,.6);rigOf(u).atkT=.5;
 ST.cut={t:0,life:short?.66:1.28,short,name:u.name,title:u.sk.name,col:look.col,art:cutArt(u)};sfx('cut',0,0);
 await vwait(short?560:1140,'cut');
 return look}
function skipCutNow(){if(!ST.cut)return false;ST.cut=null;ST.waiters.filter(w=>w.tag==='cut').forEach(w=>w.r());return true}
async function skillOutro(u){
 if(fxOn()){await vwait(430);ST.dark=0;await settle(u)}else{ST.dark=0;await sleep(500);await settle(u)}}
// 자기 둘레를 치는 필살기 (포효·회전 베기·지진·기세·봉쇄). 효과는 실제 범위 칸 위에 그린다
async function castSelf(u,look,tiles){
 if(!look){await sleep(250);return}
 const [x,y]=unitPoint(u),rad=(u.sk.r+.55)*34,col=`rgb(${look.c1})`,r=rigOf(u);r.atkT=.8;
 const seen=tiles.filter(([a,b])=>seenTile(a,b)),foes=seen.filter(([a,b])=>{const o=unitAt(a,b);return o&&foe(o,u)&&unitVisible(o)});focusOn(...foes.map(([a,b])=>unitAt(a,b)));
 const far=([a,b])=>Math.hypot(a-u.x,b-u.y);sfx(SFX[look.fx]?look.fx:'aura',0,0);
 if(look.fx==='roar'){
  fxGlow(x,y-22,46,look.c1,.5);fxStreaks(x,y-22,26,rad*.25,rad*1.35,look.c1,.46);
  for(let i=0;i<3;i++){fxWave(x,y,rad*(1+i*.15),look.c1,.58,i*.1,32-i*6);fxRing(x,y,rad*(1+i*.15),col,3,.58,i*.1)}
  for(let i=0;i<10;i++)fxCrack(x,y,i/10*6.283+rr(-.2,.2),rad*.85);
  for(let i=0;i<14;i++){const a=i/14*6.283;fxDust(x+Math.cos(a)*rad*.55,y+Math.sin(a)*rad*.28,2,1.8)}
  for(const t of foes){const q=tileP(...t);fxWave(q[0],q[1],28,'255,255,255',.32,.1+far(t)*.06,12);fxDebris(q[0],q[1],4)}
  shake(.45)} // 화면 전체 번쩍임·확대는 쓰지 않는다(전장의 충격파로 보여 준다)
 else if(look.fx==='whirl'){
  fxArc(x,y-15,rad*.82,0,1.4,look.c1,.48);fxArc(x,y-15,rad*.82,3.1416,1.4,look.c1,.48);fxArc(x,y-15,rad*.5,1.57,-1.2,'255,255,255',.4,.05);
  fxWave(x,y,rad*1.08,look.c1,.46,.14,20);fxSparks(x,y-16,24,0,'#fff0c0',3.2);
  for(const t of foes){const q=tileP(...t),a=Math.atan2(q[1]-y,q[0]-x);fxSlash(q[0],q[1]-16,a+1.2,52,col,.24,.1);fxSlash(q[0],q[1]-16,a-1.2,44,'#ffffff',.2,.17)}
  if(look.ember)for(const t of seen){const q=tileP(...t);fxFlame(q[0],q[1],5,1.1);fxEmber(q[0],q[1],3)}
  shake(.46)}
 else if(look.fx==='quake'){
  for(let i=0;i<13;i++)fxCrack(x,y,i/13*6.283+rr(-.2,.2),rad*.9);
  fxWave(x,y,rad*1.1,look.c1,.62,0,36);fxRing(x,y,rad,col,5,.55);
  for(const t of seen){const q=tileP(...t),d=far(t)*.07;for(let i=0;i<3;i++)fxSpike(q[0],q[1],30,d+i*.03);fxDust(q[0],q[1],2,1.3)}
  for(const t of foes){const q=tileP(...t);fxDebris(q[0],q[1],6)}
  shake(.55)}
 else if(look.fx==='seal'){
  fxRune(x,y,rad,look.c1,1.15);fxWave(x,y,rad,look.c1,.7,0,18);
  for(const t of foes){const q=tileP(...t);fxRune(q[0],q[1],23,look.c1,.95,.1);fxPillar(q[0],q[1],72,14,look.c1,.5,.14);fxBolt(q[0],q[1],look.c1,80)}
  if(look.petal)for(const t of seen){const q=tileP(...t);fxLeaf(q[0],q[1]-10,4,'#ffc2dc')}
  shake(.28)}
 else{
  fxPillar(x,y,150,34,look.c1,.85);fxWave(x,y,rad,look.c1,.7,.1,26);fxWave(x,y,rad*.7,'255,255,255',.55,.2,14);fxLeaf(x,y-10,14,col);
  for(const t of foes){const q=tileP(...t);fxPillar(q[0],q[1],80,16,look.c1,.5,.16+far(t)*.04);fxGlow(q[0],q[1]-14,22,look.c1,.4)}
  shake(.28)}
 await vwait(270)}
// 한 줄을 꿰뚫는 필살기 (용·돌파·화살)
async function castLine(u,look,tiles){
 const seen=tiles.filter(([a,b])=>seenTile(a,b));
 if(!look||!seen.length){await sleep(420);return}
 const [x,y]=unitPoint(u),pts=[[x,y-17],...seen.map(([a,b])=>{const p=tileP(a,b);return[p[0],p[1]-17]})],r=rigOf(u);r.atkT=.6;
 r.lookAt=[Math.sign(seen[0][0]-u.x),Math.sign(seen[0][1]-u.y)]; // 그림만 그쪽을 본다. 규칙의 방향(u.fdx)은 건드리지 않는다
 const seg=pts.slice(1).map((p,i)=>Math.hypot(p[0]-pts[i][0],p[1]-pts[i][1])),len=seg.reduce((a,b)=>a+b,0)||1;
 const at=k=>{let d=k*len;for(let i=0;i<seg.length;i++){if(d<=seg[i]||i===seg.length-1){const q=seg[i]?Math.min(1,d/seg[i]):1;return[lerp(pts[i][0],pts[i+1][0],q),lerp(pts[i][1],pts[i+1][1],q)]}d-=seg[i]}return pts[pts.length-1]};
 const rb={pts:[pts[0]],c1:look.c1,c2:look.c2||'255,255,255',t:0,hold:.5,life:.95,w:look.fx==='arrow'?.45:look.fx==='charge'?.8:1.15,wob:look.fx==='dragon'?4.2:0,head:look.fx==='dragon'};ST.ribbons.push(rb);
 const rb2=look.fx==='dragon'?{...rb,w:.5,wob:-6.5,head:false,c1:look.c2||look.c1}:null;if(rb2)ST.ribbons.push(rb2); // 용의 두 번째 가닥(같은 길을 반대로 감는다)
 sfx(look.fx==='dragon'?'dragon':look.fx==='arrow'?'arrowBig':'charge',0,0);
 if(look.fx!=='charge'){fxStreaks(x,y-17,14,8,44,look.c1,.32);fxWave(x,y,30,look.c1,.35,0,14)}
 let gT=0;
 const ang=Math.atan2(pts[pts.length-1][1]-pts[0][1],pts[pts.length-1][0]-pts[0][0]),last=seen[seen.length-1];let hitI=0;
 camFocus(u.x,u.y,last[0],last[1],1);focusOn(...seen.map(([a,b])=>unitAt(a,b)).filter(o=>o&&unitVisible(o)));
 if(look.fx==='charge')r.state='run';
 await tween(look.fx==='arrow'?210:look.fx==='charge'?300:420,k=>{const p=at(k);rb.pts.push(p);rb.t=Math.min(rb.t,.1);if(rb2)rb2.t=rb.t;
  if(look.fx==='charge'){u.ox=(last[0]-u.x)*k;u.oy=(last[1]-u.y)*k;fxDust(p[0],p[1]+17,1,1.5);if(ST.t-gT>38){gT=ST.t;fxGhost(r.art.mv,p[0],p[1]+17,r.art.h,r.face>0,.3)}}
  else if(look.fx==='dragon'){fxSparks(p[0],p[1],2,ang+3.14,`rgb(${look.c2})`,1.6);if(ST.t-gT>30){gT=ST.t;fxLeaf(p[0],p[1],1,`rgb(${look.c2})`);fxGlow(p[0],p[1],16,look.c1,.25)}}
  while(hitI<seen.length&&k>=(hitI+.8)/seen.length){const q=pts[hitI+1];fxSlash(q[0],q[1],ang+(hitI%2?.7:-.7),look.fx==='arrow'?30:52,`rgb(${look.c2||look.c1})`,.24);fxWave(q[0],q[1]+17,28,look.c1,.34,0,13);hitI++}},look.fx==='charge'?easeIn:t=>t);
 const e=pts[pts.length-1];fxWave(e[0],e[1]+17,50,look.c1,.48,0,24);fxStreaks(e[0],e[1],16,10,58,look.c2||look.c1,.36);fxSparks(e[0],e[1],14,ang,`rgb(${look.c2||look.c1})`,1.2);
 r.state='idle';shake(.45)}
// 한 구역에 떨어지는 필살기 (화공·벼락)
async function castArea(u,look,tiles,tx,ty){
 const seen=tiles.filter(([a,b])=>seenTile(a,b));
 if(!fxOn()||!seen.length){await sleep(300);return}
 const lk=look||skillLook(u),c=tileP(tx,ty);if(look)rigOf(u).atkT=.7;focusOn(...seen.map(([a,b])=>unitAt(a,b)).filter(o=>o&&unitVisible(o)));
 const [cx,cy]=camAim(c[0],c[1]-10,camB.z);camSave();camGo(cx,cy,camB.z);await vwait(150);sfx(lk.fx==='storm'?'thunder':'fire',0,0);
 if(lk.fx==='storm'){ST.dark=.45;seen.forEach(([a,b],i)=>{const p=tileP(a,b);setTimeout(()=>{if(fxOn()){fxBolt(p[0],p[1],lk.c1,170);fxWave(p[0],p[1],30,lk.c1,.34,0,14);fxPillar(p[0],p[1],120,9,'235,225,255',.28)}},i*38)});await vwait(210);fxWave(c[0],c[1],(u.sk.r+.9)*36,lk.c1,.5,0,26);flash(.4,'#e8dcff');shake(.55)}
 else{if(lk.wind)for(let i=0;i<10;i++)fxArrow(c[0]+140+rr(-30,30),c[1]-70+rr(-60,60),c[0]-60+rr(-40,40),c[1]+rr(-40,40),4,rr(.3,.45),i*.02,'orb','#ffd9a0');
  seen.forEach(([a,b],i)=>{const p=tileP(a,b);fxArrow(p[0]+70+rr(-10,10),p[1]-150,p[0],p[1]+10,6,.24,i*.022,'orb')});
  await vwait(250);
  seen.forEach(([a,b],i)=>{const p=tileP(a,b);fxFlame(p[0],p[1],8,1.3);fxEmber(p[0],p[1],5);fxGlow(p[0],p[1]-10,34,'255,170,70',.5);fxSmoke(p[0],p[1],1);fxPillar(p[0],p[1],70+rr(0,26),22,'255,140,50',.6,rr(0,.12))});
  fxWave(c[0],c[1],(u.sk.r+.9)*36,'255,170,80',.55,0,30);fxStreaks(c[0],c[1]-8,18,12,(u.sk.r+.8)*34,'255,200,120',.4);flash(.28,'#ffb060');shake(.5)}
 await vwait(60)}
// 낙뢰 (토벌전 장각)
function boltFx(o){if(unitVisible(o))sfx('thunder',0,100);if(!fxOn()||!unitVisible(o))return;const p=unitPoint(o);fxBolt(p[0],p[1],'255,240,150',190);fxWave(p[0],p[1],34,'255,240,150',.36,0,16);fxPillar(p[0],p[1],130,9,'255,250,210',.26);flash(.3,'#fff6c8');shake(.35)}
// 시험·촬영용
expose({centerOn,panTo,doSkill:(u,x,y)=>doSkill(u,x,y),settle,skillLook,get labelBoxes(){return plates.map(p=>({id:p.u.id,x:p.x-p.w/2,y:p.top,w:p.w,h:p.h}))},
 rigInfo:u=>{const r=rigOf(u),L=liveSol(r);return{n:r.n,live:L.length,shown:!!r.shown,state:r.state,alpha:r.alpha,kind:r.kind,sq:r.sq??1,crowd:r.crowd||0,art:r.shownArt||null,
  spread:L.reduce((m,q)=>Math.max(m,Math.abs(q.x-r.ax)/32+Math.abs(q.y-r.ay)/16),0)}},
 setDirSheet,dirOf});
