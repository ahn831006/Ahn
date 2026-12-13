/* ---- 사기와 붕괴 rev1 · docs/전투전술_설계.md ----
   부대마다 사기 u.mor (0~100). 사기에 따라 공격·방어가 달라지고, 낮으면 병력이 이탈하며, 0 이 되면 붕괴해 전장을 떠난다.
   연쇄 붕괴 제한: (1) 한 부대가 한 라운드에 잃는 사기에 상한, (2) 아군이 무너져서 잃는 사기는 softFloor 아래로 내려가지 않는다. */
const MORALE={on:true,start:70,
 high:80,low:50,shaken:30,                 // 구간 경계
 mulHigh:1.1,mulLow:.9,mulShaken:.8,       // 공격·방어 배율 (high 이상 / low 미만 / shaken 미만)
 kill:10,killNear:4,allyLost:8,leaderLost:20,near:4, // 격파했을 때, 그 주변 아군, 아군을 잃었을 때, 대장을 잃었을 때, '주변' 거리
 rear:8,flank:3,surprise:6,bigHit:6,bigHitRate:.25,surround:6,surroundN:3,lowFood:15,
 rallyDefend:6,rallyLeader:4,leaderRange:2,calm:2,calmRange:3, // 재정비: 방어 명령, 대장 곁, 적이 멀 때
 desertRate:.04,fledRate:.5,               // 동요 중 라운드마다 이탈하는 병력 비율, 붕괴한 부대에서 살아 돌아오는 비율
 roundCap:35,softFloor:15};
const morOf=u=>u.mor??MORALE.start;
const morMul=u=>{if(!MORALE.on)return 1;const m=morOf(u);const x=m>=MORALE.high?MORALE.mulHigh:m<MORALE.shaken?MORALE.mulShaken:m<MORALE.low?MORALE.mulLow:1;return x<1&&u.tr?.firm?1:x}; // 특성 불굴
const morState=u=>{const m=morOf(u);return m>=MORALE.high?'고양':m<MORALE.shaken?'동요':m<MORALE.low?'저하':'보통'};
const sideOf=u=>u.side==='e'?'e':'p'; // 동맹은 아군 편
const alliesOf=(u,range)=>B.units.filter(o=>!o.dead&&o!==u&&sideOf(o)===sideOf(u)&&(range==null||man(o.x,o.y,u.x,u.y)<=range));
const leaderOf=side=>B.units.find(u=>u.id===(B.leader||{})[side]);
// 사기를 바꾼다. opt.soft: 아군 때문에 잃는 사기(바닥 제한) · opt.rally: 재정비로 얻는 사기
function addMor(u,d,why,opt={}){
 if(!MORALE.on||!u||u.dead||!d)return 0;const before=morOf(u);let nv=before+d;
 if(d<0&&u.tr?.disc)d*=1-u.tr.disc; // 특성 군기
 if(d<0){const room=MORALE.roundCap-(u.morDrop||0);if(room<=0)return 0;d=Math.max(d,-room);nv=before+d;if(opt.soft)nv=Math.max(nv,Math.min(before,MORALE.softFloor));u.morDrop=(u.morDrop||0)+(before-nv)}
 nv=clamp(Math.round(nv),0,100);if(nv===before)return 0;u.mor=nv;const delta=nv-before;
 BEV.emit(opt.rally?'rally':'morale',{unit:uref(u),delta,value:nv,why,state:morState(u)});
 if(Math.abs(delta)>=6&&unitVisible(u))floatText(u.x,u.y,`사기 ${delta>0?'+':''}${delta}`,delta>0?'#9fe0ff':'#ffb27a',-46);
 if(nv<=0)routUnit(u,why);return delta}
// 부대 하나를 잃었을 때(퇴각·붕괴) 양쪽 사기에 미치는 영향
function onUnitLost(d,src){
 if(!MORALE.on)return;
 if(src&&!src.dead){addMor(src,MORALE.kill,'적 격파');alliesOf(src,MORALE.near).forEach(o=>addMor(o,MORALE.killNear+(src.tr?.inspire||0),'아군의 격파'))}
 alliesOf(d,MORALE.near).forEach(o=>addMor(o,-MORALE.allyLost,'아군 격파',{soft:true}));
 if(B.leader&&d.id===B.leader[sideOf(d)]){BEV.emit('leader:down',{side:sideOf(d),unit:uref(d),by:uref(src)});if(unitVisible(d))floatText(d.x,d.y,'대장 격파!','#ffd76a',-64);
  alliesOf(d).forEach(o=>addMor(o,-MORALE.leaderLost,'대장 패배',{soft:true}))}}
// 사기가 0 이 된 부대는 전장을 떠난다. 남은 병력의 일부는 살아 돌아온다. 장수는 다치지 않는다.
function routUnit(u,why){
 if(u.dead)return;u.dead=true;u.routed=true;B.fled=B.fled||{p:0,e:0};B.fled[sideOf(u)]+=Math.round(u.troops*MORALE.fledRate);
 floatText(u.x,u.y,'붕괴!','#ff8a5c',-30);BEV.emit('rout',{unit:uref(u),why,fled:Math.round(u.troops*MORALE.fledRate)});onUnitLost(u,null)}
// 공격을 받았을 때: 방향과 기습
function morOnAttack(d,tc){if(!MORALE.on||d.dead)return;if(tc.sur)addMor(d,-MORALE.surprise,'기습당함');if(tc.ang==='rear')addMor(d,-MORALE.rear,'후방 공격');else if(tc.ang==='flank')addMor(d,-MORALE.flank,'측면 공격')}
// 라운드가 바뀔 때: 재정비, 포위, 병력 이탈. 그다음 라운드 하락 상한을 비운다.
function roundMorale(){
 if(!MORALE.on)return;
 for(const u of B.units){if(u.dead)continue;const foes=B.units.filter(o=>!o.dead&&foe(o,u));
  if(foes.filter(o=>man(o.x,o.y,u.x,u.y)===1).length>=MORALE.surroundN)addMor(u,-MORALE.surround,'포위');
  if(u.dead)continue;
  if(u.defend)addMor(u,MORALE.rallyDefend,'방어 태세',{rally:true});
  const L=leaderOf(sideOf(u));if(L&&!L.dead&&L!==u&&man(L.x,L.y,u.x,u.y)<=MORALE.leaderRange)addMor(u,MORALE.rallyLeader,'대장 곁',{rally:true});
  if(!foes.some(o=>man(o.x,o.y,u.x,u.y)<=MORALE.calmRange))addMor(u,MORALE.calm,'숨 돌림',{rally:true});
  if(morOf(u)<MORALE.shaken&&u.troops>1){const n=Math.max(1,Math.round(u.troops*MORALE.desertRate));u.troops-=n;BEV.emit('desert',{unit:uref(u),lost:n});if(unitVisible(u))floatText(u.x,u.y,'이탈 -'+fmt(n),'#d9c9a0',-20)}}
 B.units.forEach(u=>u.morDrop=0)}
// 전투를 시작할 때: 사기와 대장을 정한다
function initMorale(cfg){
 B.fled={p:0,e:0};const pu=B.units.filter(u=>u.side==='p'),eu=B.units.filter(u=>u.side==='e');
 B.leader={p:(pu.find(u=>u.key)||pu[0]||{}).id,e:(eu.find(u=>u.boss)||eu[0]||{}).id};
 B.units.forEach(u=>{u.mor=MORALE.start+(u.grow?.mor||0)-(cfg.lowFood&&u.side==='p'?MORALE.lowFood:0);u.morDrop=0})}
expose({MORALE,addMor,morMul,morState,roundMorale,routUnit,onUnitLost});
