// 확정된 행동만 기록한다. 이동 취소, 효과, 실행 중인 콜백은 저장하지 않는다.
const SAVE_KEY='cheonha.campaign.v1';
let pending=null,saveWarning=false;
// 이 탭이 마지막으로 읽거나 쓰기에 성공한 진행 저장 원문(정규화 전). undefined: 아직 모름 · null: 저장이 없음을 확인함
// 일기토 저장(duelPersist)은 디스크가 이 원문과 같을 때만 덮어쓴다. 진행 저장을 쓰는 곳은 성공하면 이 값을 갱신한다
let saveDisk;
function clearCheckpoint(){
 try{localStorage.removeItem(SAVE_KEY);saveDisk=null}catch{}
}
function checkpoint(){
 if(!W||W.over)return;
 if(heroHold&&!resolveHeroHold())return;   // 결과 불명인 장수 변경이 있으면 그 기록부터 끝낸다. 끝나기 전에는 자동 저장하지 않는다
 if(!$('#modal').hidden)return;
 let battle=null;
 if(scene==='battle'){
  if(B.done||B.anim||B.phase!=='p'||B.selU)return;
  const {cfg,N,m,uid,units,round,gates,maxRound,office,skipCut,towers,bastion,leader,fled,duels,dz}=B;
  battle={cfg,N,m,uid,units,round,gates,maxRound,office,skipCut,towers,bastion,leader,fled,duels,dz,fallen:B.fallen.map(u=>u.id)}; /* duels·dz: 본편 일기토 기록과 씨앗 */
 }else if(scene!=='world'||busy)return;
 try{
  const snapshot=JSON.stringify({v:1,W,R,STATS,sel,seed,camW,camB,battle});
  // 전투 첫 저장이 실패해도 유효한 공격 전 상태에서 같은 합을 다시 저장할 수 있게 한다.
  if(battle)duelSnapshots.set(B,snapshot);
  localStorage.setItem(SAVE_KEY,snapshot);saveDisk=snapshot;
  saveRoster();itemSync(); /* 연출 연결 rev2: 저장된 지급 기록을 알린다 */
 }catch{
  if(!saveWarning)log('저장 공간이 부족하거나 차단되어 자동 저장할 수 없습니다.','w');
  saveWarning=true;
 }
}
// 예전 저장에 없는 장수는 기본값으로 채운다. 저장 버전(v:1)은 올리지 않는다.
function normalizeSave(d){ORDER.forEach(k=>{if(!d.R[k])d.R[k]=defaultR(k)});d.W.hs=d.W.hs||{};d.W.back=d.W.back||{};d.W.recruits=d.W.recruits||0;d.W.cities.forEach(c=>{c.forts=c.forts||{tower:0,bastion:0}});return d}
// 장수 변경 기록 번호(hv)가 큰 쪽의 장수·아이템 상태를 쓴다. 강제 종료로 두 저장 중 하나만 쓰인 경우를 맞춘다.
// 중간에 실패하면 R·STATS 를 원래대로 되돌린다(거부한 저장의 값이 남지 않게)
function syncHeroState(d){const a=d.STATS.hv||0,b=STATS.hv||0;
 if(a>b){const R0=R,S0=STATS;try{R=d.R;STATS=d.STATS;normStats();Object.keys(R).forEach(k=>{if(!heroOf(k)){delete R[k];return}normR(k);normInst(k)})}catch(e){R=R0;STATS=S0;throw e}}
 else if(a<b){d.R=R;d.STATS=STATS}}
// 저장의 장수·통계 사본을 이어하기와 같은 정규화 함수(normStats·normR·normInst)로 미리 해 본다. 전역 R·STATS 는 어떤 경우에도 되돌린다.
// 예전 저장에서 빠진 칸(traits 등)은 기본값으로 통과하고, 형식이 틀린 칸(traits 가 객체 등)은 여기서 실패한다
// 저장은 JSON 에서 읽은 값이라 structuredClone 이 없는 브라우저에서는 JSON 으로 복사해도 같다
const saveClone=v=>typeof structuredClone==='function'?structuredClone(v):JSON.parse(JSON.stringify(v));
function heroCopyOk(d){const R0=R,S0=STATS;
 try{R=saveClone(d.R);STATS=saveClone(d.STATS);normStats();Object.keys(R).forEach(k=>{if(!heroOf(k)){delete R[k];return}normR(k);normInst(k)});return true}
 catch{return false}finally{R=R0;STATS=S0}}
// 저장 검사(readCheckpoint 와 savedPoint 공통). 장수 상태는 건드리지 않는다. 예전 v1 저장에 없을 수 있는 duels·dz 는 따지지 않는다
const saveHead=d=>d?.v===1&&!d.W.over&&d.W.season===STATS.seasons+1&&d.W.cities.length===CITY_DEF.length&&!!d.R&&d.STATS.seasons===STATS.seasons;
// 이어하기(#resumeBtn)와 그 직후(computeVision·duelResume)가 실제로 읽는 값: 부대마다 이름(u.name[0] 을 대체 표시로 쓴다)과
// 살아 있는 부대의 좌표, 쓰러진 부대 번호, 지도 크기와 칸, 일기토 씨앗과 기록(있을 때만, 사기를 반영하기 전에 걸러야 한다)
const saveBattleOk=b=>!b||(!!b.cfg?.resume&&Array.isArray(b.units)&&b.units.every(u=>u&&typeof u==='object'&&typeof u.name==='string'&&u.name.length>0)&&
 Array.isArray(b.fallen)&&b.fallen.every(Number.isInteger)&&Array.isArray(b.m)&&b.m.length===b.N&&b.m.every(row=>Array.isArray(row)&&row.length===b.N&&row.every(c=>c&&typeof c==='object'))&&
 b.units.every(u=>u.dead||(Number.isInteger(u.x)&&Number.isInteger(u.y)&&u.x>=0&&u.y>=0&&u.x<b.N&&u.y<b.N))&&
 (b.dz==null||Number.isInteger(b.dz))&&(b.duels==null||(Array.isArray(b.duels)&&b.duels.every(r=>duelRecOk(r,b.units))&&new Set(b.duels.map(r=>r.a+':'+r.d)).size===b.duels.length))); // 같은 쌍은 한 기록만
function readCheckpoint(){
 try{
  const raw=localStorage.getItem(SAVE_KEY);saveDisk=raw;   // 정규화 전 원문을 기억한다
  const d=JSON.parse(raw);
  if(!saveHead(d))return null;
  normalizeSave(d);
  if(!saveBattleOk(d.battle)||!heroCopyOk(d))return null;
  syncHeroState(d);   // 검사가 모두 끝난 저장만 장수 상태에 반영한다(거부한 저장이 R·STATS 를 바꾸지 않게)
  return d;
 }catch{return null}
}
// 돌아갈 저장을 보기만 한다(시안). 이어하기에서 실제로 불러올 저장이면 {raw, t, round}(round 는 전투 저장일 때만),
// 저장이 없거나 불러올 수 없는 저장이면 {none:true}, 읽을 수 없으면 {error:true}. 정규화는 따로 읽은 사본에만 한다
function savedPoint(){
 let raw;try{raw=localStorage.getItem(SAVE_KEY)}catch{return{error:true}}
 if(raw==null)return{none:true};
 let d;try{d=JSON.parse(raw)}catch{return{error:true}}
 try{if(!saveHead(d))return{none:true};normalizeSave(d);if(!saveBattleOk(d.battle)||!heroCopyOk(d))return{none:true}}catch{return{none:true}}
 return{raw,t:d.W.t,round:d.battle?d.battle.round:null}}
$('#resumeBtn').onclick=async()=>{
 const d=pending;if(!d)return;
 pending=null;
 W=d.W;R=d.R;STATS=d.STATS;normStats();Object.keys(R).forEach(k=>{if(!heroOf(k)){delete R[k];return}normR(k);normInst(k)});sel=d.sel;seed=d.seed;
 Object.assign(camW,d.camW);Object.assign(camB,d.camB);
 $('#title').hidden=true;
 const b=d.battle;
 if(!b){scene='world';clampCam();showWorldUI();checkEnd();flushNotice();return}   // 시즌이 이미 끝날 조건이면 바로 마무리한다 (정산 저장 전에 종료했던 경우)
 busy=b.cfg.kind==='defense';
 const res=await new Promise(resolve=>{
  for(const u of b.units)if(!/^[가-힣]+$/.test(u.h))u.h=heroOf(u.key)?.h||u.name[0];
  B={...b,resolve,phase:'p',state:'idle',hl:new Map(),vis:new Uint8Array(b.N*b.N),
   fallen:b.fallen.map(id=>b.units.find(u=>u.id===id)).filter(Boolean),
   fx:[],done:false,selU:null,reach:null,undo:null,preview:null};
  duelSnapshots.set(B,JSON.stringify(d));
  scene='battle';stageReset();computeVision();clampCam();showBattleUI();setHint(objText());duelResume();
 });
 const context=b.cfg.resume;
 if(b.cfg.kind==='defense'){
  settleDefense(res,W.cities[context.id],context.a);
  await resolveEvents(context.remaining);
 }else await settleSortie(res,context);
};
expose({checkpoint,savedPoint});
