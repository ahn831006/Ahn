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
function syncHeroState(d){const a=d.STATS.hv||0,b=STATS.hv||0;
 if(a>b){R=d.R;STATS=d.STATS;normStats();Object.keys(R).forEach(k=>{if(!heroOf(k)){delete R[k];return}normR(k);normInst(k)})}
 else if(a<b){d.R=R;d.STATS=STATS}}
function readCheckpoint(){
 try{
  const raw=localStorage.getItem(SAVE_KEY);saveDisk=raw;   // 정규화 전 원문을 기억한다
  const d=JSON.parse(raw);
  if(d?.v!==1||d.W.over||d.W.season!==STATS.seasons+1||d.W.cities.length!==CITY_DEF.length||
     !d.R||d.STATS.seasons!==STATS.seasons)return null;
  normalizeSave(d);syncHeroState(d);
  const b=d.battle;
  if(b&&(!b.cfg.resume||!Array.isArray(b.units)||!b.m.every(row=>row.length===b.N)||b.m.length!==b.N))return null;
  return d;
 }catch{return null}
}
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
expose({checkpoint});
