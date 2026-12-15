/* ---- 본편 전투의 일기토 rev1 (2026-12-14 · docs/일기토_개선.md) ----
   내 장수가 인접한 적 부대를 직접 공격할 때 조건이 맞으면 3합 일기토가 먼저 열린다(동점이면 연장 1합, 그래도 동점이면 무승부).
   첫 연동 효과는 하나뿐이다: 이기면 아군 사기가 오른다. 지거나 비겨도 아무 일도 없다. 그 뒤 원래 공격은 그대로 진행한다.
   결과는 화면과 무관하다. 상대의 수와 발생 여부는 전투 난수와 별개인 일기토 씨앗(B.dz)에서 나오고, 고른 수는 고르는 즉시 저장에 적는다.
   수치는 DUEL_CFG 한 곳(초안). */
const DUEL_CFG={on:true,
 chance:.35,        // 조건이 맞는 (내 장수, 적 부대) 한 쌍이 처음 맞붙을 때 일기토가 열릴 확률. 쌍마다 한 번만 정해진다
 perBattle:1,       // 한 전투에서 열리는 횟수 상한
 morSelf:12,        // 이긴 장수 부대의 사기
 morAll:10,         // 그 밖의 아군(동맹 포함) 모든 부대의 사기. 시작 사기 70 에서 고양 구간(80, 공격·방어 +10%)에 닿는 값
 noBoss:true,       // 월드 보스와는 열리지 않는다
 melee:['inf','cav']}; // 일기토를 거는 내 장수의 병종(책사·의원·궁병은 걸지 않는다)
const DUEL_MOVES=['공격','방어','집중','필살기'];
const duelBeats=(a,b)=>a===3?b===0||b===2:b===3?a===1:[2,0,1][a]===b; // 공격>집중>방어>공격, 필살기는 공격·집중을 이기고 방어에 진다
// 일기토 전용 난수: 전투 난수(rnd)를 쓰지 않는다. 같은 전투·같은 쌍·같은 합이면 언제 물어도 같은 값이다
function duelHash(n){let x=((B.dz|0)^Math.imul(n+1,0x9E3779B1))>>>0;x^=x>>>16;x=Math.imul(x,0x85EBCA6B)>>>0;x^=x>>>13;x=Math.imul(x,0xC2B2AE35)>>>0;x^=x>>>16;return(x>>>0)/4294967296}
function duelInit(){B.duels=[];B.dz=(Math.imul(seed|0,48271)^0x5bd1e995)>>>0}
const duelRec=(a,d)=>(B.duels||[]).find(r=>r.a===a.id&&r.d===d.id);
const duelPair=(a,d)=>a.id*4096+d.id;
// 이 공격에서 일기토가 열리는가 (새로 열리거나, 저장된 것을 이어 하거나)
function duelWanted(a,d){
 if(!DUEL_CFG.on||!MORALE.on||!B||B.done||!a||!d||a.dead||d.dead)return false;
 if(a.side!=='p'||!a.key||d.side!=='e'||!DUEL_CFG.melee.includes(a.cls)||(DUEL_CFG.noBoss&&d.boss))return false;
 if(man(a.x,a.y,d.x,d.y)!==1||!unitVisible(d))return false;                 // 인접, 시야 안
 B.duels=B.duels||[];if(B.dz==null)B.dz=(Math.imul(seed|0,48271)^0x5bd1e995)>>>0; // 예전 저장을 이어 하는 경우
 const rec=duelRec(a,d);if(rec)return !rec.done;                          // 이어 하기. 끝난 쌍은 다시 열리지 않는다
 if(B.duels.length>=DUEL_CFG.perBattle||B.duels.some(r=>r.a===a.id||r.d===d.id))return false;
 return duelHash(duelPair(a,d))<DUEL_CFG.chance}
// 상대(적장)의 이번 합 수: 집중해 두었으면 3분의 2 확률로 필살기, 아니면 공격 2 · 방어 1 · 집중 1 의 비율
function duelFoeMove(rec){const i=rec.picks.length,k=duelPair({id:rec.a},{id:rec.d})*8+i;
 return rec.charged[1]&&duelHash(k+7919)<2/3?3:[0,0,1,2][Math.floor(duelHash(k)*4)]}
// 내 수를 대신 고를 때(자동 대결·시뮬레이션): 집중해 두었으면 필살기, 아니면 공격·방어·집중 중 하나
function duelAutoPick(rec){const i=rec.picks.length,k=duelPair({id:rec.a},{id:rec.d})*8+i;return rec.charged[0]?3:Math.floor(duelHash(k+104729)*3)}
// 한 합을 확정한다. 돌려주는 값: {i, moves:[내 수, 상대 수], winner: 0 내가 이김 / 1 상대 / -1 비김}
function duelStep(rec,move){
 if(rec.done)return null;if(move===3&&!rec.charged[0])move=1;if(!(move>=0&&move<=3))move=1;
 const foeM=duelFoeMove(rec),i=rec.picks.length,winner=move===foeM?-1:duelBeats(move,foeM)?0:1;
 rec.picks.push(move);rec.foe.push(foeM);if(winner>=0)rec.scores[winner]++;
 [move,foeM].forEach((m,s)=>{if(m===2)rec.charged[s]=true;if(m===3)rec.charged[s]=false});
 if(i===3||(i===2&&rec.scores[0]!==rec.scores[1])){rec.done=true;rec.win=Math.sign(rec.scores[0]-rec.scores[1])}
 const result={i,moves:[move,foeM],winner};
 if(!duelPersist()){result.pendingSave=true;result.saveErr=duelSaveErr}
 return result}
// 저장: 마지막 자동 저장(공격 전 상태)에 일기토 기록만 덧쓴다. 사기 반영 여부(applied)는 그 저장에 실제로 반영돼 있던 값을 지킨다
// rev3 (GPT 재검토): 쓰기 전에 지금 디스크 원문을 읽는다. 이번에 쓸 값과 같으면 쓰지 않고 저장된 것으로 본다.
// 이 탭이 마지막으로 확인한 원문(saveDisk, 280-checkpoint.js)과 같을 때만 덮어쓰고, 그 밖(다른 탭의 저장, 도중에 지워짐)은 멈춘다.
// 보호 범위는 일기토 쓰기뿐이다(일반 자동 저장은 그대로 쓴다). 읽기와 쓰기 사이의 동시 변경까지 막지는 못한다
const duelSnapshots=new WeakMap();
let duelSaveErr=null; // 마지막 실패 이유: 'write' 쓰기·확인 실패 · 'read' 저장을 읽을 수 없음 · 'conflict' 디스크가 마지막으로 확인한 저장과 다름
function duelPersist(){
 duelSaveErr=null;
 if(SIM.fast||scene!=='battle'||!B.cfg.resume)return true;
 let cur;try{cur=localStorage.getItem(SAVE_KEY)}catch{duelSaveErr='read';return false}
 try{const raw=duelSnapshots.get(B)||cur;if(!raw){duelSaveErr='write';return false}
  const d=JSON.parse(raw);
  if(!d.battle||d.W.season!==W.season||d.W.t!==W.t||
     (d.battle.dz!=null&&d.battle.dz!==B.dz)||
     JSON.stringify(d.battle.cfg.resume)!==JSON.stringify(B.cfg.resume)){duelSaveErr='write';return false}
  const old=d.battle.duels||[];
  d.battle.duels=B.duels.map(r=>({...r,picks:[...r.picks],foe:[...r.foe],scores:[...r.scores],charged:[...r.charged],applied:!!old.find(o=>o.a===r.a&&o.d===r.d)?.applied}));
  d.battle.dz=B.dz;
  const value=JSON.stringify(d);
  if(cur===value){saveDisk=value;return true}                      // 이미 저장돼 있다(앞서 쓰기 뒤 확인 읽기만 실패한 경우)
  if(cur!==saveDisk&&!(cur===null&&saveDisk===undefined)){duelSaveErr='conflict';return false}
  try{localStorage.setItem(SAVE_KEY,value)}catch{duelSaveErr='write';return false}
  saveDisk=value;
  let back;try{back=localStorage.getItem(SAVE_KEY)}catch{duelSaveErr='read';return false}
  if(back!==value){duelSaveErr='write';return false}
  return true;
 }catch{duelSaveErr='write';return false}}
// 저장에서 읽은 일기토 기록의 형태 검사(readCheckpoint·savedPoint 가 이어하기 전에 부른다). duelApply 가 사기를 바꾸기 전에 걸러야 한다
const duelInt=(x,lo,hi)=>Number.isInteger(x)&&x>=lo&&x<=hi;
function duelRecOk(r,units){
 if(!r||typeof r!=='object')return false;
 const a=units.find(u=>u.id===r.a),d=units.find(u=>u.id===r.d);
 if(!a||!d||a.side!=='p'||d.side!=='e')return false;
 if(!Array.isArray(r.picks)||!Array.isArray(r.foe)||r.picks.length!==r.foe.length||r.picks.length>4||![...r.picks,...r.foe].every(m=>duelInt(m,0,3)))return false;
 if(!Array.isArray(r.scores)||r.scores.length!==2||!r.scores.every(s=>duelInt(s,0,4)))return false;
 if(!Array.isArray(r.charged)||r.charged.length!==2||!r.charged.every(c=>typeof c==='boolean'))return false;
 if(typeof r.done!=='boolean'||!duelInt(r.win,-1,1)||typeof r.applied!=='boolean')return false;
 // 고른 수로 duelStep 과 같은 규칙을 다시 밟아 점수·필살기 준비·끝남·승패가 맞는지 본다(끝난 뒤의 합, 준비 없는 필살기도 거부)
 const s=[0,0],ch=[false,false];let done=false;
 for(let i=0;i<r.picks.length;i++){
  if(done)return false;const m=[r.picks[i],r.foe[i]];
  if(m.some((x,k)=>x===3&&!ch[k]))return false;
  const w=m[0]===m[1]?-1:duelBeats(m[0],m[1])?0:1;if(w>=0)s[w]++;
  m.forEach((x,k)=>{if(x===2)ch[k]=true;if(x===3)ch[k]=false});
  if(i===3||(i===2&&s[0]!==s[1]))done=true}
 return s[0]===r.scores[0]&&s[1]===r.scores[1]&&ch[0]===r.charged[0]&&ch[1]===r.charged[1]&&done===r.done&&r.win===(done?Math.sign(s[0]-s[1]):0)}
// 결과 반영: 이겼을 때만 아군 사기를 올린다. 기록마다 한 번만
function duelApply(rec){
 if(rec.applied||!rec.done)return false;rec.applied=true;
 const a=B.units.find(u=>u.id===rec.a),d=B.units.find(u=>u.id===rec.d);const gain=[];
 if(rec.win>0)B.units.filter(u=>!u.dead&&u.side!=='e').forEach(u=>{const n=addMor(u,u.id===rec.a?DUEL_CFG.morSelf:DUEL_CFG.morAll,'일기토 승리');if(n)gain.push({unit:uref(u),delta:n})});
 BEV.emit('duel:end',{attacker:uref(a),target:uref(d),win:rec.win,scores:[...rec.scores],rounds:rec.picks.length,morale:gain});
 if(a&&d)log(`일기토: ${a.name} 대 ${d.name} · ${rec.scores[0]} 대 ${rec.scores[1]} ${rec.win>0?`승리. 아군 사기가 올랐습니다(${a.name} +${DUEL_CFG.morSelf}, 그 밖의 아군 +${DUEL_CFG.morAll}).`:rec.win<0?'패배.':'무승부.'}`,rec.win>0?'g':'w');
 return true}
// 이어하기 직후: 끝났는데 사기가 저장에 반영되지 않았던 일기토를 한 번 반영한다
function duelResume(){let n=0;(B.duels||[]).forEach(r=>{if(r.done&&!r.applied&&duelApply(r))n++});if(n)checkpoint()}
// 공격 직전에 부른다. 화면이 있으면 화면으로, 없으면(시뮬레이션·빠른 진행) 규칙만으로 끝낸다. 어느 쪽이든 같은 수를 고르면 결과가 같다
let duelStage=null; // 화면(duel/290-duel.js)이 채운다: (rec, 내 부대, 적 부대) → Promise
async function duelRun(a,d){
 let rec=duelRec(a,d);
 if(!rec){rec={a:a.id,d:d.id,at:B.round,picks:[],foe:[],scores:[0,0],charged:[false,false],done:false,win:0,applied:false};B.duels.push(rec);duelPersist()}
 BEV.emit('duel:start',{attacker:uref(a),target:uref(d),round:rec.picks.length+1,resumed:rec.picks.length>0});
 if(!rec.done){
  if(duelStage&&!SIM.fast&&scene==='battle'&&B.phase==='p')await duelStage(rec,a,d);
  while(!rec.done)duelStep(rec,duelAutoPick(rec));
 }
 duelApply(rec);return rec}
// 공격 명령(플레이어의 공격 단추, 아군을 대신 움직이는 AI)이 부른다. 일기토가 열릴 조건이면 먼저 겨루고, 끝나면 원래 공격을 그대로 한다
async function attackCmd(a,tg){if(tg&&!tg.g&&tg.u&&duelWanted(a,tg.u))await duelRun(a,tg.u);await doAttack(a,tg)}
expose({attackCmd,DUEL_CFG,DUEL_MOVES,duelBeats,duelWanted,duelStep,duelAutoPick,duelFoeMove,duelRun,duelResume,duelHash,get duels(){return B.duels||[]},get scene(){return scene}});
