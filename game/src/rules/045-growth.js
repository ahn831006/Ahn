/* ---- 장수 RPG 성장 rev4 (rev4: 변경 기록 heroTx · rev3: 개체 초기값·변종 반영, hero:levelup 이벤트 · rev2: 특성·각성 연결, 초기화권이 특성도 되돌림) · docs/장수성장_설계.md ----
   능력치 6종을 기존 atk·def 위에 얹는다. 수치는 GROW 한 곳. 특성·각성은 2단계에서 넣는다(자리만 저장). */
const STAT_KEYS=['str','agi','vit','ldr','int','foc'];
const STAT_NAME={str:'힘',agi:'민첩',vit:'체력',ldr:'통솔',int:'지력',foc:'집중'};
const STAT_DESC={str:'보병·기병·궁병의 공격',agi:'기습·측면·후방 공격의 추가 피해',vit:'출진·방어 피로 누적 감소',ldr:'부대 방어, 전투 시작 사기',int:'책사·의원의 공격과 회복량',foc:'필살기 기력 회복'};
const GROW={maxLv:100,perLv:3,
 // 경험치 rev2 (2026-12-14, 각성 기간 단축 · docs/경험치_조정.md): 아래 네 값만 고치면 성장 속도가 바뀐다. 기존 값은 120 / 1 / 40 / [400,250,150,80]
 expPerLv:40,                              // 레벨 L 에서 다음 레벨까지 L × 이 값
 battleExpMul:2.5,                         // 직접 지휘 전투 경험치(피해·격파·승패) 배율
 autoWinExp:160,                           // 자동 전투 승리 때 출전 장수가 받는 경험치
 seasonExp:[1000,625,375,200],             // 시즌 순위(1~4위)별 전 장수 경험치
 lvRate:.01,                               // 레벨 1 당 공격·방어
 rate:.004,                                // 유효 능력치 1 당 연결된 값
 tiers:[[50,1],[50,.7],[50,.45],[Infinity,.25]], // 한 능력치에 찍은 점수의 구간별 효율
 morPer:10,                                // 통솔 유효 10 당 시작 사기 +1
 fatRate:.001,                             // 체력 유효 1 당 피로 누적 -0.1%
 mpRate:.002,                              // 집중 유효 1 당 라운드 기력 회복 +0.2%
 base:{inf:{str:8,agi:2,vit:8,ldr:8,int:2,foc:2},cav:{str:9,agi:7,vit:4,ldr:6,int:2,foc:2},arc:{str:6,agi:8,vit:3,ldr:4,int:2,foc:7},
       str:{str:1,agi:3,vit:3,ldr:6,int:10,foc:7},heal:{str:1,agi:3,vit:5,ldr:5,int:9,foc:7}}};
const lvMul=k=>1+GROW.lvRate*((R[k]?.lv||1)-1);
const baseStats=k=>heroOf(k).stats||GROW.base[heroOf(k).cls];   // 장수 개인값(heroOf(k).stats)이 있으면 그쪽을 쓴다
// 찍은 점수 n 의 유효 점수 (점감)
function effPts(n){let e=0;for(const[w,r]of GROW.tiers){const t=Math.min(n,w);e+=t*r;n-=t;if(n<=0)break}return e}
// 저장 값 보정: 없는 칸을 채운다. 예전 저장은 레벨만큼의 자유 능력치를 받는다.
function normR(k){const r=R[k];if(!r)return;r.lv=clamp(r.lv|0||1,1,GROW.maxLv);r.pts=r.pts||{};let used=0;STAT_KEYS.forEach(s=>{r.pts[s]=Math.max(0,r.pts[s]|0);used+=r.pts[s]});
 if(r.free==null)r.free=Math.max(0,(r.lv-1)*GROW.perLv-used);r.traits=(r.traits||[]).filter(t=>TRAITS[t]);r.awk=clamp(r.awk|0,0,AWK.lv.length);r.rr=r.rr||0;
 r.exp=Math.max(0,r.exp|0);while(r.lv<GROW.maxLv&&r.exp>=expNeed(r.lv)){r.exp-=expNeed(r.lv);r.lv++;r.free+=GROW.perLv} /* 경험치 rev2: 필요 경험치가 줄어 넘친 만큼은 레벨로 돌려준다(기존 저장이 손해 보지 않게) */
 return r}
const awkBase=k=>(R[k]?.awk||0)>=2?AWK.base:0;                              // 2차 각성: 초기값 +5
const statEff=(k,s)=>baseStats(k)[s]+awkBase(k)+effPts(R[k]?.pts?.[s]||0);  // 초기값 + 유효 점수
const statRaw=(k,s)=>baseStats(k)[s]+awkBase(k)+(R[k]?.pts?.[s]||0);        // 화면에 보이는 값
const atkStat=k=>['str','heal'].includes(heroOf(k).cls)?'int':'str';
const atkIv=k=>atkStat(k)==='int'?'int':'pow';   // 공격에 쓰이는 개체 초기값: 물리 병종은 무력, 책사·의원은 지력
// 능력치가 주는 배율·보정. what: atk def heal tac mp fat mor
function growOf(k,what){
 const e=s=>statEff(k,s);
 switch(what){
  // 개체 초기값(뽑기 4종)은 성장과 곱으로만 만난다
  case 'atk':return (1+ivOf(k,atkIv(k)))*(1+GROW.rate*e(atkStat(k)));
  case 'def':return (1+ivOf(k,'ldr'))*(1+GROW.rate*e('ldr'));
  case 'heal':return (1+ivOf(k,'int'))*(1+GROW.rate*e('int'));
  case 'tac':return (1+ivOf(k,'agi'))*(1+GROW.rate*e('agi'));
  case 'mp':return 1+GROW.mpRate*e('foc');
  case 'fat':return Math.max(.5,1-GROW.fatRate*e('vit'))*(1-traitVal(k,'rest'));
  case 'mor':return Math.floor(e('ldr')/GROW.morPer)+((R[k]?.awk||0)>=2?AWK.mor:0);
 }return 1}
/* ---- 장수 변경 기록 rev3 (rev3: 확인 중에는 새 변경을 받지 않고 [저장 다시 시도]로만 기록 · rev2: 되돌리기까지 실패한 경우의 처리 · GPT 교차 검증 1번) ----
   성장 화면의 변경(능력치, 특성, 각성, 초기 능력치 재설정, 아이템 소모)은 heroTx 를 거친다.
   1) 전투 중·처리 중에는 거절한다. 2) 시즌 진행 저장(세계+장수+아이템)을 한 번에 쓰고, 이어서 영구 저장을 쓴다.
   3) 어느 쪽이든 쓰지 못하면 메모리와 두 저장을 모두 되돌리고 실패를 돌려준다. 4) 이벤트는 기록에 성공한 뒤에만 낸다.
   STATS.hv 는 이 기록의 번호다. 켤 때 두 저장의 번호가 다르면 큰 쪽의 장수·아이템 상태를 쓴다(280-checkpoint.js syncHeroState). */
let heroErr='',txq=null;
const hev=(t,d)=>{if(txq)txq.push([t,d]);else BEV.emit(t,d)};
function restoreHeroState(snap){const o=JSON.parse(snap);Object.keys(R).forEach(k=>{if(!o.R[k])delete R[k]});
 Object.keys(o.R).forEach(k=>{if(!R[k])R[k]={};Object.keys(R[k]).forEach(f=>delete R[k][f]);Object.assign(R[k],o.R[k])});
 Object.keys(STATS).forEach(f=>delete STATS[f]);Object.assign(STATS,o.STATS)}
// 돌려주는 값 — 'ok': 두 저장에 모두 기록 · 'fail': 기록되지 않았고 저장은 원래대로 · 'hold': 일부만 기록됐는데 되돌리는 쓰기도 실패(결과 불명)
function commitHeroSave(){
 let ck0=null,pm0=null,wroteC=false,wroteP=false;
 try{ck0=localStorage.getItem(SAVE_KEY);pm0=localStorage.getItem('cheonha.v1');
  if(W&&!W.over&&scene==='world'){const s=JSON.stringify({v:1,W,R,STATS,sel,seed,camW,camB,battle:null});localStorage.setItem(SAVE_KEY,s);wroteC=true;saveDisk=s}
  localStorage.setItem('cheonha.v1',JSON.stringify({roster:R,stats:STATS}));wroteP=true;
  if(JSON.parse(localStorage.getItem('cheonha.v1')).stats.hv!==STATS.hv)throw Error('verify');
  return'ok';
 }catch(e){
  if(!wroteC&&!wroteP)return'fail';
  try{if(wroteC){if(ck0==null)localStorage.removeItem(SAVE_KEY);else localStorage.setItem(SAVE_KEY,ck0);saveDisk=ck0}
   if(wroteP){if(pm0==null)localStorage.removeItem('cheonha.v1');else localStorage.setItem('cheonha.v1',pm0)}return'fail'}
  catch(e2){return'hold'}}}
/* 결과 불명(hold) 처리 rev2 (GPT 재검증): 일부만 기록된 변경은 '적용'으로 확정한다.
   이유: 이미 저장에 남은 쪽(기록 번호가 큰 쪽)은 다음에 켤 때 채택되므로, 어느 경로로 복구해도 같은 결과가 되려면 적용 쪽으로 맞춰야 한다.
   그동안 메모리는 새 상태를 유지하고, 안내는 '확인 중'으로 하며, 다른 장수 변경과 자동 저장은 기록이 끝날 때까지 받지 않는다.
   기록은 자동 저장 때와 [저장 다시 시도] 버튼(retryHeroSave)에서만 다시 시도한다.
   기록을 다시 시도할 뿐 변경을 다시 실행하지 않으므로 아이템이 두 번 줄지 않는다. */
const HOLD_MSG='방금 한 변경의 저장을 확인하는 중입니다. 변경은 한 번만 반영됩니다. 같은 버튼을 다시 누르지 말고 [저장 다시 시도]를 눌러 주세요.';
let heroHold=null;
function resolveHeroHold(){if(!heroHold)return true;if(commitHeroSave()!=='ok')return false;const q=heroHold.q;heroHold=null;heroErr='';q.forEach(([t,d])=>BEV.emit(t,d));itemSync();
 if(typeof growRefresh==='function'){heroNote='저장되었습니다. 변경은 한 번만 반영되었습니다.';growRefresh()}return true}   // 열린 성장 창이 있으면 잠금을 풀어 다시 그린다
// 화면의 [저장 다시 시도] 버튼용. 이미 정해진 결과를 저장만 한다. 아이템 소비나 능력치 변경을 다시 실행하지 않는다.
function retryHeroSave(){if(!heroHold)return true;const ok=resolveHeroHold();heroErr=ok?'':HOLD_MSG;if(ok)heroNote='저장되었습니다. 변경은 한 번만 반영되었습니다.';return ok}
let heroNote='';
function heroTx(fn){
 heroErr='';if(heroHold){heroErr=HOLD_MSG;return false}   // rev3: 확인 중에는 어떤 변경도 새로 받지 않는다. 저장이 풀렸어도 여기서 자동으로 이어 실행하지 않는다(같은 버튼을 다시 누르면 한 번 더 차감되던 문제)
 if(scene==='battle'||busy){heroErr='전투 중이거나 처리 중에는 바꿀 수 없습니다.';return false}
 const snap=JSON.stringify({R,STATS}),q=[];txq=q;let out;try{out=fn()}finally{txq=null}
 if(!out){restoreHeroState(snap);return out}
 STATS.hv=(STATS.hv||0)+1;const res=commitHeroSave();
 if(res==='fail'){restoreHeroState(snap);heroErr='저장하지 못해 적용되지 않았습니다.';return false}
 if(res==='hold'){heroHold={q};heroErr=HOLD_MSG;return false}
 q.forEach(([t,d])=>BEV.emit(t,d));itemSync();return out}
// 화면에 보여 줄 능력치 효과 글
function statText(k,s){const e=statEff(k,s),p=x=>(x*100).toFixed(1)+'%';
 return s==='vit'?`피로 누적 -${p(1-growOf(k,'fat'))}`:s==='foc'?`기력 회복 +${p(GROW.mpRate*e)}`:s==='ldr'?`방어 +${p(GROW.rate*e)} · 시작 사기 +${growOf(k,'mor')}`:s==='agi'?`추가 피해 +${p(GROW.rate*e)}`:s==='int'?`책사·의원 공격·회복 +${p(GROW.rate*e)}`:`물리 병종 공격 +${p(GROW.rate*e)}`}
function _allocStat(k,s,n=1){const r=R[k];n=Math.min(n|0,r.free);if(!STAT_KEYS.includes(s)||n<=0)return 0;r.pts[s]+=n;r.free-=n;return n}
const allocStat=(...a)=>heroTx(()=>_allocStat(...a));
// 자동 배분: 병종 틀(초기값)의 비율대로 남은 점수를 나눈다
function _autoAlloc(k){const r=R[k];let n=r.free;if(n<=0)return 0;const b=baseStats(k),sum=STAT_KEYS.reduce((a,s)=>a+b[s],0);
 const parts=STAT_KEYS.map(s=>({s,x:n*b[s]/sum}));parts.forEach(p=>p.n=Math.floor(p.x));let left=n-parts.reduce((a,p)=>a+p.n,0);
 [...parts].sort((a,b2)=>(b2.x-b2.n)-(a.x-a.n)).slice(0,left).forEach(p=>p.n++);parts.forEach(p=>r.pts[p.s]+=p.n);r.free=0;return n}
const autoAlloc=(...a)=>heroTx(()=>_autoAlloc(...a));
// 재배분: 유료 아이템(초기화권)을 1장 쓴다. 능력치와 특성을 함께 되돌린다(rev2). 각성은 그대로. 얻는 길(상점)은 아직 없다.
const resetTix=()=>STATS.resetTix||0;
function _resetStats(k){const r=R[k];const used=STAT_KEYS.reduce((a,s)=>a+r.pts[s],0);if(resetTix()<1||(used<=0&&!r.traits.length))return false;STATS.resetTix=resetTix()-1;STAT_KEYS.forEach(s=>r.pts[s]=0);r.free+=used;r.traits=[];return true}
const resetStats=(...a)=>heroTx(()=>_resetStats(...a));
function expNeed(lv){return lv*GROW.expPerLv}
function gainExp(k,n){const r=R[k];if(!r)return false;if(r.lv>=GROW.maxLv){r.exp=0;return false}const add=Math.round(n*(1+traitVal(k,'train')));r.exp+=add;let up=false;
 if(typeof W!=='undefined'&&W&&!W.over&&add>0){W.xp=W.xp||{};const x=W.xp[k]=W.xp[k]||{gain:0,lv0:r.lv};x.gain+=add} /* 연출 연결 rev2: 이번 시즌에 장수가 번 경험치와 시즌을 시작할 때의 레벨 */
 while(r.lv<GROW.maxLv&&r.exp>=expNeed(r.lv)){r.exp-=expNeed(r.lv);r.lv++;r.free=(r.free||0)+GROW.perLv;up=true}
 if(up)hev('hero:levelup',{id:k,lv:r.lv,free:r.free,picks:traitPicks(k),awkReady:awkReady(k)});
 if(r.lv>=GROW.maxLv)r.exp=0;return up}
expose({get heroErr(){return heroErr},get heroHold(){return !!heroHold},resolveHeroHold,retryHeroSave,heroTx,GROW,STAT_KEYS,effPts,statEff,growOf,allocStat,autoAlloc,resetStats,gainExp,lvMul,normR});
