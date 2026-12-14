/* ---- 장수 모집 rev2 (STEP 2) · docs/STEP2_장수모집_설계.md ----
   rev2 (GPT 교차 검증 반영): (1) recruitDraw 의 반환값, recruit:result 신호, 모집 기록이 iv·ivGrade 객체를 함께 쓰지 않게 각각 깊은 복사로 나눈다.
                              (2) 저장 확인 중(heroHold)에는 그 모집의 결과와 새 개체를 화면 창구(recruitPending·recruitLog·recruitInfo·heroList)에 내놓지 않는다.
   모집권 1장에 개체 1명. 인물은 30명 가운데 같은 확률, 초기 능력치는 IV 규칙, 변종은 변종 표의 rate.
   모집 1회(1명이든 10명이든)는 장수 변경 기록(heroTx) 한 건이다: 모집권 차감 · 개체 생성 · 묶음 기록이 함께 저장되고,
   저장이 확인된 뒤에만 이벤트가 나간다. 연출은 저장된 결과를 보여 줄 뿐이다.
   수치(확률·한도·수량)는 2026-12-14 저장소 주인이 Claude 추천안으로 정했다. 모두 RECRUIT_CFG 와 IV, VARIANTS 에 있다. 결제는 없다. */
const RECRUIT_CFG={cap:100,       // 보유 개체 한도
 logKeep:20,                       // 본 묶음은 최근 20개만 보관
 unseenCap:30,                     // 안 본 묶음이 이만큼 쌓이면 새 모집을 받지 않는다 (기록을 지우지 않는다)
 season:[3,2,1,1],                 // 시즌 순위별 모집권
 boss:1};                          // 월드 보스 토벌 모집권
const RECRUIT_POOL=()=>ORDER.slice();                         // 모집 대상: 30명 전원, 같은 확률
const recruitTix=()=>STATS.recruitTix||0;
// 조건 영입(연고 성·보스·세력 멸망)을 받았는가. 보유 여부와 따로 기록한다: 뽑기로 먼저 가졌어도 조건 보상은 따로 받는다
const claimed=k=>!!STATS.rewards?.[k];
// 저장에서 읽은 STATS 를 보정한다. 예전 저장은 "보유한 인물의 조건 영입은 받은 것"으로 옮긴다(그때는 보유가 곧 수령이었다)
function normStats(){
 if(!STATS.rewards){STATS.rewards={};ORDER.forEach(k=>{if(R[k]?.owned&&GENS[k].recruit.type!=='start')STATS.rewards[k]=true})}
 STATS.rlog=Array.isArray(STATS.rlog)?STATS.rlog:[];STATS.rbatch=STATS.rbatch||0;STATS.pulls=STATS.pulls||0;normItems()}
const ownedCount=()=>heroIds().length;
const unseenBatches=()=>STATS.rlog.filter(b=>!b.seen);
// 본 묶음만 개수 제한으로 정리한다. 안 본 묶음은 지우지 않는다
function pruneRecruitLog(){const seen=STATS.rlog.filter(b=>b.seen);const drop=new Set(seen.slice(0,Math.max(0,seen.length-RECRUIT_CFG.logKeep)).map(b=>b.bid));
 if(drop.size)STATS.rlog=STATS.rlog.filter(b=>!drop.has(b.bid))}
// 뽑은 순간의 결과 사본. 그 뒤 재설정하거나 내보내도 바뀌지 않는다
function recruitSnap(id,bid,idx,dup){const r=R[id],g=heroOf(id);return{bid,idx,id,no:r.seq,key:r.key,name:g.name,variant:r.variant,variantName:r.variant?VARIANTS[r.variant].name:null,rare:!!g.rare,
 grade:gradeOf(id),iv:{...r.iv},ivGrade:Object.fromEntries(IV.keys.map(s=>[s,ivGrade(r.iv[s])])),dup,cls:g.cls,art:r.variant||r.key}}
const copyRes=x=>({...x,iv:{...x.iv},ivGrade:{...x.ivGrade}});
// 현재 확인 중인 저장의 이벤트에서만 묶음 번호를 찾는다. 다른 저장으로 바뀐 뒤 이전 번호가 남지 않는다.
const rcHidden=()=>heroHold?.q.find(([type])=>type==='recruit:result')?.[1].bid||0;
const unconfirmedHero=id=>{const h=rcHidden();return !!h&&R[id]?.bid===h};
const shownBatches=()=>{const h=rcHidden();return h?STATS.rlog.filter(b=>b.bid!==h):STATS.rlog};
let recruitWhy='';
function _recruitDraw(n){
 recruitWhy='';n=+n;
 if(n!==1&&n!==10){recruitWhy='모집은 1회 또는 10회입니다.';return false}
 if(recruitTix()<n){recruitWhy=`모집권이 부족합니다 (보유 ${recruitTix()}장, 필요 ${n}장).`;return false}
 if(ownedCount()+n>RECRUIT_CFG.cap){recruitWhy=`장수 보관 한도(${RECRUIT_CFG.cap}명)를 넘습니다. 지금 ${ownedCount()}명입니다.`;return false}
 if(unseenBatches().length>=RECRUIT_CFG.unseenCap){recruitWhy='확인하지 않은 모집 결과가 많습니다. 먼저 결과를 확인해 주세요.';return false}
 STATS.recruitTix=recruitTix()-n;const bid=++STATS.rbatch,pool=RECRUIT_POOL(),results=[];
 for(let i=0;i<n;i++){
  const key=pool[Math.min(pool.length-1,Math.floor(rrand()*pool.length))];
  const vk=Object.keys(VARIANTS).find(v=>VARIANTS[v].of===key&&VARIANTS[v].rate>0),variant=vk&&rrand()<VARIANTS[vk].rate?vk:null;
  const dup=ownedPerson(key),id=makeHero(key,{variant,bid});results.push(recruitSnap(id,bid,i,dup))}
 // 다음 출진·정산 전에 장수를 내보내도 최초 10명 달성을 놓치지 않도록 모집과 같은 heroTx에서 기록한다.
 if(ownedCount()>=10)grantItems(FIRST_NAME.heroes10,ITEM_CFG.firsts.heroes10,'first:heroes10');
 STATS.pulls+=n;STATS.rlog.push({bid,at:Date.now(),n,seen:false,results});pruneRecruitLog();
 const out={bid,results:results.map(copyRes),tixLeft:recruitTix()};
 hev('recruit:result',{bid,results:results.map(copyRes),tixLeft:out.tixLeft}); /* 신호는 반환값과도 따로 복사한다(받는 쪽이 고쳐도 서로 영향이 없다) */results.forEach(x=>hev('hero:gain',{id:x.id,key:x.key,variant:x.variant,grade:x.grade,iv:{...x.iv},dup:x.dup,bid}));
 return out}
// 이름 주의: recruit 는 징병(150-forts.js)이 이미 쓰고 있어 모집은 recruitDraw 다
function recruitDraw(n){const out=heroTx(()=>_recruitDraw(n));
 if(!out&&!heroErr)heroErr=recruitWhy;return out||false}
// 결과 화면을 다 봤다고 기록한다. 이미 본 묶음이거나 없는 묶음이면 아무 일도 없다
function recruitSeen(bid){const b=STATS.rlog.find(x=>x.bid===bid);if(!b||b.seen)return true;
 return !!heroTx(()=>{b.seen=true;pruneRecruitLog();hev('recruit:seen',{bid});return true})}
const copyBatch=b=>({bid:b.bid,at:b.at,n:b.n,seen:b.seen,results:b.results.map(copyRes)});
const recruitPending=()=>shownBatches().filter(b=>!b.seen).map(copyBatch);
const recruitLog=()=>shownBatches().map(copyBatch);
const recruitInfo=()=>({tix:recruitTix(),pulls:STATS.pulls,cap:RECRUIT_CFG.cap,owned:ownedCount(),unseen:shownBatches().filter(b=>!b.seen).length,holding:!!rcHidden(),unseenCap:RECRUIT_CFG.unseenCap,
 rates:{s:IV.pMax,other:(1-IV.pMax)/IV.others,variant:Object.fromEntries(Object.keys(VARIANTS).filter(v=>VARIANTS[v].rate>0).map(v=>[v,VARIANTS[v].rate]))},pool:RECRUIT_POOL()});
// 잠금과 내보내기
function setLock(id,on){if(!isOwned(id))return false;return !!heroTx(()=>{R[id].lock=!!on;return true})}
// 내보낼 수 없는 이유. 없으면 ''
function releaseBlock(id){const r=R[id];if(!r?.owned)return'보유하지 않은 장수입니다.';if(r.lock)return'잠긴 장수입니다.';
 if(id===r.key&&GENS[r.key].recruit.type==='start')return'처음부터 함께한 장수는 내보낼 수 없습니다.';
 if(W&&!W.over){if(W.used?.[id])return'이번 시간에 움직인 장수입니다.';if(W.injured?.[id])return'부상 중인 장수입니다.';if(W.cities?.some(c=>c.gov===id))return'태수로 임명된 장수입니다.'}
 return''}
let releaseWhy='';
function releaseHero(id){releaseWhy=releaseBlock(id);if(releaseWhy){heroErr=releaseWhy;return false}
 return !!heroTx(()=>{const key=R[id].key;
  if(id===key){const d=defaultR(key);Object.keys(R[key]).forEach(f=>delete R[key][f]);Object.assign(R[key],d,{owned:false,gone:true});normR(key);normInst(key)}   // 인물 칸은 남기고 비운다. gone: 이 id 는 다시 쓰지 않는다
  else delete R[id];
  if(W?.hs)delete W.hs[id];hev('hero:release',{id,key});return true})}
expose({unconfirmedHero,RECRUIT_CFG,recruitDraw,recruitSeen,recruitPending,recruitLog,recruitInfo,setLock,releaseHero,releaseBlock,normStats,set recruitRng(f){rrand=f||Math.random},get recruitWhy(){return recruitWhy}});
