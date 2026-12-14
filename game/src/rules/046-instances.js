/* ---- 장수 개체 rev3 (rev3: makeHero 분리, 초기값 확률 확정, 변종 rate · rev2, GPT 교차 검증 반영: 등급 = +10% 능력치 개수, 최고값 잠금, 변경 기록 heroTx, 보유 번호 · STEP 1 데이터 통합) · docs/STEP0_장수개체_설계.md ----
   같은 인물을 여러 개체로 가진다. R 은 "개체 id → 개체" 표다. 인물의 첫 개체는 id 가 장수 키와 같고(예전 저장 그대로),
   둘째부터 '키#번호' 다. 인물 정보는 heroOf(id) 한 곳에서 얻는다(인물 + 변종).
   개체 초기값(iv)은 뽑기 능력치 4종의 편차이고, 레벨·능력치 점수(성장)와는 곱으로만 만난다.
   등급 기준은 저장소 주인이 확정했다(2026-12-13). 확률과 변종 값은 초안이다. */
const IV={keys:['pow','ldr','int','agi'],name:{pow:'무력',ldr:'통솔',int:'지력',agi:'민첩'},min:-.10,max:.10,step:.01,
 // rev2 확정(저장소 주인): +10%(최대)인 능력치 한 개당 S 하나. S 가 없으면 네 편차의 합이 0 이상 A, 음수 B (체험판과 통일)
 pMax:.10,others:20,                                           // rev3 확정: 한 칸이 +10% 일 확률 10%, 나머지 20개 값(-10%~+9%)은 같은 확률(각 4.5%)
 legacyFree:true};                                            // 예전 저장의 장수에게도 무료 재설정을 준다 (초안)
// 변종: 인물의 값 중 적힌 칸만 덮어쓴다. 기술 이름 '천뢰결계'는 GPT 체험판과 맞췄다. 공격·방어·기술 효과 수치는 Claude 임시값이다.
const VARIANTS={
 lubu_mage:{of:'lubu',rate:.05,name:'마법사 여포',   // rate: 모집으로 이 인물을 얻을 때 변종일 확률 (조건 영입에서는 나오지 않는다)
  cls:'str',atk:92,def:64,mv:4,rng:2,vis:5,rare:true,draft:true,
  sk:{name:'천뢰결계',type:'area',range:4,shape:'sq',r:1,cost:85,mul:1.25,burn:0,desc:'거리 4 이내 3×3칸의 모든 적에게 벼락을 내린다'}},
};
const pkOf=id=>R?.[id]?.key||(typeof id==='string'?id.split('#')[0]:id);        // 개체 id → 인물 키
const _hv={};
function heroOf(id){const pk=pkOf(id),g=GENS[pk];if(!g)return undefined;const v=R?.[id]?.variant;if(!v||!VARIANTS[v])return g;
 return _hv[v]||(_hv[v]=Object.assign({},g,VARIANTS[v],{stats:VARIANTS[v].stats||null,officer:null}))}
const isOwned=id=>!!R[id]?.owned;
const heroIds=()=>Object.keys(R).filter(isOwned).sort((a,b)=>(ORDER.indexOf(pkOf(a))-ORDER.indexOf(pkOf(b)))||((R[a].seq||0)-(R[b].seq||0))); // 보유 개체 (인물 순, 얻은 순)
const ivZero=()=>({pow:0,ldr:0,int:0,agi:0});
const ivRound=x=>Math.round(clamp(x,IV.min,IV.max)/IV.step)*IV.step;
const ivClean=v=>{const o=ivZero();IV.keys.forEach(s=>o[s]=Math.round(ivRound(+v?.[s]||0)*100)/100);return o};
let rrand=Math.random;   // 모집·초기 능력치용 무작위. 전투용 씨앗과 따로 쓴다 (시험에서는 바꿔 끼운다)
const ivRandom=()=>rrand()<IV.pMax?IV.max:Math.round((IV.min+Math.min(IV.others-1,Math.floor(rrand()*IV.others))*IV.step)*100)/100;
const ivOf=(id,s)=>R[id]?.iv?.[s]||0;
const ivIsMax=v=>v>=IV.max-1e-9;
const ivMaxCount=id=>IV.keys.filter(s=>ivIsMax(ivOf(id,s))).length;        // +10% 인 능력치 수
const ivGrade=v=>ivIsMax(v)?'S':v>=-1e-9?'A':'B';                            // 능력치 한 칸의 등급
function gradeOf(id){const n=ivMaxCount(id);if(n)return'S'.repeat(n);return IV.keys.reduce((a,s)=>a+ivOf(id,s),0)>=-1e-9?'A':'B'}
// 저장 값 보정 (개체 칸). normR 뒤에 부른다.
function normInst(id){const r=R[id];if(!r)return;r.key=GENS[r.key]?r.key:pkOf(id);if(r.variant&&VARIANTS[r.variant]?.of!==r.key)r.variant=null;r.variant=r.variant||null;
 const fresh=!r.iv;r.iv=ivClean(r.iv);if(!r.ivFree){r.ivFree={};IV.keys.forEach(s=>r.ivFree[s]=fresh?(IV.legacyFree?1:0):0)}
 if(r.ivPend&&!IV.keys.includes(r.ivPend.stat))r.ivPend=null;r.ivPend=r.ivPend||null;
 if(!r.seq&&r.owned){STATS.hseq=(STATS.hseq||0)+1;r.seq=STATS.hseq}r.seq=r.seq||0;return r} // seq: 얻은 순서 번호. 화면의 보유 번호(정렬과 무관, 다시 쓰지 않음)
// 개체를 얻는다. 그 인물의 첫 개체면 id = 키, 아니면 '키#번호'. opt: {variant, iv}
const ownedPerson=key=>Object.keys(R).some(id=>R[id].owned&&pkOf(id)===key);
// 저장하지 않고 이벤트도 내지 않는 내부 함수. 메모리에 개체를 만들고 id 를 돌려준다. opt: {variant, iv, bid}
function makeHero(key,opt={}){
 if(!GENS[key])return null;const variant=opt.variant&&VARIANTS[opt.variant]?.of===key?opt.variant:null;
 STATS.hseq=(STATS.hseq||0)+1;const first=!R[key]?.owned&&!R[key]?.gone;const id=first?key:`${key}#${STATS.hseq}`;   // 내보낸 첫 개체의 id 는 다시 쓰지 않는다
 const base=first&&R[key]?R[key]:defaultR(key);R[id]=base;base.owned=true;base.key=key;base.variant=variant;base.seq=STATS.hseq;if(opt.bid)base.bid=opt.bid;
 base.iv=ivClean(opt.iv||Object.fromEntries(IV.keys.map(s=>[s,ivRandom()])));base.ivFree=Object.fromEntries(IV.keys.map(s=>[s,1]));base.ivPend=null;
 normR(id);normInst(id);return id}
// 조건 영입용: 개체 하나를 만들고 저장하고 알린다. 모집은 048-recruit.js 의 recruit 가 makeHero 를 직접 쓴다.
function addHero(key,opt={}){const dup=ownedPerson(key),id=makeHero(key,opt);if(!id)return null;const r=R[id];
 saveRoster();BEV.emit('hero:gain',{id,key,variant:r.variant,grade:gradeOf(id),iv:{...r.iv},dup});return id}
// 초기 능력치 재설정: 능력치마다 무료 1회, 그 뒤는 재설정권. 새 값은 바로 '대기 중'으로 저장하고, 유지/적용을 고른다.
const ivTix=()=>STATS.ivTix||0;
function _ivRoll(id,stat,forced){const r=R[id];if(!isOwned(id)||!IV.keys.includes(stat)||r.ivPend)return null;
 if(ivIsMax(r.iv[stat]))return null;   // 최고값(+10%)은 잠근다. 무료 기회도 재설정권도 쓰지 않는다
 if(r.ivFree[stat])r.ivFree[stat]=0;else if(ivTix()>=1)STATS.ivTix=ivTix()-1;else return null;
 r.ivPend={stat,old:r.iv[stat],value:forced!=null?Math.round(ivRound(forced)*100)/100:ivRandom()};
 hev('hero:iv',{id,stat,old:r.ivPend.old,value:r.ivPend.value,applied:null});return{...r.ivPend}}
const ivRoll=(...a)=>heroTx(()=>_ivRoll(...a));
function _ivDecide(id,accept){const r=R[id];if(!r?.ivPend)return false;const p=r.ivPend;if(accept)r.iv[p.stat]=p.value;r.ivPend=null;
 hev('hero:iv',{id,stat:p.stat,old:p.old,value:p.value,applied:!!accept});return true}
const ivDecide=(...a)=>heroTx(()=>_ivDecide(...a));
// 화면이 쓰는 창구 (docs/STEP0_장수개체_설계.md 7장). 화면은 내부 값을 직접 읽지 않고 이것만 쓴다.
function heroView(id){const r=R[id],g=heroOf(id);if(!r||!g||!r.owned||unconfirmedHero(id))return null;const sk=heroSkill(id),st=W?heroStatus(id):null,a=r.awk||0;
 const stats={};STAT_KEYS.forEach(s=>stats[s]={name:STAT_NAME[s],base:baseStats(id)[s]+awkBase(id),pts:r.pts[s],value:statRaw(id,s),eff:statEff(id,s),text:statText(id,s)});
 const tinfo=(t,n)=>({key:t,name:TRAITS[t].name,cat:TRAITS[t].cat,lv:n,max:TRAITS[t].v.length});
 return{id,key:r.key,name:g.name,variant:r.variant,variantName:r.variant?VARIANTS[r.variant].name:null,rare:!!g.rare,grade:gradeOf(id),cls:g.cls,clsName:CLS[g.cls].n,art:r.variant||r.key,
  lv:r.lv,exp:r.exp,expNeed:r.lv>=GROW.maxLv?0:expNeed(r.lv),maxLv:GROW.maxLv,
  no:r.seq,lock:!!r.lock,bid:r.bid||null,canRelease:!releaseBlock(id),iv:{...r.iv},ivGrade:Object.fromEntries(IV.keys.map(s=>[s,ivGrade(r.iv[s])])),ivLocked:Object.fromEntries(IV.keys.map(s=>[s,ivIsMax(r.iv[s])])),ivName:{...IV.name},ivFree:{...r.ivFree},ivPending:r.ivPend?{...r.ivPend}:null,
  stats,free:r.free,
  power:{atk:Math.round(g.atk*lvMul(id)*growOf(id,'atk')),def:Math.round(g.def*lvMul(id)*growOf(id,'def')),mv:g.mv+traitVal(id,'march'),rng:g.rng,vis:g.vis+traitVal(id,'scout')},
  skill:{name:sk.name,desc:sk.desc,cost:sk.cost,mul:sk.mul||null},
  traits:[...new Set(r.traits)].map(t=>({...tinfo(t,traitLv(id,t)),desc:TRAITS[t].d(traitVal(id,t))})),picks:traitPicks(id),
  offer:traitOffer(id).map(t=>({...tinfo(t,traitLv(id,t)),nextLv:traitLv(id,t)+1,desc:TRAITS[t].d(TRAITS[t].v[traitLv(id,t)])})),
  awk:a,awkReady:awkReady(id),awkNext:a<AWK.lv.length?{lv:AWK.lv[a]}:null,
  status:st?{code:st.code,label:st.label,fat:hs(id).fat||0}:null}}
const heroList=()=>heroIds().filter(id=>!unconfirmedHero(id)).map(heroView); // 저장 확인 중인 모집의 개체는 확정 뒤에 보인다(048-recruit.js)
const items=()=>({resetTix:resetTix(),rerollTix:rerollTix(),awkItem:awkItems(),ivTix:ivTix()});
expose({IV,VARIANTS,heroOf,pkOf,heroIds,gradeOf,addHero,ivRoll,ivDecide,heroView,heroList,items});
