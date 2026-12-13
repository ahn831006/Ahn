/* ---- 특성과 각성 rev2 (rev2: 개체 id 기준, hero:trait 이벤트 · 장수 성장 2단계) · docs/특성각성_설계.md ----
   특성: 10레벨마다 세 후보 중 하나를 고른다. 같은 특성을 다시 고르면 강화된다(대부분 3단계, 100% → 160% → 200%).
   각성: 30·60·90레벨 + 각성 아이템. 수치는 모두 초안. 이름·설명 문구는 콘텐츠 담당이 다듬는다. */
const TR_STEP=[1,1.6,2];                                  // 강화 단계별 효과 배율
const tv=b=>TR_STEP.map(m=>Math.round(b*m*1000)/1000);     // 기본값 b 의 단계별 값
const pc=v=>Math.round(v*100)+'%';
const TRAITS={
 van:{name:'선봉',cat:'공격',v:tv(.10),d:v=>`1~2라운드 공격 +${pc(v)}`},
 chase:{name:'추격',cat:'공격',v:tv(.12),d:v=>`병력이 절반 아래인 적에게 피해 +${pc(v)}`},
 sur:{name:'기습 숙련',cat:'공격',v:tv(.20),d:v=>`기습·매복의 추가 피해 +${pc(v)}`},
 flank:{name:'측후방 숙련',cat:'공격',v:tv(.20),d:v=>`측면·후방의 추가 피해 +${pc(v)}`},
 combo:{name:'연격',cat:'공격',v:tv(10),d:v=>`연쇄 행동을 얻으면 기력 +${v}`},
 ranged:{name:'원거리 숙련',cat:'공격',v:tv(.10),d:v=>`반격받지 않는 거리에서 준 피해 +${pc(v)}`,ok:k=>['arc','str'].includes(heroOf(k).cls)},
 wall:{name:'철벽',cat:'방어',v:tv(.10),d:v=>`방어 명령 중 받는 피해 -${pc(v)}`},
 last:{name:'배수진',cat:'방어',v:tv(.15),d:v=>`병력 30% 아래에서 방어 +${pc(v)}`},
 guard:{name:'경계',cat:'방어',v:[.5,.65,.75],d:v=>`기습·매복으로 받는 추가 피해 -${pc(v)}`},
 terrain:{name:'지형 숙련',cat:'방어',v:tv(.10),d:v=>`숲·언덕에서 방어 +${pc(v)}`},
 disc:{name:'군기',cat:'사기',v:tv(.25),d:v=>`사기가 떨어지는 폭 -${pc(v)}`},
 inspire:{name:'고무',cat:'사기',v:[4,6,8],d:v=>`적을 격파하면 주변 아군 사기 +${v} 추가`},
 firm:{name:'불굴',cat:'사기',v:[1],d:()=>'사기 저하·동요 상태의 공격·방어 감소를 받지 않음'},
 scout:{name:'척후',cat:'지원',v:[1],d:()=>'시야 +1'},
 march:{name:'강행군',cat:'지원',v:[1],d:()=>'이동 +1',minLv:50},
 rest:{name:'휴식',cat:'지원',v:tv(.20),d:v=>`피로 누적 -${pc(v)}`},
 train:{name:'수련',cat:'지원',v:tv(.10),d:v=>`경험치 +${pc(v)}`},
 medit:{name:'명상',cat:'지원',v:[3,5,6],d:v=>`라운드마다 기력 +${v} 추가`},
 heal:{name:'의술',cat:'지원',v:tv(.15),d:v=>`회복량 +${pc(v)}`,ok:k=>heroOf(k).cls==='heal'},
 fire:{name:'화공 숙련',cat:'지원',v:[1,2],d:v=>`화염 지속 +${v}라운드`,ok:k=>!!heroOf(k).sk.burn},
};
const TRAIT_EVERY=10;
const AWK={lv:[30,60,90],skMul:[0,.10,.10,.25],skCost:10,base:5,mor:5,mp:60}; // skMul: 각성 단계별 필살기 위력 추가(누적값)
const traitLv=(k,t)=>(R[k]?.traits||[]).filter(x=>x===t).length;
const traitVal=(k,t)=>{const n=traitLv(k,t);return n?TRAITS[t].v[Math.min(n,TRAITS[t].v.length)-1]:0};
const traitMap=k=>{const m={};Object.keys(TRAITS).forEach(t=>{const v=traitVal(k,t);if(v)m[t]=v});return m};
const traitPicks=k=>Math.max(0,Math.floor(R[k].lv/TRAIT_EVERY)-R[k].traits.length);  // 아직 고르지 않은 선택 수
// 다음 선택에서 제시되는 세 후보. 장수·몇 번째 선택·다시 뽑은 횟수로 정해져, 껐다 켜도 같다.
function traitOffer(k){
 const r=R[k];if(traitPicks(k)<1)return[];const n=r.traits.length,pickLv=(n+1)*TRAIT_EVERY;
 const pool=Object.keys(TRAITS).filter(t=>{const d=TRAITS[t];return traitLv(k,t)<d.v.length&&(!d.ok||d.ok(k))&&(d.minLv||0)<=pickLv});
 let h=2166136261;for(const ch of `${k}|${n}|${r.rr||0}`){h^=ch.charCodeAt(0);h=Math.imul(h,16777619)>>>0}
 const next=()=>{h^=h<<13;h>>>=0;h^=h>>>17;h^=h<<5;h>>>=0;return h/4294967296};
 const out=[];while(out.length<3&&pool.length){out.push(pool.splice(Math.floor(next()*pool.length),1)[0])}return out}
function _pickTrait(k,t){if(!traitOffer(k).includes(t))return false;R[k].traits.push(t);hev('hero:trait',{id:k,trait:t,lv:traitLv(k,t)});return true}
const pickTrait=(...a)=>heroTx(()=>_pickTrait(...a));
// 유료 아이템 (얻는 길은 아직 없다): 다시 뽑기권 STATS.rerollTix, 각성 아이템 STATS.awkItem
const rerollTix=()=>STATS.rerollTix||0,awkItems=()=>STATS.awkItem||0;
function _rerollTraits(k){if(rerollTix()<1||traitPicks(k)<1)return false;STATS.rerollTix=rerollTix()-1;R[k].rr=(R[k].rr||0)+1;return true}
const rerollTraits=(...a)=>heroTx(()=>_rerollTraits(...a));
const awkReady=k=>R[k].awk<AWK.lv.length&&R[k].lv>=AWK.lv[R[k].awk];   // 레벨은 됐는가
function _awaken(k){if(!awkReady(k)||awkItems()<1)return false;STATS.awkItem=awkItems()-1;R[k].awk++;hev('awaken',{id:k,key:pkOf(k),name:heroOf(k).name,stage:R[k].awk});return true}
const awaken=(...a)=>heroTx(()=>_awaken(...a));
// 각성을 반영한 필살기 (부대마다 복사해서 쓴다)
function heroSkill(k){const g=heroOf(k),a=R[k].awk||0;if(!a)return g.sk;const sk={...g.sk,cost:Math.max(10,g.sk.cost-AWK.skCost)};if(sk.mul)sk.mul=Math.round(sk.mul*(1+AWK.skMul[a])*1000)/1000;return sk}
expose({dmgCalc:(a,d,m)=>dmgCalc(a,d,m),tac:(a,d)=>tac(a,d),traitMap,TRAITS,AWK,traitLv,traitVal,traitPicks,traitOffer,pickTrait,rerollTraits,awaken,awkReady,heroSkill});
