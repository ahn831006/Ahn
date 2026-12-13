/* ---- 장수 RPG 성장 rev3 (rev3: 개체 초기값·변종 반영, hero:levelup 이벤트 · rev2: 특성·각성 연결, 초기화권이 특성도 되돌림) · docs/장수성장_설계.md ----
   능력치 6종을 기존 atk·def 위에 얹는다. 수치는 GROW 한 곳. 특성·각성은 2단계에서 넣는다(자리만 저장). */
const STAT_KEYS=['str','agi','vit','ldr','int','foc'];
const STAT_NAME={str:'힘',agi:'민첩',vit:'체력',ldr:'통솔',int:'지력',foc:'집중'};
const STAT_DESC={str:'보병·기병·궁병의 공격',agi:'기습·측면·후방 공격의 추가 피해',vit:'출진·방어 피로 누적 감소',ldr:'부대 방어, 전투 시작 사기',int:'책사·의원의 공격과 회복량',foc:'필살기 기력 회복'};
const GROW={maxLv:100,perLv:3,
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
 if(r.free==null)r.free=Math.max(0,(r.lv-1)*GROW.perLv-used);r.traits=(r.traits||[]).filter(t=>TRAITS[t]);r.awk=clamp(r.awk|0,0,AWK.lv.length);r.rr=r.rr||0;return r}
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
// 화면에 보여 줄 능력치 효과 글
function statText(k,s){const e=statEff(k,s),p=x=>(x*100).toFixed(1)+'%';
 return s==='vit'?`피로 누적 -${p(1-growOf(k,'fat'))}`:s==='foc'?`기력 회복 +${p(GROW.mpRate*e)}`:s==='ldr'?`방어 +${p(GROW.rate*e)} · 시작 사기 +${growOf(k,'mor')}`:s==='agi'?`추가 피해 +${p(GROW.rate*e)}`:s==='int'?`책사·의원 공격·회복 +${p(GROW.rate*e)}`:`물리 병종 공격 +${p(GROW.rate*e)}`}
function allocStat(k,s,n=1){const r=R[k];n=Math.min(n|0,r.free);if(!STAT_KEYS.includes(s)||n<=0)return 0;r.pts[s]+=n;r.free-=n;saveRoster();return n}
// 자동 배분: 병종 틀(초기값)의 비율대로 남은 점수를 나눈다
function autoAlloc(k){const r=R[k];let n=r.free;if(n<=0)return 0;const b=baseStats(k),sum=STAT_KEYS.reduce((a,s)=>a+b[s],0);
 const parts=STAT_KEYS.map(s=>({s,x:n*b[s]/sum}));parts.forEach(p=>p.n=Math.floor(p.x));let left=n-parts.reduce((a,p)=>a+p.n,0);
 [...parts].sort((a,b2)=>(b2.x-b2.n)-(a.x-a.n)).slice(0,left).forEach(p=>p.n++);parts.forEach(p=>r.pts[p.s]+=p.n);r.free=0;saveRoster();return n}
// 재배분: 유료 아이템(초기화권)을 1장 쓴다. 능력치와 특성을 함께 되돌린다(rev2). 각성은 그대로. 얻는 길(상점)은 아직 없다.
const resetTix=()=>STATS.resetTix||0;
function resetStats(k){const r=R[k];const used=STAT_KEYS.reduce((a,s)=>a+r.pts[s],0);if(resetTix()<1||(used<=0&&!r.traits.length))return false;STATS.resetTix=resetTix()-1;STAT_KEYS.forEach(s=>r.pts[s]=0);r.free+=used;r.traits=[];saveRoster();return true}
const expNeed=lv=>lv*120;
function gainExp(k,n){const r=R[k];if(!r)return false;if(r.lv>=GROW.maxLv){r.exp=0;return false}r.exp+=Math.round(n*(1+traitVal(k,'train')));let up=false;
 while(r.lv<GROW.maxLv&&r.exp>=expNeed(r.lv)){r.exp-=expNeed(r.lv);r.lv++;r.free=(r.free||0)+GROW.perLv;up=true}
 if(up)BEV.emit('hero:levelup',{id:k,lv:r.lv,free:r.free,picks:traitPicks(k),awkReady:awkReady(k)});
 if(r.lv>=GROW.maxLv)r.exp=0;return up}
expose({GROW,STAT_KEYS,effPts,statEff,growOf,allocStat,autoAlloc,resetStats,gainExp,lvMul,normR});
