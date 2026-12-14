/* ---- governors (태수) & auto administration ---- */
const OFFICERS={
 xunyu:{name:'순욱',h:'순',c:'#4f5f94',spec:'gold',desc:'문관 · 시장 수입 +30%',pol:'bal'},
 zhangzhao:{name:'장소',h:'소',c:'#6a7444',spec:'food',desc:'문관 · 농업 생산 +30%',pol:'food'},
 liubei:{name:'유비',h:'유',c:'#2f7560',spec:'calm',desc:'문관 · 민심 목표 +10, 민심 회복 2배',pol:'calm'},
};
GENS.liubei.officer=OFFICERS.liubei; // 유비는 문관과 전투 장수가 같은 인물
const POLICY={
 bal:{n:'균형 발전',d:'식량·금화 +8%. 가장 낮은 농장·시장·관청부터 올린다.'},
 food:{n:'식량 우선',d:'식량 +20%. 농장을 올리고, 보급망 비축이 85%를 넘으면 창고를 늘린다.'},
 mil:{n:'군사 강화',d:'금화 -10%. 민심 45 이상·인구 60% 이상이면 징병, 아니면 병영·성벽.'},
 calm:{n:'민심 안정',d:'민심 목표 +8, 금화 -15%. 민심 55 미만이면 구휼, 아니면 관청.'},
};
const GOV_KEYS=()=>[...new Set([...Object.keys(OFFICERS),...ORDER.filter(k=>R[k].owned&&!unconfirmedHero(k))])];
const govName=k=>OFFICERS[k]?.name||heroOf(k)?.name||'';
const govMedal=k=>OFFICERS[k]?medalRaw(OFFICERS[k].h,OFFICERS[k].c):medal(k);
const govDesc=k=>OFFICERS[k]?OFFICERS[k].desc:`무장 Lv${R[k].lv} · 자동 전투 수비 +15%, 방침 효과 70%`;
const govOf=k=>W.cities.find(c=>c.owner===0&&c.gov===k);
const govAway=c=>c.gov&&heroOf(c.gov)?(W.used[c.gov]?'출진 중':W.injured[c.gov]?`부상 ${W.injured[c.gov]}시간`:''):'';
function govActive(c){return!!(c&&c.owner===0&&c.gov&&!govAway(c))}
function polMul(c,kind){
 if(!W||!govActive(c))return 1;const k=OFFICERS[c.gov]?1:.7,p=c.policy||'bal',sp=OFFICERS[c.gov]?.spec;let m=1;
 if(kind==='food'){if(p==='bal')m+=.08*k;if(p==='food')m+=.2*k;if(sp==='food')m+=.3}
 else{if(p==='bal')m+=.08*k;if(p==='mil')m-=.1;if(p==='calm')m-=.15;if(sp==='gold')m+=.3}
 return m}
function moraleBonus(c){if(!govActive(c))return 0;return(c.policy==='calm'?8*(OFFICERS[c.gov]?1:.7):0)+(OFFICERS[c.gov]?.spec==='calm'?10:0)}
const govDefMul=c=>govActive(c)&&heroOf(c.gov)?1.15:1;
// 턴 종료 때 태수가 할 일 하나. 부작용 없이 계획만 돌려주고, run()이 실제로 실행한다.
function govPlan(c){
 if(!govActive(c))return null;
 const p=c.policy||'bal',room=W.gold-(W.reserve??800),sp=supply(c.id);
 const relief=(lb,need)=>sp.stock>=need?{label:lb,food:600,run:()=>{if(!takeFood(c.id,600))return false;c.morale=Math.min(100,c.morale+15);if(c.morale>=15)c.rebel=0}}:null;
 const build=k=>{if(!k||c.b[k]>=5)return null;const cost=bCost(c.b[k]+1),n=BLD.find(x=>x[0]===k)[1];
  return cost>room?{label:`${n} Lv${c.b[k]+1} (금화 비축선에 막혀 대기)`,wait:true}:{label:`${n} Lv${c.b[k]+1} 건설`,cost,run:()=>{if(W.gold-cost<(W.reserve??800))return false;W.gold-=cost;c.b[k]++}}};
 const lowest=ks=>ks.filter(k=>c.b[k]<5).sort((a,b)=>c.b[a]-c.b[b])[0];
 if(c.morale<20||c.rebel>0){const r=relief('긴급 구휼',600);if(r)return r}
 // 보급망 식량이 12시간 안에 바닥나면 방침보다 농장이 먼저다.
 if(sp.net<0&&sp.eta<12&&c.b.farm<5)return build('farm');
 if(p==='calm')return(c.morale<55&&relief('구휼',1200))||build('office');
 if(p==='food')return build(sp.stock>sp.cap*.85&&c.b.store<5?'store':c.b.farm<5?'farm':'store');
 if(p==='mil'){const n=recBatch(c),g=Math.round(n*.6),f=Math.round(n*.4);
  if(c.morale>=45&&c.pop>=SIZE[c.size].pop*.6&&g<=room&&sp.stock>=f+300&&sp.net-foodUse({troops:n})>=0)return{label:`징병 +${fmt(n)}`,cost:g,food:f,run:()=>{if(!takeFood(c.id,f))return false;W.gold-=g;c.troops+=n;c.training+=n;c.pop=Math.max(2000,c.pop-n*4);c.morale=Math.max(0,c.morale-5)}};
  return build(lowest(['barracks','wall']))}
 return build(lowest(['farm','market','office']));
}
function govStep(){
 const done=[];
 const cs=mine().filter(govActive).sort((a,b)=>(a.morale<20||a.rebel?0:1)-(b.morale<20||b.rebel?0:1)||(b.id===W.capital)-(a.id===W.capital));
 for(const c of cs){const pl=govPlan(c);if(pl&&pl.run&&pl.run()!==false)done.push(`${c.name} ${pl.label}`)}
 if(done.length)log('태수 내정 · '+done.join(' · '),'g');
 return done;
}
function setGov(c,k){
 if(k&&unconfirmedHero(k))return false;
 const prev=k&&govOf(k);if(prev&&prev!==c){prev.gov=null;log(`${govName(k)}이(가) ${prev.name}에서 ${c.name}(으)로 옮겼습니다.`)}
 c.gov=k||null;if(k)c.policy=OFFICERS[k]?.pol||(c.policy||'mil');
}
function govModal(c){
 const keys=GOV_KEYS();
 const row=k=>{const at=govOf(k),inj=heroOf(k)&&W.injured[k];return`<div class="cand ${c.gov===k?'cur':''} ${inj?'off':''}" data-g="${k}">${govMedal(k)}<div><b>${govName(k)}</b> <small>${govDesc(k)}</small>${heroOf(k)?'<br><small>출진하거나 부상당하면 그 시간 동안 태수 효과가 멈춘다</small>':''}</div><small>${c.gov===k?'현재 태수':at?`${at.name} 태수`:inj?`부상 ${inj}시간`:'대기'}</small></div>`};
 return modal(`${c.name} 태수 임명`,`<p class="sub">문관은 출진하지 않아 늘 자리를 지킨다. 무장은 전투에 쓰면 그동안 내정이 멈춘다.</p>${keys.map(row).join('')}`,c.gov?['닫기','해임']:['닫기'],{onOpen:b=>{
  b.querySelectorAll('.cand').forEach(el=>el.onclick=()=>{if(el.classList.contains('off'))return;const k=el.dataset.g;if(c.gov!==k){setGov(c,k);log(`${c.name} 태수로 ${govName(k)}을(를) 임명했습니다.`,'g')}b.querySelector('.mbtns button').click()});
 }}).then(i=>{if(i===1){log(`${c.name} 태수 ${govName(c.gov)}을(를) 해임했습니다.`);c.gov=null}renderWorldUI()});
}
function supply(id){const cp=compOf(id);const cs=cp.map(i=>W.cities[i]);const stock=cs.reduce((a,c)=>a+c.food,0);const net=cs.reduce((a,c)=>a+foodProd(c)-foodUse(c),0);const cap=cs.reduce((a,c)=>a+foodCap(c),0);return{cp,stock,net,cap,eta:net<0?stock/(-net):Infinity}}
function takeFood(id,amt){const cs=compOf(id).map(i=>W.cities[i]);const tot=cs.reduce((a,c)=>a+c.food,0);if(tot<amt)return false;cs.forEach(c=>c.food-=amt*(c.food/tot));return true}
function isolated(c){if(c.owner!==0)return false;const cap=W.cities[W.capital];if(!cap||cap.owner!==0)return false;return!compOf(cap.id).includes(c.id)}
function counts(){const n={};W.cities.forEach(c=>n[c.owner]=(n[c.owner]||0)+1);return n}
function allied(o){return W.alliance&&W.alliance.with===o}

