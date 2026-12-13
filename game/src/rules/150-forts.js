/* ---- 방어 시설 rev1 · docs/방어시설_설계.md ----
   성마다 c.forts={tower,bastion}. 내정에서 미리 짓는다. 어느 성에나 지을 수 있고 AI도 짓는다.
   방어탑: 성문 하나에 한 기. 매 라운드 그 성문 근처의 공격 측 한 부대를 쏜다. 성문이 부서지면 함께 무너진다.
   보루: 설계도 1장이 필요하다. 관청과 그 주변 1칸에 선 수비 측 부대의 방어가 오른다. 성을 빼앗기면 부서진다.
   설계도는 STATS.bp 에 영구 보관한다(전장 건물은 시즌마다 초기화되므로 시즌마다 다시 쓴다). */
const FORT={tower:{n:'방어탑',cost:500,max:2,rng:4,dmg:90,auto:.08},bastion:{n:'보루',cost:900,max:1,bp:1,def:.3,auto:.15}};
const BP={city:.15,boss:1,rank1:1}; // 설계도 획득: 성 점령 시 확률, 장각 토벌, 시즌 1위
const GATE_SIZE={s:1,m:1.15,l:1.3,c:1.5}; // 성 규모별 성문 내구 배율
const fortsOf=c=>c.forts||(c.forts={tower:0,bastion:0});
const bpCount=()=>STATS.bp||0;
const fortMul=c=>1+FORT.tower.auto*fortsOf(c).tower+FORT.bastion.auto*fortsOf(c).bastion;
const fortText=c=>{const f=fortsOf(c);return[f.tower?`방어탑 ${f.tower}`:'',f.bastion?'보루':''].filter(Boolean).join(' · ')};
// 지을 수 없으면 이유를, 지을 수 있으면 '' 를 돌려준다
function fortBlock(c,k){const d=FORT[k],f=fortsOf(c);
 if(c.owner!==0)return'내 성이 아님';if(f[k]>=d.max)return'더 지을 수 없음';if(d.bp&&bpCount()<d.bp)return'설계도 없음';if(W.gold<d.cost)return'금화 부족';return''}
function buildFort(c,k){if(fortBlock(c,k))return false;const d=FORT[k];W.gold-=d.cost;if(d.bp){STATS.bp=bpCount()-d.bp;saveRoster()}fortsOf(c)[k]++;
 log(`${c.name}에 ${josa(d.n,'을','를')} 지었습니다.${d.bp?` 남은 설계도 ${bpCount()}장`:''}`,'g');return true}
function gainBlueprint(n,why){STATS.bp=bpCount()+n;saveRoster();log(`${why} 설계도 ${n}장을 얻었습니다. (보유 ${bpCount()}장)`,'g')}
// 성 주인이 바뀔 때: 보루는 부서지고 방어탑은 남은 수만큼 넘어간다
function fortsFall(c,towersLeft){const f=fortsOf(c);f.bastion=0;f.tower=Math.max(0,Math.min(f.tower,towersLeft))}
// 전투 중: 수비 측은 방어전이면 아군(p), 공성전이면 적(e)
const defSide=()=>B.cfg.kind==='defense'?'p':'e';
const bastionMul=d=>B.bastion&&B.office&&d.side===defSide()&&man(d.x,d.y,B.office[0],B.office[1])<=1?1+FORT.bastion.def:1;
const towersAlive=()=>(B.towers||[]).filter(t=>B.gates[t.gate]&&B.gates[t.gate].hp>0);
function towerFire(){
 for(const t of towersAlive()){const g=B.gates[t.gate];
  const tg=B.units.filter(u=>!u.dead&&u.side!==defSide()&&!(defSide()==='p'&&u.side==='a')&&man(u.x,u.y,g.x,g.y)<=FORT.tower.rng).sort((a,b)=>man(a.x,a.y,g.x,g.y)-man(b.x,b.y,g.x,g.y))[0];
  if(!tg)continue;B.fx.push({k:'ring',x:g.x,y:g.y,r:1,t0:now(),dur:500,c:'#f3d98f'});floatText(g.x,g.y,'방어탑 사격','#f3d98f',-20);BEV.emit('tower:fire',{gate:t.gate,x:g.x,y:g.y,target:uref(tg),dmg:FORT.tower.dmg});hurt(tg,FORT.tower.dmg)}}
function recruit(c){const n=recBatch(c),g=Math.round(n*.6),f=Math.round(n*.4);
 if(W.gold<g){log('금화가 부족합니다.','w');return}if(!takeFood(c.id,f)){log('보급망의 식량이 부족합니다.','w');return}
 W.gold-=g;c.troops+=n;c.training+=n;const heavy=c.pop<SIZE[c.size].pop*.6;c.pop=Math.max(2000,c.pop-n*4);c.morale=Math.max(0,c.morale-(heavy?12:5));
 log(`${c.name} 징병 +${fmt(n)} (다음 시간에 훈련 완료)${heavy?' · 일손 부족으로 민심 급락':''}`,heavy?'w':'');renderWorldUI()}
function wanderBox(c){const w=W.wander;const here=w.at===c.id;
 return `<div class="box"><h3>유랑군 · 병력 ${fmt(w.troops)} · 식량 ${fmt(w.food)}</h3>${here?'이곳 근처에 진을 치고 있습니다.':'유랑군 진영에서 이어진 성입니다.'}<div class="acts">
 ${here?`<button data-w="hunt" ${W.hunted?'disabled':''}>사냥 (병력 +350, 식량 +250)</button>`:`<button data-w="move">이곳으로 이동</button>`}
 ${c.owner!==0&&!allied(c.owner)&&w.troops>=200?`<button class="pri" data-w="atk">이 성 공격</button>`:''}</div><div class="sub" style="font-size:12px">매 시간 의병 150명이 합류합니다.</div></div>`}
function wanderAct(a,c){const w=W.wander;
 if(a==='hunt'){w.troops+=350;w.food+=250;W.hunted=true;log('사냥으로 병력과 식량을 모았습니다.','g')}
 else if(a==='move'){w.at=c.id;log(`유랑군이 ${c.name} 인근으로 이동했습니다.`)}
 else if(a==='atk'){sortie(c.id,null,true);return}
 renderWorldUI()}

