/* ---- world economy per hour ---- */
function econ(){
 let gold=0;
 for(const cp of comps(0)){const cs=cp.map(i=>W.cities[i]);let stock=cs.reduce((a,c)=>a+c.food,0);const net=cs.reduce((a,c)=>a+foodProd(c)-foodUse(c),0);const cap=cs.reduce((a,c)=>a+foodCap(c),0);
  let nt=clamp(stock+net,0,cap);const starving=stock+net<=0;
  cs.forEach(c=>{c.food=nt*foodCap(c)/cap;c.starve=starving;if(starving){c.troops=Math.round(c.troops*.92);}});
  if(starving)log(`${cs.map(c=>c.name).join('·')} 보급망의 식량이 바닥났습니다. 병사가 이탈합니다.`,'w');}
 mine().forEach(c=>{gold+=goldProd(c);if(c.morale>50)c.pop=Math.min(SIZE[c.size].pop*1.1,c.pop*1.01+60)});
 W.gold+=Math.round(gold);
 W.fatigue=Math.max(0,W.fatigue-(W.sortied?1:4));
}
function moraleStep(ev){
 for(const c of mine()){
  const target=55+5*c.b.office+moraleBonus(c);let d=(target-c.morale)*.15;if(d>0&&govActive(c)&&OFFICERS[c.gov]?.spec==='calm')d*=2;const why=[];
  if(W.fatigue>40){d-=(W.fatigue-40)/8;why.push('전쟁 피로')}
  if(c.starve){d-=10;why.push('식량난')}
  if(c.pop<SIZE[c.size].pop*.55)why.push('과도한 징병');
  c.morale=clamp(c.morale+d,0,100);
  if(c.morale<30&&!c.warned){c.warned=true;log(`반란 조짐 · ${c.name} 민심 ${Math.round(c.morale)}${why.length?' ('+why.join(', ')+')':''}. 구휼하거나 출진을 쉬세요.`,'w')}
  if(c.morale>=40)c.warned=false;
  if(c.rebel>0){c.rebel--;if(c.rebel===0){loseCity(c,REBEL,900+Math.round(c.troops*.4),`${c.name}에서 반란군이 성을 차지했습니다!`);c.morale=40;continue}}
  if(c.morale<15&&c.rebel===0){c.rebel=3;ev.push({kind:'rebel',id:c.id})}
 }
}
async function rebellion(c){
 if(c.owner!==0)return;
 const i=await modal(`${c.name} 반란 발생`,`<p>민심이 ${Math.round(c.morale)}까지 떨어져 백성들이 들고일어났습니다. 3시간 안에 수습하지 못하면 반란군이 성을 차지합니다.</p>
  <p class="${W.fatigue>40?'bad':''}">전쟁 피로도 ${Math.round(W.fatigue)} · 식량 ${c.starve?'<span class="bad">바닥</span>':'있음'} · 인구 ${fmt(c.pop)}</p>`,
  ['구휼 (식량 800 → 민심 +30)','협상 (금화 900 → 민심 +20)','진압 (병력 25% 손실, 피로 +5)','나중에']);
 if(i===0){if(takeFood(c.id,800)){c.morale+=30;c.rebel=0;log(`${c.name} 구휼로 민심을 되찾았습니다.`,'g')}else{log('보급망의 식량이 부족합니다.','w')}}
 else if(i===1){if(W.gold>=900){W.gold-=900;c.morale+=20;c.rebel=0;log(`${c.name} 반란 세력과 협상했습니다.`,'g')}else log('금화가 부족합니다.','w')}
 else if(i===2){c.troops=Math.round(c.troops*.75);c.morale+=12;W.fatigue+=5;c.rebel=0;log(`${c.name} 반란을 진압했습니다. 민심은 여전히 불안합니다.`)}
 renderWorldUI();
}
