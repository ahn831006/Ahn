// 각성 화면 · 저장 성공 시 받은 awaken 신호에만 반응한다. 결과 화면에서는 값을 바꾸지 않는다.
function awBenefits(v,n){
 const boost=v.skill.mul?'필살기 위력 보너스 +'+Math.round(AWK.skMul[n]*100)+'%':'';
 if(n===2)return ['능력치 6종 각각 +'+AWK.base,'시작 사기 보너스 +'+AWK.mor];
 return [boost,n===1?'기력 소모 −'+AWK.skCost:'시작 기력 '+AWK.mp].filter(Boolean);
}
function awPanel(k){
 const v=heroView(k),a=v.awk,n=a+1,stock=items().awkItem,done=!v.awkNext;
 const ready=v.awkReady&&stock>0;
 const action=done?'모든 단계 완료':!v.awkReady?'Lv.'+v.awkNext.lv+' 필요':!stock?'아이템 1개 필요':n+'차 각성';
 return `<section class="awPanel" aria-label="각성 단계">
  <div class="awTitle"><strong>각성 ${a}/${AWK.lv.length}단계</strong><span>각성 아이템 <b>${stock}</b>개</span></div>
  <ol>${AWK.lv.map((lv,i)=>`<li class="${i<a?'earned':i===a?'next':''}"><b>${i<a?'✓':i+1}</b>Lv.${lv}</li>`).join('')}</ol>
  <div class="awOffer"><div><b>${done?a:n}차 효과</b>${awBenefits(v,done?a:n).map(s=>`<span>${s}</span>`).join('')}</div>
   ${done?'<strong>모든 단계 완료</strong>':`<button id="gAwk" ${ready?'class="pri"':'disabled'}>${action}${ready?'<small>아이템 1개 사용</small>':''}</button>`}</div>
  <details><summary>단계별 효과</summary>${AWK.lv.map((lv,i)=>`<p>${i+1}차 · ${awBenefits(v,i+1).join(', ')}</p>`).join('')}</details>
 </section>`;
}
// 팔각 문양과 64개의 눈금. 화면 크기가 바뀌어도 정사각형을 유지한다.
function awDial(){
 const repeat=(n,draw)=>Array.from({length:n},(_,i)=>`<g transform="rotate(${i*360/n})">${draw(i)}</g>`).join('');
 return `<svg viewBox="-160 -160 320 320" fill="none" stroke="currentColor" aria-hidden="true">
  <circle r="150"/><circle r="146" stroke-width=".5"/><circle r="121"/><circle r="94" stroke-dasharray="36 6 2 6"/>
  ${repeat(64,i=>`<path d="M0 -145V-${i%8===0?124:i%2?139:134}"/>`)}
  ${repeat(8,i=>`<path d="M-17 -116H17L10 -99H-10Z M0 -96L36 -85L68 -68L85 -36"/>
   ${[0,1,2].map(j=>`<path stroke-width="2" transform="translate(0 ${4*j})" d="${i&(1<<j)?'M-9 -112H9':'M-9 -112H-2M2 -112H9'}"/>`).join('')}
   <path d="M0 -157L4 -146L0 -134L-4 -146Z" fill="currentColor"/>`)}
 </svg>`;
}
// 2차는 별빛, 마지막 단계에는 양쪽에 금빛 깃을 펼친다.
function awCrest(n){
 if(n===1)return '';
 const path=n===2?'M33 46H72L99 39L78 49H51L40 55Z M68 40L73 36L75 27L77 36L83 40L77 42L75 50L73 42Z':
 'M32 48Q84 47 133 6Q124 33 75 44L102 40Q92 49 62 49L83 52Q72 58 50 52L29 51Z M75 36Q106 25 130 4Q111 15 93 18Z M54 54L73 58L65 60Z';
 return `<svg class="awCrest" aria-hidden="true" viewBox="-140 0 280 62" fill="currentColor">
  <path d="${path}"/><path transform="scale(-1 1)" d="${path}"/></svg>`;
}
function awShow(b,v,prior,back){
 const root=b.querySelector('.mbody'),n=v.awk,step=AWK.lv.length;
 const name=GENS[v.key].name,seal=v.variantName?.replace(name,'').trim()||v.clsName;
 const changes=[];
 const change=(name,old,now)=>changes.push(`<div><span>${name}</span><s>${old}</s><i>→</i><b>${now}</b></div>`);
 if(prior?.awk===n-1){
  if(prior.skill.mul!==v.skill.mul)change('필살기 위력',prior.skill.mul+'배',v.skill.mul+'배');
  if(prior.skill.cost!==v.skill.cost)change('기력 소모',prior.skill.cost,v.skill.cost);
  if(n===2)for(const stat of Object.keys(v.stats))change(v.stats[stat].name,prior.stats[stat].value,v.stats[stat].value);
 }
 const facts=n===2?['시작 사기 보너스 +'+AWK.mor]:n===3?['시작 기력 '+AWK.mp]:[];
 const sparks=Array.from({length:14+8*n},(_,i)=>`<i style="--angle:${i*137.5}deg;--dist:${100+i*43%160}px;--lag:${(i*37)%210}ms"></i>`).join('');
 const next=!v.awkNext?'모든 단계 완료':v.awkReady?(items().awkItem?'다음 단계 각성 가능':'다음 단계 아이템 필요'):'다음 각성 Lv.'+v.awkNext.lv;
 root.innerHTML=`<section class="hGrowth awScene" data-step="${n}" aria-label="각성 결과">
  <div class="awArt">
   ${hallArt(v)}
   <div class="awDial">${awDial()}</div>
   <div class="awBurst" aria-hidden="true"><em></em>${sparks}</div>
   <div class="awName"><strong>${name}</strong><span>${seal}</span></div>
   <div class="awInscription">${awCrest(n)}<div aria-hidden="true">${AWK.lv.map((_,i)=>`<i class="${i<n?'lit':''}"></i>`).join('')}</div>
    <strong role="status">${n}차 각성 완료</strong><small>${v.skill.name}　·　Lv.${v.lv}</small></div>
   <button type="button" id="awSkip">건너뛰기</button>
  </div>
  <div class="awReceipt"><div class="awTitle"><strong>각성 ${n}/${step}단계</strong><span>${next}</span></div>
   <div class="awChange ${n===2?'awSix':''}">${changes.join('')}</div>
   ${(changes.length?facts:awBenefits(v,n)).map(x=>`<div class="awBonus">${x}</div>`).join('')}
   <div class="awFoot"><small>남은 각성 아이템 ${items().awkItem}개</small><button class="pri" id="awDone">성장 화면으로</button></div>
  </div></section>`;
 const scene=root.querySelector('.awScene'),skip=scene.querySelector('#awSkip'),done=scene.querySelector('#awDone');
 const finish=()=>{
  if(!scene.isConnected||scene.classList.contains('settled'))return;
  scene.classList.add('settled');skip.hidden=true;done.disabled=false;
  if(document.activeElement===skip)done.focus({preventScroll:true});
 };
 b.scrollTop=0;
 done.onclick=()=>{back();b.scrollTop=0};
 skip.onclick=finish;
 done.disabled=true;
 if(matchMedia('(prefers-reduced-motion: reduce)').matches)finish();
 else{
  const receipt=scene.querySelector('.awReceipt');
  receipt.onanimationend=receipt.onanimationcancel=finish;
  // 스타일이 꺼지거나 애니메이션 이벤트를 받지 못하는 환경에서도 닫을 수 있다.
  if(!receipt.getAnimations?.().length)finish();
  else skip.focus({preventScroll:true});
 }
}
