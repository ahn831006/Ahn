// GPT · 저장이 확정된 결과만 연출한다. 게임 난수, 저장과 이용권은 규칙 모듈에서 관리한다.
let grAudio=null;
function grCue(cue){
 if(!SND.on||SIM.fast||document.hidden||calmMap())return;
 try{
  const AC=window.AudioContext||window.webkitAudioContext;
  if(!AC)return;
  const a=grAudio??=new AC();
  if(a.state==='suspended')a.resume().catch(()=>{});
  const tone=(hz,to,span,gain,delay=0,type='sine')=>{
   const osc=a.createOscillator(),amp=a.createGain(),at=a.currentTime+delay;
   osc.type=type;osc.frequency.setValueAtTime(hz,at);osc.frequency.exponentialRampToValueAtTime(to,at+span);
   amp.gain.setValueAtTime(.0001,at);amp.gain.exponentialRampToValueAtTime(gain*SND.vol,at+.008);
   amp.gain.exponentialRampToValueAtTime(.0001,at+span);
   osc.connect(amp);amp.connect(a.destination);osc.start(at);osc.stop(at+span+.015);
  };
  if(cue==='wind'){tone(118,450,.48,.14);tone(90,48,.24,.45);return}
  if(cue==='beat'){tone(161,58,.17,.42);tone(950,370,.085,.12,0,'triangle');return}
  if(typeof cue==='number'){tone(220,84,.14,.24);tone([392,494,587][cue%3],392+cue*116,.31,.19);return}
  tone(180,44,.38,.55);tone(1510,760,.14,.11,0,'triangle');
  const notes=cue==='max'?[392,494,587,784,1175]:cue==='up'?[440,659,880]:[330,247];
  notes.forEach((hz,i)=>tone(hz,hz,.56,.18,.04+i*.065));
 }catch{} // 소리 장치가 없는 환경에서도 결과 선택은 유지한다.
}
function grValues(k){
 const r=R[k];
 return `<section class="grValues"><h3>초기 능력치</h3>
 <div class="grStock"><span>등급 <b>${gradeOf(k)}</b></span><span>각 항목 첫 재설정 무료</span><span>재설정권 ${ivTix()}장</span></div>
 ${IV.keys.map(stat=>{
  const v=r.iv[stat],pd=r.ivPend?.stat===stat?r.ivPend:null,free=r.ivFree[stat];
  const action=ivIsMax(v)?'<strong class="grTop">최고값</strong>':
   `<button data-iv="${stat}" ${!r.ivPend&&(free||ivTix())?'':'disabled'}>재설정${free?' (무료)':' · 1장'}</button>`;
  return `<div class="grRow" data-slot="${stat}">
   <div><b>${IV.name[stat]} ${hallPercent(v)}</b> ${hallRank(ivGrade(v))}</div>
   ${pd?`<strong>새 값 ${hallPercent(pd.value)}</strong><div class="grPending"><button data-ivd="1">새 값 적용</button><button data-ivd="0">기존 유지</button></div>`:action}
  </div>`;
 }).join('')}</section>`;
}
// 인장 두 조각이 벌어지며 실제 값 하나를 공개한다. 최고값과 일반값은 공개 전까지 같은 연출이다.
function grReveal(b,k,free,returnToGrowth){
 const v=heroView(k),p=v.ivPending;if(!p)return;
 const name=IV.name[p.stat],old=hallPercent(p.old),value=hallPercent(p.value);
 const max=ivIsMax(p.value),up=p.value>p.old,down=p.value<p.old;
 const ink=max?'#ffda77':up?'#82f7cf':down?'#ffb09a':'#c8d9f4';
 const caption=max?'최고값 달성':up?'능력치 상승':down?'기존 값이 더 높습니다':'기존 값과 동일합니다';
 const crest=`<span class="grStamp"><b>${name}</b></span>`;
 const dust=Array.from({length:32},(_,i)=>`<i style="--a:${i*137.5}deg;--dist:${72+i*37%64}%"></i>`).join('');
 const root=b.querySelector('.mbody');b.scrollTop=0;
 root.innerHTML=`<section class="grScene" data-phase="charge" aria-label="${name} 재설정">
  <div class="grHead">${medal(k)}<div><b>${v.name}</b><small>${name} 재설정</small></div><button id="grSkip">바로 공개</button></div>
  <div class="grTheatre">
   <div class="grWheel" aria-hidden="true">${awDial()}</div>
   <div class="grSeal" aria-hidden="true">${crest}${crest}</div>
   <div class="grDust" aria-hidden="true">${dust}</div>
   <div class="grScore" aria-live="polite"></div>
  </div>
  <div class="grFoot">
   <div class="grCaption" role="status">기운이 모입니다</div>
   <div class="grCompare"><span>기존 <b>${old}</b></span><i>→</i><span>새 값 <b>?</b></span></div>
   <small>${free?'무료 재설정 사용':'재설정권 1장 사용'}　·　남은 재설정권 ${ivTix()}장</small>
   <div class="grDecide"><button data-ivd="1" disabled>새 값 적용</button><button data-ivd="0" disabled>기존 유지</button></div>
   <button id="grLater" disabled>나중에 결정</button>
  </div>
 </section>`;
 const stage=root.firstElementChild,find=s=>stage.querySelector(s),skip=find('#grSkip');
 let opened=false,closed=false;
 const timers=[];
 const active=()=>!closed&&stage.isConnected&&!$('#modal').hidden;
 const later=(fn,ms)=>timers.push(setTimeout(()=>{if(active())fn()},ms));
 function open(quick){
  if(!active()||opened)return;
  opened=true;timers.forEach(clearTimeout);
  stage.classList.toggle('grStill',quick);
  stage.dataset.phase='open';stage.dataset.grade=ivGrade(p.value);
  stage.style.setProperty('--glow',ink);skip.hidden=true;
  find('.grScore').innerHTML=`<small>${name} · ${ivGrade(p.value)}등급</small><strong>${value}</strong>`;
  find('.grCaption').textContent=caption;
  find('.grCompare span:last-child b').textContent=value;
  find(up?'[data-ivd="1"]':'[data-ivd="0"]').classList.add('pri');
  if(!quick)grCue(max?'max':up?'up':'same');
  // 공개를 누른 손가락으로 유지 또는 적용까지 연달아 선택하지 않도록 한다.
  later(()=>stage.querySelectorAll('button').forEach(el=>el.disabled=false),quick?120:230);
  stage.tabIndex=-1;stage.focus({preventScroll:true});
 }
 function finish(decision){
  if(!active()||!opened)return;
  closed=true;timers.forEach(clearTimeout);
  returnToGrowth(decision,p.stat);
 }
 skip.onclick=()=>open(true);
 find('#grLater').onclick=()=>finish(null);
 stage.querySelectorAll('[data-ivd]').forEach(t=>t.onclick=()=>finish(t.dataset.ivd==='1'));
 stage.onkeydown=e=>{if(e.key==='Escape'){e.preventDefault();if(!opened)open(true);else finish(null)}};
 if(calmMap()){open(true);return}
 skip.focus({preventScroll:true});
 grCue('wind');
 [320,570,735].forEach(ms=>later(()=>grCue('beat'),ms));
 later(()=>open(false),1000);
}
function grTraitReveal(b){
 const deck=b.querySelector('.grTraits');if(!deck)return;
 const cards=Array.from(deck.querySelectorAll('.grTrait')),again=deck.querySelector('#gReroll'),skip=deck.querySelector('.grFast');
 deck.scrollIntoView({block:'center',behavior:'instant'});
 if(calmMap()||!cards.length)return;
 let done=false;
 const active=()=>!done&&deck.isConnected&&!$('#modal').hidden;
 function show(){
  if(!active())return;
  done=true;deck.classList.remove('grDealing');skip.hidden=true;
  again.inert=false;cards.forEach(c=>{c.inert=false;c.classList.remove('grTurn')});
 }
 deck.classList.add('grDealing');skip.hidden=false;skip.onclick=show;
 again.inert=true;grCue('wind');
 cards.forEach((c,i)=>{
  c.inert=true;
  setTimeout(()=>{if(active()){c.classList.add('grTurn');grCue(i)}},270+i*260);
 });
 setTimeout(show,610+260*(cards.length-1));
}
