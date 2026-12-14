/* ---- 전투 효과음 rev1 (전투 화면 2차 개선 · 2026-12-14 저장소 주인 승인) ----
   소리 파일 없이 브라우저에서 바로 만든다(WebAudio). 말발굽·발소리, 타격·화살·성문, 필살기 소리.
   전체와 종류별(이동·타격·필살기)로 켜고 끌 수 있고 설정은 기기에 남는다. 규칙·난수와 무관하다.
   보이지 않는 부대의 소리는 내지 않는다(부르는 쪽이 화면에 보일 때만 부른다). */
const SND={on:true,move:true,hit:true,skill:true,vol:.55,ctx:null,out:null,nb:null,log:null,last:{}};
const SND_KEY='cheonha.sound.v1';
try{Object.assign(SND,JSON.parse(localStorage.getItem(SND_KEY)||'{}'))}catch(e){}
SND.ctx=SND.out=SND.nb=SND.log=null;SND.last={};
function sndSave(){try{localStorage.setItem(SND_KEY,JSON.stringify({on:SND.on,move:SND.move,hit:SND.hit,skill:SND.skill}))}catch(e){}}
function sndCtx(){
 if(SND.ctx){if(SND.ctx.state==='suspended')SND.ctx.resume().catch(()=>{});return SND.ctx}
 const AC=window.AudioContext||window.webkitAudioContext;if(!AC)return null;
 try{const a=SND.ctx=new AC(),g=SND.out=a.createGain(),cp=a.createDynamicsCompressor();g.gain.value=SND.vol;g.connect(cp);cp.connect(a.destination);
  const n=SND.nb=a.createBuffer(1,a.sampleRate,a.sampleRate),d=n.getChannelData(0);for(let i=0;i<d.length;i++)d[i]=Math.random()*2-1}catch(e){SND.ctx=null}
 return SND.ctx}
// 음 하나: type 파형, f0→f1 주파수, dur 길이(초), vol 크기, at 지연(초)
function sTone(type,f0,f1,dur,vol=.5,at=0){const a=SND.ctx,t=a.currentTime+at,o=a.createOscillator(),g=a.createGain();o.type=type;o.frequency.setValueAtTime(f0,t);o.frequency.exponentialRampToValueAtTime(Math.max(20,f1),t+dur);
 g.gain.setValueAtTime(.0001,t);g.gain.exponentialRampToValueAtTime(vol,t+Math.min(.012,dur*.2));g.gain.exponentialRampToValueAtTime(.0001,t+dur);o.connect(g);g.connect(SND.out);o.start(t);o.stop(t+dur+.02)}
// 잡음: fc0→fc1 걸러내는 주파수, kind 거르는 방식
function sNoise(dur,vol=.4,fc0=1200,fc1=fc0,at=0,kind='lowpass',q=.8){const a=SND.ctx,t=a.currentTime+at,s=a.createBufferSource(),f=a.createBiquadFilter(),g=a.createGain();s.buffer=SND.nb;s.loop=true;f.type=kind;f.Q.value=q;
 f.frequency.setValueAtTime(fc0,t);f.frequency.exponentialRampToValueAtTime(Math.max(40,fc1),t+dur);g.gain.setValueAtTime(.0001,t);g.gain.exponentialRampToValueAtTime(vol,t+Math.min(.015,dur*.2));g.gain.exponentialRampToValueAtTime(.0001,t+dur);
 s.connect(f);f.connect(g);g.connect(SND.out);s.start(t,Math.random()*.5);s.stop(t+dur+.02)}
// 소리 목록. [종류, 만드는 함수]. 종류: move 이동 · hit 타격 · skill 필살기
const SFX={
 hoof:['move',()=>{sNoise(.045,.5,700,260,0,'bandpass',1.2);sTone('sine',92,52,.06,.5)}],
 step:['move',()=>{sNoise(.04,.16,420,220)}],
 slash:['hit',()=>{sNoise(.13,.4,1800,6500,0,'bandpass',1.4)}],
 hit:['hit',big=>{sTone('sine',big?130:160,42,big?.22:.15,big?.95:.7);sNoise(big?.16:.1,big?.7:.5,2200,380);if(big)sNoise(.3,.25,500,90,.05)}],
 arrow:['hit',()=>{sNoise(.2,.26,3600,900,0,'bandpass',2)}],
 orb:['hit',()=>{sTone('sine',520,1040,.22,.3);sNoise(.2,.12,2400,5200,0,'bandpass',2)}],
 gate:['hit',broke=>{sTone('triangle',118,48,.24,.9);sNoise(.2,.6,800,180);if(broke){sNoise(.7,.7,1400,90,.08);sTone('sine',70,34,.6,.8,.08)}}],
 fall:['hit',()=>{sTone('sine',120,40,.3,.6);sNoise(.35,.35,900,120)}],
 heal:['skill',()=>{sTone('sine',784,784,.3,.25);sTone('sine',1175,1175,.4,.22,.09);sTone('sine',1568,1568,.5,.16,.18)}],
 banner:['skill',()=>{sTone('sine',115,46,.3,.9);sNoise(.05,.4,2600,900);sTone('sine',95,42,.34,.8,.26)}],
 cut:['skill',()=>{sNoise(.5,.35,300,5200,0,'bandpass',1.2);sTone('sine',110,44,.4,.9,.42);sNoise(.08,.5,3000,800,.42)}],
 roar:['skill',()=>{sTone('sawtooth',105,58,.7,.5);sTone('sawtooth',158,84,.7,.3);sNoise(.7,.5,500,1500,0,'bandpass',.7);sTone('sine',70,30,.6,.9,.05)}],
 dragon:['skill',()=>{sNoise(.6,.4,400,4200,0,'bandpass',1.5);sTone('sawtooth',180,720,.5,.22);sTone('sine',1320,1760,.35,.18,.42);sTone('sine',80,36,.4,.8,.45)}],
 charge:['skill',()=>{for(let i=0;i<5;i++){sNoise(.045,.5,700,260,i*.06,'bandpass',1.2);sTone('sine',92,52,.06,.5,i*.06)}sNoise(.3,.4,900,5000,.05,'bandpass',1.5)}],
 arrowBig:['skill',()=>{sNoise(.3,.5,5200,700,0,'bandpass',2.4);sTone('sine',900,220,.25,.25);sTone('sine',90,40,.3,.7,.22)}],
 whirl:['skill',()=>{for(let i=0;i<3;i++)sNoise(.16,.42,1500,6500,i*.13,'bandpass',1.4);sTone('sine',100,40,.3,.7,.3)}],
 quake:['skill',()=>{sTone('sine',62,28,.9,1);sNoise(.9,.6,300,70);sNoise(.2,.4,1800,300,.1)}],
 aura:['skill',()=>{sTone('sine',392,392,.8,.2);sTone('sine',587,587,.8,.18,.05);sTone('sine',784,784,.9,.16,.1);sNoise(.6,.12,3000,7000,0,'bandpass',2)}],
 seal:['skill',()=>{sTone('triangle',660,330,.5,.25);sTone('triangle',990,495,.5,.18,.06);sNoise(.4,.16,5000,1500,0,'bandpass',3)}],
 thrust:['skill',()=>{sNoise(.09,.45,2600,7000,0,'bandpass',1.6);sTone('sine',170,60,.1,.6,.04)}],
 fire:['skill',()=>{sNoise(1.1,.55,900,260);sNoise(.5,.3,3200,1200,.05,'bandpass',.8);sTone('sine',75,32,.6,.9,.22)}],
 thunder:['skill',()=>{sNoise(.12,.9,6000,1500,0,'highpass',.5);sNoise(1,.7,700,70,.04);sTone('sine',60,28,.9,.9,.04)}],
 select:['move',()=>{sTone('sine',880,660,.05,.12)}]};
// 소리를 낸다. gap: 같은 소리를 이 시간(ms) 안에 다시 내지 않는다(겹쳐서 시끄러워지는 것을 막는다)
function sfx(name,arg,gap=30){
 const S=SFX[name];if(!S||!SND.on||!SND[S[0]]||SIM.fast||(scene!=='battle'&&$('#duel').hidden))return false; // 전투와 일기토에서만 낸다
 const t=performance.now();if(t-(SND.last[name]||-1e9)<gap)return false;SND.last[name]=t;
 if(SND.log)SND.log.push(name);
 if(!sndCtx())return true;
 try{S[1](arg)}catch(e){}
 return true}
// 소리 설정 창
async function soundModal(){
 const row=(k,t)=>`<label style="display:flex;justify-content:space-between;align-items:center;gap:12px;padding:9px 2px;border-bottom:1px solid rgba(214,178,94,.18)"><span>${t}</span><input type="checkbox" data-snd="${k}" ${SND[k]?'checked':''} style="width:22px;height:22px"></label>`;
 await modal('소리 설정',`<div id="sndBox">${row('on','<b>효과음 전체</b>')}${row('move','이동 (말발굽·발소리)')}${row('hit','타격 (베기·화살·성문)')}${row('skill','필살기·차례 알림')}</div><p class="sub">설정은 이 기기에 저장됩니다.</p>`,['닫기'],
  {onOpen:b=>b.querySelectorAll('[data-snd]').forEach(el=>el.onchange=()=>{SND[el.dataset.snd]=el.checked;sndSave();if(el.checked){sndCtx();sfx(el.dataset.snd==='move'?'hoof':el.dataset.snd==='skill'?'banner':'hit',false,0)}renderBTop()})})}
expose({get sound(){return{on:SND.on,move:SND.move,hit:SND.hit,skill:SND.skill,ready:!!SND.ctx}},setSound:o=>{Object.assign(SND,o);sndSave()},soundLog:on=>{SND.log=on?[]:null},get soundPlayed(){return SND.log?SND.log.slice():[]},sfxNames:Object.keys(SFX)});
