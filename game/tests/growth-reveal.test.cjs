// GPT · 확정된 초기값과 특성 후보의 연출, 강제 종료·저장 복구와 중복 소모 방지.
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const {resolve}=require('node:path');
const assert=require('node:assert/strict');
const url=pathToFileURL(resolve(__dirname,'../index.html')).href;
(async()=>{
 const b=await chromium.launch(),errors=[];
 try{
  const p=await b.newPage({viewport:{width:390,height:844},hasTouch:true,reducedMotion:'no-preference'});
  p.setDefaultTimeout(8500);p.on('pageerror',e=>errors.push(e.message));
  const tap=s=>p.locator(s).first().tap();
  const grow=async()=>{await tap('#bGen');await tap('[data-grow="guanyu"]')};
  const saves=()=>p.evaluate(()=>[localStorage['cheonha.v1'],localStorage['cheonha.campaign.v1']]);
  await p.goto(url);await tap('#goBtn');
  await p.evaluate(()=>{
   const g=__game;g.heroTx(()=>{
    Object.assign(g.STATS,{ivTix:2,rerollTix:2});g.R.guanyu.lv=30;return true;
   });
   window.calls=0;g.recruitRng=()=>{window.calls++;return .01};
  });
  await grow();
  await p.evaluate(()=>{const a=document.querySelector('[data-iv="pow"]');a.click();a.click()});
  assert.deepEqual(await p.evaluate(()=>[window.calls,__game.R.guanyu.ivPend.value,__game.STATS.ivTix]),[1,.1,2]);
  const saved=await saves();
  await p.waitForSelector('.grScene[data-phase="open"]');
  assert.equal(await p.innerText('.grScore strong'),'+10%');
  assert.match(await p.innerText('.grCaption'),/최고값/);
  assert.equal(await p.getAttribute('.grScene','data-grade'),'S');
  for(const [width,height] of [[320,568],[390,844],[412,915],[844,390]]){
   await p.setViewportSize({width,height});
   assert.ok(await p.evaluate(()=>{
    const b=document.querySelector('#mbox');
    return b.scrollWidth<=b.clientWidth+1&&Array.from(b.querySelectorAll('[data-ivd],#grLater')).every(t=>{
     const r=t.getBoundingClientRect();
     return r.top>=0&&r.bottom<=innerHeight+1&&r.left>=0&&r.right<=innerWidth+1&&t.contains(document.elementFromPoint(r.left+r.width/2,r.top+r.height/2));
    });
   }),'결과 버튼 경계 '+width+'×'+height);
  }
  assert.deepEqual(await saves(),saved,'연출은 저장하지 않는다');
  await tap('[data-ivd="1"]');
  assert.equal(await p.locator('[data-iv="pow"]').count(),0);
  await p.setViewportSize({width:390,height:844});
  await p.evaluate(()=>{__game.recruitRng=()=>.2});
  await tap('[data-iv="ldr"]');await tap('#grSkip');
  assert.equal(await p.innerText('.grScore strong'),'-6%');
  await tap('[data-ivd="0"]');assert.equal(await p.evaluate(()=>__game.R.guanyu.iv.ldr),0);
  // 이미 쓴 칸에서 유료 재설정. 영구 저장과 되돌리기를 막아 확인 중 상태를 만든다.
  await p.evaluate(()=>{
   const real=Storage.prototype.setItem;window.restore=()=>Storage.prototype.setItem=real;
   let n=0;Storage.prototype.setItem=function(k,v){if(++n>1)throw Error('quota');real.call(this,k,v)};
  });
  await tap('[data-iv="ldr"]');await tap('#gRetry');
  assert.equal(await p.locator('.grScene').count(),0);
  assert.equal(await p.locator('[data-ivd]').count(),0);
  await p.evaluate(()=>window.restore());await tap('#gRetry');
  await p.waitForSelector('.grScene');
  const pending=await p.evaluate(()=>__game.R.guanyu.ivPend);
  await p.reload();await tap('#resumeBtn');await grow();
  assert.deepEqual(await p.evaluate(()=>[__game.R.guanyu.ivPend,__game.STATS.ivTix]),[pending,1]);
  await tap('[data-ivd="0"]');
  await p.evaluate(()=>{const t=document.querySelector('#gReroll');t.click();t.click()});
  await tap('.grFast');
  const options=await p.evaluate(()=>__game.traitOffer('guanyu'));
  assert.deepEqual(await p.locator('[data-tr]').evaluateAll(els=>els.map(e=>e.dataset.tr)),options);
  assert.deepEqual(await p.evaluate(()=>[__game.STATS.rerollTix,__game.R.guanyu.rr]),[1,1]);
  await p.emulateMedia({reducedMotion:'reduce'});
  await tap('[data-iv="agi"]');
  assert.ok(await p.isHidden('#grSkip'));await tap('#grLater');
  assert.ok(await p.isVisible('[data-ivd="0"]'));await tap('[data-ivd="0"]');
  assert.deepEqual(errors,[]);
  console.log('성장 공개 연출 · 최고값, 유지, 저장 재시도, 재접속, 특성, 모션 줄이기 통과');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
