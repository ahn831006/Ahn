// 터치로 장수 창, 결과 복구, 연속 저장 실패와 재시도, 재접속, 각성 연출 검증
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {resolve}=require('node:path');
const file=pathToFileURL(resolve(__dirname,'../index.html')).href;
(async()=>{
 const browser=await chromium.launch();
 const errors=[];
 try{
  for(const [width,height] of [[390,844],[320,568],[844,390]]){
   const reduced=height===390;
   const p=await browser.newPage({viewport:{width,height},hasTouch:true,reducedMotion:reduced?'reduce':'no-preference'});
   p.on('pageerror',e=>errors.push(e.message));
   p.setDefaultTimeout(8000);
   const tap=s=>p.locator(s).first().tap();
   const fits=async()=>assert.ok(await p.evaluate(()=>{const m=document.querySelector('#mbox');return m.scrollWidth<=m.clientWidth+1}));
   await p.goto(file);await tap('#goBtn');
   const n=await p.evaluate(()=>{const g=__game;g.heroTx(()=>{
    g.STATS.recruitTix=21;g.STATS.awkItem=1;g.R.guanyu.lv=30;return true});
    return g.heroIds().length});
   await tap('#bGen');await tap('[data-list=missing]');await fits();
   await tap('[data-list=civil]');await tap('[data-list=owned]');
   await tap('[data-grow=guanyu]');await fits();
   await tap('#gAwk');assert.match(await p.innerText('.hGrowth'),/1차 각성 완료/);
   await tap('.mbtns button');await tap('#rcOpen');await fits();
   await p.waitForTimeout(250);
   await p.evaluate(()=>{
    const old=Storage.prototype.setItem;let writes=0;
    window.undo=()=>Storage.prototype.setItem=old;
    Storage.prototype.setItem=function(k,v){if(++writes>=2)throw Error('quota');return old.call(this,k,v)};
    window.signals=0;__game.BEV.on('recruit:result',()=>signals++);
   });
   await tap('#rc10');await p.waitForSelector('#gRetry');await fits();
   assert.equal(await p.locator('#rcHold').count(),1);
   assert.equal(await p.locator('.hHall .hCaption,#rcTix,.rvStage,[data-pick],#rcSeen').count(),0);
   assert.ok(await p.isDisabled('#rc1'));assert.ok(await p.isDisabled('#rcHistory'));
   assert.equal(await p.evaluate(()=>signals),0);assert(await p.isDisabled('#rc10'));
   await p.evaluate(()=>undo());await tap('#gRetry');
   assert.equal(await p.evaluate(()=>signals),1);
   assert.equal(await p.locator(reduced?'[data-pick]':'.rvSlot').count(),10);
   assert.equal(await p.locator('#rcSkip').count(),reduced?0:1);
   if(!reduced)await tap('#rcSkip');
   assert.equal(await p.locator('[data-pick]').count(),10);
   assert.equal(await p.locator('#rcHold').count(),0);
   assert.equal(await p.innerText('#rcTix'),'11');
   assert.match(await p.innerText('.hHall > .hCaption'),new RegExp('보유 '+(n+10)+' /'));
   await tap('[data-pick="8"]');await fits();
   assert.equal(await p.locator('[data-pick="8"]').getAttribute('aria-pressed'),'true');
   const state=()=>p.evaluate(()=>[__game.heroIds().length,__game.STATS.recruitTix,__game.recruitPending()]);
   const before=await state();assert.deepEqual(before.slice(0,2),[n+10,11]);
   await p.reload();await tap('#resumeBtn');await tap('#bGen');await tap('#rcOpen');
   assert.deepEqual(await state(),before);assert.equal(await p.locator('#rcSkip').count(),0);
   // 여러 미확인 묶음을 만들고 가장 오래된 것부터 확인
   await tap('#rc1');
   assert.equal(await p.locator('.hResult').getAttribute('data-bid'),String(before[2][0].bid));
   await tap('#rcSeen');assert.equal((await state())[2].length,1);
   await tap('#rcSeen');await tap('#rcHistory');
   assert.equal(await p.locator('.hHall details').count(),2);
   await tap('#rc10');await p.reload();await tap('#resumeBtn');await tap('#bGen');await tap('#rcOpen');
   assert.equal(await p.locator('.rvStage').count(),0);await fits();
   assert.equal(await p.locator('[data-pick]').count(),10);
   await tap('#rcSeen');assert.deepEqual(await state(),[n+21,0,[]]);
   await tap('.mbtns button');await tap('.mbtns button');await p.waitForSelector('#modal',{state:'hidden'});
   await p.close();
  }
  assert.deepEqual(errors,[]);console.log('hero hall: ok');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
