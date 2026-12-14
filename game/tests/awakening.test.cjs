// 저장 완료 신호와 각성 연출, 실제 수치, 중복 입력, 이어하기를 검사한다.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {resolve}=require('node:path');
const file=pathToFileURL(resolve(__dirname,'../index.html')).href;
(async()=>{
 const browser=await chromium.launch();
 try{
  for(const [width,height,key,reduce] of [[390,844,'guanyu',false],[320,568,'huatuo',false],[844,390,'zhuge',true],[360,740,'lubu',true]]){
   const p=await browser.newPage({viewport:{width,height},hasTouch:true,reducedMotion:reduce?'reduce':'no-preference'});
   const errors=[];p.on('pageerror',e=>errors.push(e.message));p.setDefaultTimeout(10000);
   const tap=s=>p.locator(s).first().tap(),open=async()=>{await tap('#bGen');await tap('[data-grow='+key+']')};
   const state=()=>p.evaluate(k=>[__game.R[k].awk,__game.items().awkItem,window.events],key);
   await p.goto(file);await tap('#goBtn');
   if(key==='lubu')await p.evaluate(()=>__game.addHero('lubu',{variant:'lubu_mage'}));
   await open();assert.ok(await p.isDisabled('#gAwk'));
   await tap('.mbtns button');await tap('.mbtns button');
   await p.evaluate(k=>{
    const g=__game;g.heroTx(()=>{g.R[k].lv=90;g.STATS.awkItem=3;return true});
    window.events=[];g.BEV.on('awaken',e=>events.push([e.id,e.stage]));
   },key);
   await open();await p.waitForTimeout(350);
   if(key==='zhuge'){
    await p.evaluate(()=>{
     const write=Storage.prototype.setItem;
     Storage.prototype.setItem=function(){Storage.prototype.setItem=write;throw Error('quota')};
     document.querySelector('#gAwk').click();
    });
    assert.deepEqual(await state(),[0,3,[]]);assert.equal(await p.locator('.awScene').count(),0);
   }
   if(key==='guanyu'){
    await p.evaluate(()=>{
     const write=Storage.prototype.setItem;let i=0;
     window.unblock=()=>Storage.prototype.setItem=write;
     Storage.prototype.setItem=function(k,v){if(++i>=2)throw Error('quota');return write.call(this,k,v)};
    });
    await tap('#gAwk');await p.waitForSelector('#gRetry');
    assert.ok(await p.isDisabled('#gAwk'));assert.match(await p.innerText('.awTitle'),/0\/3단계/);
    await tap('#gRetry');assert.equal(await p.locator('.awScene').count(),0);
    assert.deepEqual(await state(),[1,2,[]]);
    await p.evaluate(()=>unblock());await tap('#gRetry');
   }else await tap('#gAwk');
   for(let n=1;n<=3;n++){
    if(n>1)await tap('#gAwk');
    await p.waitForSelector('.awScene[data-step="'+n+'"]');
    assert.equal(await p.locator('#gAwk').count(),0);
    if(reduce)assert.ok(await p.isHidden('#awSkip'));
    else if(n===1)await tap('#awSkip');
    await p.waitForSelector('.awScene.settled');
    const changes=await p.innerText('.awReceipt');
    if(key==='lubu')assert.equal(await p.innerText('.awName span'),'마법사');
    if(key==='huatuo')assert.doesNotMatch(changes,/필살기 위력/);
    if(n===1&&key==='guanyu')assert.match(changes,/1\.65배/);
    if(n===2)assert.equal(await p.locator('.awSix b').count(),6);
    if(n===3)assert.match(changes,/시작 기력 60/);
    assert.ok(await p.evaluate(()=>{
     const b=document.querySelector('#mbox'),r=document.querySelector('#awDone').getBoundingClientRect();
     return b.scrollWidth<=b.clientWidth+1&&r.bottom<innerHeight&&r.right<innerWidth;
    }));
    assert.deepEqual(await state(),[n,3-n,Array.from({length:n},(_,i)=>[key,i+1])]);
    await tap('#awDone');
   }
   assert.equal(await p.locator('#gAwk').count(),0);
   await p.reload();await tap('#resumeBtn');await open();
   assert.equal(await p.locator('#gAwk,.awScene').count(),0);
   assert.deepEqual((await state()).slice(0,2),[3,0]);
   assert.deepEqual(errors,[]);await p.close();
   console.log('ok',width,height,key);
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
