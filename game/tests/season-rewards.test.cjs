// 정산 표시가 지급이나 저장에 관여하지 않는지, 저장 실패 및 짧은 시즌에서 확인한다.
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const {resolve}=require('node:path');
const assert=require('node:assert/strict');
const url=pathToFileURL(resolve(__dirname,'../index.html')).href;
(async()=>{
 const browser=await chromium.launch(),errors=[];
 try{
  async function open(width,height,calm=false){
   const p=await browser.newPage({viewport:{width,height},hasTouch:true,reducedMotion:calm?'reduce':'no-preference'});
   p.on('pageerror',e=>errors.push(e.message));
   await p.goto(url);await p.tap('#goBtn');
   return p;
  }
  // 새 지급 기록이 양쪽에 저장되어야만 알림이 보인다. 알림 도중 닫으면 다시 표시하고 끝까지 보면 표시하지 않는다.
  {
   const p=await open(390,844);
   await p.evaluate(()=>{
    const g=__game;window.write=Storage.prototype.setItem;
    Storage.prototype.setItem=function(k,v){if(k==='cheonha.v1')throw Error('quota');write.call(this,k,v)};
    g.grantBoss();g.renderWorldUI();
   });
   assert.equal(await p.locator('#rwToast').count(),0);
   await p.evaluate(()=>{Storage.prototype.setItem=write;__game.renderWorldUI()});
   await p.waitForSelector('#rwToast');
   assert.match(await p.innerText('#rwToast'),/각성 아이템 ×1/);
   const initial=await p.evaluate(()=>[__game.STATS.ivTix,__game.STATS.rerollTix,__game.STATS.awkItem]);
   await p.reload();await p.tap('#resumeBtn');
   await p.waitForSelector('#rwToast');
   assert.match(await p.innerText('#rwToast'),/첫 월드 보스 토벌/);
   await p.tap('#bEstate');
   await p.waitForSelector('#rwToast',{state:'detached'});
   assert.equal(await p.evaluate(()=>__game.itemPending().length),2);
   await p.tap('[data-es=back]');
   await p.waitForSelector('#rwToast');
   await p.waitForFunction(()=>!document.querySelector('#rwToast')&&!__game.itemPending().length);
   assert.deepEqual(await p.evaluate(()=>[__game.STATS.ivTix,__game.STATS.rerollTix,__game.STATS.awkItem]),initial);
   await p.tap('#bHistory');await p.tap('.rwHistory summary');
   assert.match(await p.innerText('.rwHistory'),/첫 월드 보스 토벌/);
   await p.tap('.mbtns button');
   assert.equal(await p.locator('#rwToast').count(),0);
   await p.reload();await p.tap('#resumeBtn');
   await p.evaluate(()=>__game.renderWorldUI());
   assert.equal(await p.locator('#rwToast').count(),0);
   await p.close();
  }
  // 모집으로 장수 10명이 되는 순간, 저장 재시도 전에는 표시하지 않는다.
  {
   const p=await open(390,844,true);
   await p.evaluate(()=>{
    const g=__game;g.heroTx(()=>{g.STATS.recruitTix=10;return true});
    const write=Storage.prototype.setItem;let n=0;
    Storage.prototype.setItem=function(k,v){if(++n>1)throw Error('quota');write.call(this,k,v)};
    try{g.recruitDraw(10)}finally{Storage.prototype.setItem=write}
   });
   assert.equal(await p.evaluate(()=>__game.heroHold),true);
   assert.equal(await p.locator('#rwToast').count(),0);
   await p.evaluate(()=>{__game.retryHeroSave();__game.retryHeroSave()});
   assert.match(await p.innerText('#rwToast'),/재설정권 ×3/);
   await p.close();
  }
  for(const [width,height,mode] of [[390,844,'retry'],[320,568,'short'],[412,915,'unity'],[844,390,'rank']]){
   const p=await open(width,height,mode==='short');
   await p.evaluate(mode=>{
    const g=__game;
    g.W.cities.forEach((c,i)=>c.owner=mode==='unity'?0:mode==='short'?1:i<8?0:i%3+1);
    g.W.t=['short','unity'].includes(mode)?5:49;
    // 실제 저장 가능한 값으로 다음 레벨에 50이 남도록 설정한다.
    g.R.guanyu.exp=g.R.guanyu.lv*g.GROW.expPerLv-50;
    window.gyStart={lv:g.R.guanyu.lv,exp:g.R.guanyu.exp,per:g.GROW.expPerLv};
    window.reports=0;g.BEV.on('season:report',()=>window.reports++);
    g.R.huatuo.lv=g.GROW.maxLv;
    // 이미 달성한 장수의 세 단계 보상은 이전 시즌에 받았다.
    g.normItems();for(const level of [30,60,90])g.STATS.grants["first:lv"+level]=1;
    if(mode==='retry'){
     window.write=Storage.prototype.setItem;
     Storage.prototype.setItem=function(k,v){if(k==='cheonha.v1')throw Error('quota');write.call(this,k,v)};
     for(let i=0;i<30;i++)g.grantItems('이전 기록 '+i,{ivTix:1});
     g.STATS.itemSeasons=2;
    }
    g.checkEnd();
   },mode);
   if(mode==='retry'){
    assert.equal(await p.textContent('#mbox h2'),'저장 실패');
    assert.equal(await p.locator('.rwSummary').count(),0);
    await p.evaluate(()=>{Storage.prototype.setItem=write});
    await p.tap('.mbtns button');
   }
   await p.waitForSelector('.rwSummary');
   const snapshot=()=>p.evaluate(()=>localStorage['cheonha.v1']);
   const saved=await snapshot(),stats=JSON.parse(saved).stats;
   assert.equal(stats.seasons,1);
   if(mode==='short'){
    assert.ok(await p.isHidden('.rwSkip'));
    assert.equal(await p.locator('.rwCard').count(),1);
    assert.match(await p.innerText('.rwNote'),/24시간/);
   }else{
    if(mode==='retry'){
     assert.match(await p.innerText('#itemWin'),/시즌 누적 보상/);
     assert.doesNotMatch(await p.innerText('#itemWin'),/이전 기록/);
    }
    if(mode==='unity')assert.match(await p.innerText('.rwSummary header'),/천하통일/);
    assert.equal(await p.innerText('[data-reward="ivTix"] b'),'×4');
    assert.equal(await p.innerText('[data-reward="awkItem"] b'),mode==='retry'?'×2':'×1');
    if(await p.isVisible('.rwSkip'))await p.tap('.rwSkip');
   }
   await p.tap('[data-reward="recruitTix"]');
   assert.match(await p.innerText('.rwHint'),new RegExp('보유 '+stats.recruitTix+'장'));
   for(const i of [0,1,2,0]){
    await p.tap('[data-rw-tab="'+i+'"]');
    assert.ok(await p.evaluate(()=>{
     const pane=document.querySelector('.rwPane:not([hidden])'),r=document.querySelector('.mbtns button').getBoundingClientRect();
     return pane.scrollWidth<=pane.clientWidth+1&&r.bottom<=innerHeight&&r.top>=0&&r.right<=innerWidth;
    }),mode+' '+i+' 가로 넘침/다음 시즌 위치');
    if(i===1)assert.equal(await p.locator('.rwMap circle').count(),16);
    if(i===2){
     assert.match(await p.innerText('.rwPane:not([hidden])'),/최고 레벨/);
     const start=await p.evaluate(()=>window.gyStart);
     const bonus=await p.evaluate(rank=>__game.GROW.seasonExp[rank-1],stats.lastSeason.myRank);
     let {lv,exp,per}=start;
     exp+=bonus;
     while(exp>=lv*per){exp-=lv*per;lv++}
     const gy=JSON.parse(saved).roster.guanyu;
     assert.deepEqual([gy.lv,gy.exp],[lv,exp]);
     const row=await p.locator('.rwHero').filter({hasText:'관우'}).first().innerText();
     assert.ok(row.includes('Lv.'+start.lv+' → Lv.'+lv));
     assert.ok(row.includes('경험치 +'+bonus));
    }
   }
   assert.equal(await snapshot(),saved);
   await p.tap('.mbtns button');await p.waitForSelector('#title');
   const confirmed=await snapshot();
   const expected=JSON.parse(saved),actual=JSON.parse(confirmed);
   const ids=expected.stats.lastSeason.items.grantIds;
   for(const e of expected.stats.glog)if(ids.includes(e.id)||(mode==='retry'&&e.src.startsWith('이전 기록 ')))e.seen=true;
   if(expected.stats.glog.length)expected.stats.hv=(expected.stats.hv||0)+1;
   assert.deepEqual(actual,expected,'확인 표시와 저장 번호 외 변경 금지');
   assert.equal(await p.evaluate(()=>window.reports),1);
   await p.tap('#rwReview');
   assert.ok(await p.isHidden('.rwSkip'));
   assert.equal(await p.innerText('.mbtns button'),'닫기');
   await p.tap('[data-rw-tab="2"]');await p.tap('.mbtns button');
   assert.equal(await snapshot(),confirmed);
   assert.equal(await p.evaluate(()=>window.reports),1);
   await p.close();
   console.log(mode,'ok');
  }
  assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
