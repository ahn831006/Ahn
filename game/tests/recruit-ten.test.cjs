// 장수 10명 달성 보상은 모집과 같은 기록에 포함되고 이후 내보내도 유지된다.
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const {resolve}=require('node:path');
const assert=require('node:assert/strict');
(async()=>{
 const b=await chromium.launch();
 try{
  for(const mode of ['single','batch','hold']){
   const p=await b.newPage({viewport:{width:390,height:844},reducedMotion:'reduce'});
   await p.goto(pathToFileURL(resolve(__dirname,'../index.html')).href);
   await p.click('#goBtn');
   const state=()=>p.evaluate(()=>{
    const g=__game,C=JSON.parse(localStorage['cheonha.campaign.v1']).STATS,P=JSON.parse(localStorage['cheonha.v1']).stats;
    const count=s=>[s.ivTix||0,s.grants?.['first:heroes10']||0,s.glog?.filter(e=>e.src==='장수 10명 보유').length||0];
    return [g.heroList().length,count(g.STATS),count(C),count(P)];
   });
   await p.evaluate(()=>{
    const g=__game;
    g.heroTx(()=>{g.STATS.recruitTix=15;return true});
    for(let i=0;i<3;i++){const out=g.recruitDraw(1);g.recruitSeen(out.bid)}
   });
   const zero=[0,0,0],awarded=[3,1,1];
   assert.deepEqual(await state(),[9,zero,zero,zero]);
   const batch=mode==='batch';
   if(mode==='single'){
    const rejected=await p.evaluate(()=>{
     const g=__game,old=Storage.prototype.setItem;let n=0;
     Storage.prototype.setItem=function(k,v){if(++n===2)throw Error('quota');return old.call(this,k,v)};
     try{return g.recruitDraw(1)}finally{Storage.prototype.setItem=old}
    });
    assert.equal(rejected,false);assert.deepEqual(await state(),[9,zero,zero,zero]);
   }
   const out=await p.evaluate(mode=>{
    const g=__game,old=Storage.prototype.setItem;let n=0;
    if(mode==='hold')Storage.prototype.setItem=function(k,v){if(++n>1)throw Error('quota');return old.call(this,k,v)};
    try{return g.recruitDraw(mode==='batch'?10:1)}finally{Storage.prototype.setItem=old}
   },mode);
   if(mode==='hold'){
    assert.equal(out,false);
    assert.equal(await p.evaluate(()=>__game.heroHold),true);
    await p.evaluate(()=>{__game.retryHeroSave();__game.retryHeroSave()});
   }
   const total=batch?19:10;
   assert.deepEqual(await state(),[total,awarded,awarded,awarded]);
   await p.reload();await p.click('#resumeBtn');
   assert.deepEqual(await state(),[total,awarded,awarded,awarded]);
   const released=await p.evaluate(()=>{
    const g=__game,r=g.recruitPending()[0];g.recruitSeen(r.bid);
    return r.results.every(x=>g.releaseHero(x.id))
   });
   assert.ok(released);assert.deepEqual(await state(),[9,awarded,awarded,awarded]);
   await p.evaluate(()=>{__game.recruitDraw(1);__game.itemFirsts()});
   assert.deepEqual(await state(),[10,awarded,awarded,awarded]);
   console.log(mode,'ok');await p.close();
  }
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
