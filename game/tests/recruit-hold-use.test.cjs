// 모집 확정 전 출진·방어·태수 임명 차단, 한 번만 복구. #48과 #49 통합본에서 실행.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {resolve}=require('node:path');
(async()=>{
 const browser=await chromium.launch();
 try{
  const p=await browser.newPage({viewport:{width:390,height:844},hasTouch:true});
  p.setDefaultTimeout(8000);
  const errors=[];
  p.on('pageerror',e=>errors.push(e.message));
  await p.goto(pathToFileURL(resolve(__dirname,'../index.html')).href);
  const tap=s=>p.locator(s).first().tap();
  await tap('#goBtn');
  await p.evaluate(()=>{
   const g=__game,keys=g.recruitInfo().pool;let n=0;
   g.heroTx(()=>{g.STATS.recruitTix=10;return true});
   g.recruitRng=()=>n++===0?(keys.indexOf('caocao')+.1)/keys.length:.63;
  });
  await tap('#bGen');await tap('#rcOpen');await p.waitForTimeout(350);
  await p.evaluate(()=>{
   const prev=Storage.prototype.setItem;let n=0;
   window.unblock=()=>Storage.prototype.setItem=prev;
   Storage.prototype.setItem=function(k,v){if(++n>1)throw Error('quota');return prev.call(this,k,v)};
   window.issued=0;__game.BEV.on('recruit:result',()=>issued++);
  });
  await tap('#rc10');await p.waitForSelector('#rcHold');
  assert.equal(await p.locator('.rvStage,#rcSeen').count(),0);
  await tap('.mbtns button');await tap('.mbtns button');
  await p.waitForSelector('#modal',{state:'hidden'});
  await tap('[data-atk]');await p.waitForSelector('#sGen');
  assert.equal(await p.locator('[data-k=caocao]').count(),0,'저장 확인 중인 조조가 출진 목록에 노출됨');
  assert.equal(await p.locator('#sGen .gchip').count(),6);
  await p.getByRole('button',{name:'취소',exact:true}).tap();
  await tap('#gSet');
  assert.equal(await p.locator('[data-g=caocao]').count(),0);
  await tap('.mbtns button');
  const state=()=>p.evaluate(()=>{
   const g=__game;
   return [g.recruitInfo().holding,g.heroList().length,!!g.heroView('caocao'),g.assignHeroes(['caocao'],'sortie',false).ok,
    g.assignHeroes(['caocao'],'defend',false).ok,g.recruitPending().length,issued];
  });
  assert.deepEqual(await state(),[true,6,false,false,false,0,0]);
  assert.equal(await p.evaluate(()=>{const g=__game,c=g.W.cities[g.W.capital];g.setGov(c,'caocao');return c.gov==='caocao'}),false);
  await p.evaluate(()=>{unblock();__game.retryHeroSave();__game.retryHeroSave()});
  assert.deepEqual(await state(),[false,16,true,true,true,1,1]);
  assert.equal(await p.evaluate(()=>__game.STATS.recruitTix),0);
  await tap('#gSet');await tap('[data-g=caocao]');
  assert.equal(await p.evaluate(()=>__game.W.cities.some(c=>c.gov==='caocao')),true);
  assert.deepEqual(errors,[]);console.log('recruit-hold-use: ok');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
