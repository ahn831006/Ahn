// GPT · 현재 보급망별 비축과 위험 수치, 필터, 성 내정 이동을 확인한다.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {resolve}=require('node:path');
(async()=>{
 const browser=await chromium.launch();
 try{
  const errors=[];
  const p=await browser.newPage({viewport:{width:390,height:844},hasTouch:true,reducedMotion:'reduce'});
  p.on('pageerror',e=>errors.push(e.message));p.setDefaultTimeout(7000);
  await p.goto(pathToFileURL(resolve(__dirname,'../index.html')).href);
  await p.tap('#goBtn');await p.waitForFunction(()=>localStorage.getItem('cheonha.campaign.v1'));
  const ids=()=>p.locator('[data-fief]').evaluateAll(els=>els.map(e=>Number(e.dataset.fief)));
  const state=()=>p.evaluate(()=>JSON.stringify([__game.W,__game.STATS,localStorage['cheonha.campaign.v1'],localStorage['cheonha.v1']]));
  const filter=async(key,expected)=>{
   await p.tap('[data-ad="'+key+'"]');
   assert.equal(await p.getAttribute('[data-ad][aria-pressed=true]','data-ad'),key);
   assert.deepEqual(await ids(),expected);
  };
  // 0·1은 수도권, 5·8은 식량난, 12·15는 수도와 단절. 15만 민심 30 미만.
  await p.evaluate(()=>{
   const w=__game.W;w.capital=0;
   w.cities.forEach(c=>Object.assign(c,{owner:[0,1,5,8,12,15].includes(c.id)?0:1,rebel:0,food:500,troops:1000,gov:null,morale:70}));
   Object.assign(w.cities[1],{rebel:2,morale:12});w.cities[0].gov='xunyu';
   Object.assign(w.cities[5],{food:0,troops:30000});w.cities[8].food=5;w.cities[15].morale=22;
  });
  const before=await state();await p.tap('#bCities');
  assert.deepEqual(await ids(),[1,5,8,15,12,0]);
  assert.match(await p.innerText('.adBoard header'),/보급망 3개/);
  assert.match(await p.innerText('[data-fief="1"]'),/반란 2시간 남음/);
  assert.match(await p.innerText('[data-fief="15"]'),/반란 조짐/);
  for(const id of [5,8]){
   const t=await p.innerText('[data-fief="'+id+'"]');
   assert.match(t,/다음 턴 식량난/);assert.match(t,/2개 성 공유 5/);
  }
  for(const [width,height] of [[320,568],[390,844],[412,915],[844,390]]){
   await p.setViewportSize({width,height});
   await filter('cut',[5,8,15,12]);await filter('vacant',[1,5,8,15,12]);
   await filter('risk',[1,5,8,15,12]);await filter('all',[1,5,8,15,12,0]);
   const fits=await p.evaluate(()=>{
    const q=s=>document.querySelector(s),list=q('.adList');
    return list.clientHeight>=90&&[list,q('.adBoard'),q('#mbox')].every(e=>e.scrollWidth<=e.clientWidth+1)&&
     Array.from(document.querySelectorAll('[data-ad],.mbtns button')).every(b=>{
      const r=b.getBoundingClientRect();
      return r.left>=0&&r.right<=innerWidth+1&&r.top>=0&&r.bottom<=innerHeight+1&&
       b.contains(document.elementFromPoint(r.left+r.width/2,r.top+r.height/2));
     });
   });
   assert.ok(fits,'필터·목록·닫기 탭 영역 '+width+'×'+height);
  }
  assert.equal(await state(),before,'목록과 필터는 조회만 한다');
  await p.tap('[data-fief="5"] .adTop b');
  assert.ok(await p.isHidden('#modal'));assert.equal(await p.getAttribute('#side','data-city'),'5');
  assert.ok(await p.isVisible('#side.expanded #gSet'));
  await p.evaluate(()=>{__game.W.cities.forEach(c=>c.owner=1)});
  await p.tap('#bCities');assert.deepEqual(await ids(),[]);
  assert.match(await p.innerText('.adList'),/아직 점령한 성이 없습니다/);
  await p.tap('.mbtns button');assert.deepEqual(errors,[]);
  console.log('국가 내정 · 위험 순서, 보급망 공유, 필터, 조회 불변, 네 화면, 내정 진입 통과');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
