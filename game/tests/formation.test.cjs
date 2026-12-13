const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');

(async()=>{
 const browser=await chromium.launch();
 try{
  const page=await browser.newPage({viewport:{width:390,height:844},hasTouch:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.setDefaultTimeout(8000);
  await page.goto(pathToFileURL(path.resolve(__dirname,'../index.html')).href);
  await page.tap('#goBtn');
  await page.locator('[data-atk]').first().tap();
  await page.getByText('직접 지휘',{exact:true}).tap();
  await page.waitForSelector('#nx');

  // 시야 밖의 적 또는 연출 끔 상태에서 섬광과 반격 표시가 새로 생기면 안 된다.
  const effects=await page.evaluate(()=>{
   const g=window.__game,b=g.B,u=b.units.find(o=>o.key==='guanyu'),e=b.units.find(o=>o.side==='e');
   Object.assign(u,{x:16,fx:16,y:16,fy:16,mp:100});
   Object.assign(e,{x:15,fx:15,y:16,fy:16,troops:4000,max:4000,hid:false});
   g.computeVision();
   const check=(visible,skip)=>{
    b.vis[e.y*b.N+e.x]=visible;b.skipCut=skip;
    const start=b.fx.length;
    g.BEV.emit('hit',{src:{id:u.id},target:{id:e.id},dmg:10});
    g.BEV.emit('counter',{attacker:{id:e.id},target:{id:u.id}});
    return b.fx.splice(start).map(o=>o.k);
   };
   const results=[check(0,false),check(1,true),check(1,false)];
   const [x,y]=g.iso(u.x,u.y,0);
   Object.assign(g.camB,{x:x-32,y:y-56,z:1.85});
   window.casts=0;g.BEV.on('skill',()=>window.casts++);
   g.selectUnit(u);
   return results;
  });
  assert.deepEqual(effects,[[],[],['shock','reply']]);
  await page.tap('#aS');
  const target=await page.evaluate(()=>{
   const g=__game,c=g.camB,[x,y]=g.iso(15,16,0);
   return [innerWidth/2+(x-c.x)*c.z,innerHeight/2+(y-c.y)*c.z-8];
  });
  await page.touchscreen.tap(...target);
  await page.waitForSelector('#cut.illustrated');
  // 방향을 고른 직후의 합성 클릭이 연출까지 닫는 문제를 잡는다.
  await page.waitForTimeout(120);
  assert.equal(await page.isVisible('#cut.illustrated'),true);
  assert.equal(await page.textContent('#cutName'),'관우');
  assert.equal(await page.textContent('#cutSk'),'청룡승천');
  await page.tap('#cut');
  await page.waitForSelector('#cut',{state:'hidden',timeout:1000});
  await page.waitForFunction(()=>!__game.B.anim);
  assert.equal(await page.evaluate(()=>window.casts),1);
  assert.ok(await page.evaluate(()=>__game.B.units.some(o=>o.x===15&&o.y===16&&o.troops<4000)));
  assert.deepEqual(errors,[]);
  console.log('세로 전투 시야·연출 끔·터치 필살기·건너뛰기 확인');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
