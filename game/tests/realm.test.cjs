// 지도와 타이틀의 실제 조작 및 복구 검사
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {resolve}=require('node:path');
const file=pathToFileURL(resolve(__dirname,'../index.html')).href;
(async()=>{
 const browser=await chromium.launch();
 try{
  for(const [width,height] of [[390,844],[320,568],[412,915],[844,390]]){
   const p=await browser.newPage({viewport:{width,height},hasTouch:true,reducedMotion:'reduce'});
   const errors=[];p.on('pageerror',e=>errors.push(e.message));
   p.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,150))});
   p.setDefaultTimeout(8000);
   const tap=s=>p.locator(s).first().tap(),close=()=>tap('.mbtns button');
   const camera=()=>p.evaluate(()=>({...__game.camW}));
   await p.goto(file);
   await tap('#tGuide');assert.match(await p.innerText('#mbox'),/48시간/);await close();
   await tap('#tHeroes');assert.ok(await p.locator('.titleHeroes .face').count()>=6);await close();
   await tap('#tPrefs');await tap('[data-pref=numbers]');await close();
   await tap('#goBtn');
   const cap=await p.evaluate(()=>__game.W.capital);
   await p.waitForFunction(()=>Math.round(document.querySelector('#top').getBoundingClientRect().height)===parseInt(getComputedStyle(document.documentElement).getPropertyValue('--topH')));
   const screen=await p.evaluate(()=>{
    const box=q=>document.querySelector(q).getBoundingClientRect();
    return [box('#log').right<=box('.mapTools').left,box('#rank').bottom<=innerHeight+1,
      box('#rank nav').bottom<=innerHeight+1,box('.mapKey').height===0,
      box('#side').bottom<=box('#rank').top+1,box('#bEnd').right<=innerWidth,
      box('.marchList').bottom<=box('#rank').top+1];
   });
   assert.ok(screen.every(Boolean),[width,...screen].join(' '));
   await tap('#mAll');
   assert.equal(await p.isVisible('.mapKey'),width<height);
   const pts=await p.evaluate(()=>{
    const {W,camW:c}=__game;
    return W.cities.map(t=>({x:(t.x-c.x)*c.z+innerWidth/2,y:(t.y-c.y)*c.z+innerHeight/2}));
   });
   const top=(await p.locator('#top').boundingBox()).height,bot=(await p.locator('#rank').boundingBox()).y;
   assert.equal(pts.length,16);
   assert.ok(pts.every(t=>t.x>=15&&t.x<=width-15&&t.y>=top+15&&t.y<=bot-15));
   // 320×568의 건업은 열리는 창의 닫기 버튼, 가로 화면의 계는 지도 버튼과 위치가 겹친다.
   for(const [id,pt] of pts.entries()){
    await p.touchscreen.tap(pt.x,pt.y);
    assert.equal(await p.getAttribute('#side','data-city'),String(id),'지도 터치 '+width+' 성 '+id);
    assert.equal(await p.isVisible('#modal'),false);
    assert.equal(await p.locator('#side.expanded').count(),0);
    await tap('#mAll');
   }
   await p.touchscreen.tap(pts[cap].x,pts[cap].y);
   assert.equal(await p.getAttribute('#side','data-city'),String(cap));
   await tap('#sx');await tap('#mAll');
   const z0=(await camera()).z;
   await tap('#mIn');assert.ok((await camera()).z>z0);await tap('#mOut');
   assert.ok(Math.abs((await camera()).z-z0)<.001);
   const x=width/2,y=height/2;
   await p.mouse.move(x,y);await p.mouse.wheel(0,-110);
   await p.waitForFunction(z=>__game.camW.z>z,z0);
   const before=await camera();
   await p.mouse.down();await p.mouse.move(x+40,y,{steps:3});await p.mouse.up();
   assert.ok((await camera()).x<before.x);
   const cdp=await p.context().newCDPSession(p);
   const pinch=(type,d)=>cdp.send('Input.dispatchTouchEvent',{type,touchPoints:d?[{x:x-d,y,id:0},{x:x+d,y,id:1}]:[]});
   await pinch('touchStart',40);await pinch('touchMove',68);await pinch('touchEnd',0);
   await p.waitForFunction(z=>__game.camW.z>z*1.4,before.z);
   await tap('#mHome');
   if(width<height){
    await tap('#manage');assert.ok(await p.isVisible('#gSet'));await tap('#manage');
   }
   await tap('#bCities');await tap('[data-fief]');
   assert.equal(await p.getAttribute('#side','data-city'),String(cap));
   await tap('#bHistory');assert.match(await p.innerText('#mbox'),/전황과 기록/);await close();
   await tap('#bGen');assert.ok(await p.isVisible('[data-grow]'));await close();
   await p.reload();await tap('#resumeBtn');await p.waitForSelector('#bEnd');
   assert.equal(await p.evaluate(()=>__game.W.capital),cap);
   await tap('#mapPrefs');assert.equal(await p.isChecked('[data-pref=numbers]'),false);await close();
   assert.deepEqual(errors,[]);console.log('ok',width,height);await p.close();
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
