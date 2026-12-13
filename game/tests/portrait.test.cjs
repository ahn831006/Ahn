// 세로 화면의 진영, 전진과 취소, 회전, 이어하기를 실제 터치로 검증한다.
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

async function check(browser, kind, width, height) {
 const page = await browser.newPage({viewport:{width,height},hasTouch:true, reducedMotion:'reduce'});
 page.setDefaultTimeout(7000);
 const errors = [];
 page.on('pageerror', e => errors.push(e.message));
 await page.goto(pathToFileURL(__dirname+'/../index.html').href);
 await page.tap('#goBtn');
 await page.evaluate(k=>{
  const g=__game,w=g.W;
  if(k==='defense'){g.defendCity(w.cities[w.capital],{o:1,send:1800});return}
  for(const c of w.cities){
   if(c.owner===0)continue;
   const owner=c.owner;
   if(k==='boss')c.owner=9;
   g.sortie(c.id);
   if(!document.querySelector('#modal').hidden)break;
   c.owner=owner;
  }
 },kind);
 await page.getByText('직접 지휘',{exact:true}).tap();
 await page.waitForSelector('#nx');
 const sign=kind==='defense'?1:-1;
 const formation=()=>page.evaluate(()=>{
  const {B,camB,iso}=__game;
  const pos=u=>iso(u.x,u.y,0)[1];
  const front=side=>B.units.filter(u=>u.side===side).map(pos);
  const leader=B.units.find(u=>u.side==='p');
  return {depth:Math.sign(Math.min(...front('e'))-Math.max(...front('p'))),
   y:(pos(leader)-camB.y)*camB.z+innerHeight/2,kind:B.cfg.kind,
   axis:document.querySelector('.axis').textContent};
 });
 const start=await formation();
 assert.equal(start.kind,kind);
 assert.equal(start.depth,sign);
 assert.equal(Math.sign(height/2-start.y),sign);
 assert.equal(start.axis,sign===1?'↓ 수비':'↑ 진격');
 await page.tap('#nx');
 const before=await page.evaluate(()=>{
  const {B}=__game,u=B.selU;
  return {id:u.id,x:u.x,y:u.y,legal:B.reach.tiles};
 });
 assert.ok(await page.isVisible('#advance'),kind);
 const blocked=await page.evaluate(()=>[...document.querySelectorAll('#top button,#orders button')].filter(el=>{
  const r=el.getBoundingClientRect();
  return r.width && (r.right>innerWidth||r.left<0||r.bottom>innerHeight||
   !el.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2)));
 }).map(el=>el.id));
 assert.deepEqual(blocked,[]);
 await page.tap('#advance');
 await page.waitForFunction(()=>__game.B.state==='act');
 const loc=()=>page.evaluate(id=>{
  const u=__game.B.units.find(o=>o.id===id);
  return [u.x,u.y];
 },before.id);
 const [x,y]=await loc();
 assert.ok(before.legal.some(([a,b])=>a===x&&b===y));
 assert.equal(Math.sign(x+y-before.x-before.y),sign);
 assert.ok(Math.abs(x-y-before.x+before.y)<=1);
 await page.tap('#aC');
 assert.deepEqual(await loc(),[before.x,before.y]);
 await page.setViewportSize({width:height,height:width});
 await page.waitForFunction(()=>innerWidth>innerHeight && document.querySelector('#cv').width===innerWidth);
 await page.setViewportSize({width,height});
 await page.waitForFunction(()=>innerWidth<innerHeight && document.querySelector('#cv').width===innerWidth);
 assert.equal((await formation()).axis,start.axis);
 await page.reload();
 await page.tap('#resumeBtn');
 await page.waitForSelector('#nx');
 assert.equal((await formation()).axis,start.axis);
 assert.deepEqual(await loc(),[before.x,before.y]);
 assert.deepEqual(errors,[]);
 await page.close();
}

(async()=>{
 const browser=await chromium.launch();
 try{
  await check(browser,'siege',390,844);
  await check(browser,'defense',360,740);
  await check(browser,'boss',412,915);
 }finally{await browser.close()}
})().catch(e=>{console.error(e); process.exitCode=1});
