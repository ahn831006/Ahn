const {chromium}=require('playwright');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
(async()=>{
 const b=await chromium.launch();
 try{
  const p=await b.newPage({viewport:{width:844,height:390}});
  const errors=[];
  p.on('pageerror',e=>errors.push(e.message));
  await p.goto(pathToFileURL(path.join(__dirname,'field.html')).href);
  await p.waitForFunction(()=>typeof active!=='undefined'&&active);
  await p.click('#attack');
  await p.waitForFunction(()=>!busy&&army[5].hp<2400,{},{timeout:6000});
  assert.ok(await p.evaluate(()=>army[0].hp<2400));
  await p.click('#reset');
  await p.setViewportSize({width:390,height:844});
  await p.click('#auto');await p.waitForTimeout(320);await p.click('#reset');
  await p.waitForTimeout(700);
  assert.ok(await p.evaluate(()=>!auto&&!busy&&army.every(u=>u.hp===2400)));
  await p.evaluate(()=>{const real=window.setTimeout;window.setTimeout=(f,t)=>real(f,t/32)});
  await p.click('#auto');
  await p.waitForSelector('#result:not([hidden])',{timeout:30000});
  console.log(await p.innerText('#result'));
  await p.click('#again');
  assert.ok(await p.evaluate(()=>round===1&&!end));
  assert.deepEqual(errors,[]);
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
