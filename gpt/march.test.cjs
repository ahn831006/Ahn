const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
(async()=>{
 const b=await chromium.launch();
 try{
  const p=await b.newPage({viewport:{width:390,height:844}});
  const errors=[];
  p.on('pageerror',e=>errors.push(e.message));
  await p.goto(pathToFileURL(path.resolve(__dirname,'march.html')).href);
  const click=id=>p.click('#'+id);
  const lead=()=>p.locator('#waves .line').first().innerText();
  for(const [pace,id,eta] of [['10,1',5,'14:09:00'],['10,2',1,'14:10:00'],['20,2',5,'14:18:00']]){
   await p.selectOption('#pace',pace);
   await p.click('[data-boost="5"]');
   assert.ok((await lead()).includes(id+'부대'));
   assert.ok((await lead()).includes(eta));
   assert.equal(await p.locator('[data-boost]:enabled').count(),0);
  }
  await click('def');
  assert.ok(!(await p.innerText('main')).includes('10,000'));
  await click('next');
  assert.match(await p.innerText('#alert'),/붕괴/);
  await click('reset');
  await click('atk');
  await p.click('[data-boost="5"]');
  await click('def');
  for(let i=0;i<8;i++)await click('step');
  await p.selectOption('[data-guard="4"]','1');
  assert.ok(await p.isDisabled('[data-guard="4"]'));
  await p.selectOption('[data-guard="5"]','1');
  await click('next');
  assert.match(await p.innerText('#wall'),/1,300/);
  for(let i=0;i<4;i++)await click('next');
  assert.match(await p.innerText('#alert'),/방어 성공/);
  await click('solo');
  assert.equal(await p.locator('#waves .line').count(),5);
  assert.equal(await p.locator('[data-main]').count(),0);
  for(const [width,height] of [[390,844],[844,390],[360,740]]){
   await p.setViewportSize({width,height});
   assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  }
  assert.deepEqual(errors,[]);
  console.log('passed timing, secrecy, reserve, delayed reassignment, siege and mobile');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
