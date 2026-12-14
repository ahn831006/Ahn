const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');

(async()=>{
 const browser=await chromium.launch();
 try{
  const page=await browser.newPage({viewport:{width:844,height:390}});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(pathToFileURL(path.resolve(__dirname,'../index.html')).href);
  const btn=name=>page.locator('#duel button').filter({hasText:new RegExp('^'+name)});
  const act=name=>btn(name).click();
  // 일기토 rev2: 소리 단추는 전투와 같은 소리 설정을 기기에 저장한다. 그 한 칸은 '연습이 본편 저장을 건드리지 않는다'는 비교에서 뺀다
  const state=()=>page.evaluate(()=>JSON.stringify([__game.W,__game.R,Object.fromEntries(Object.entries(localStorage).filter(([k])=>k!=='cheonha.sound.v1'))]));
  const before=await state();
  await page.click('#duelBtn');
  await act('여포에게 접근');
  await act('거절');
  assert.match(await page.innerText('#dMe'),/45/);
  await page.evaluate(()=>{Math.random=()=>0}); // opponent always attacks
  await act('도전장 사용');await act('여포에게 접근');await btn('집중').waitFor();
  assert.ok(await btn('필살기').isDisabled());
  await act('집중');await act('다음 합');await act('필살기');await act('다음 합');
  await act('공격');await act('연장전 시작');await act('방어');await act('결과 확인');
  assert.match(await page.innerText('#dText'),/관우 승리/);
  await page.setViewportSize({width:390,height:844});
  await act('인접 연습');await act('여포에게 접근');await act('도전 수락');
  await page.waitForFunction(()=>document.querySelector('#dText').innerText.includes('자동 방어'),null,{timeout:10500});
  assert.equal(await page.evaluate(()=>document.querySelector('#duel').scrollWidth),390);
  await act('나가기');
  await page.click('#duelBtn');
  await act('소리 켜짐'); // 기본이 켜짐으로 바뀌었다(2026-12-14). 눌러서 끈 상태로 자동 대결을 본다
  await act('자동 대결');
  await btn('연출 건너뛰기').waitFor();
  await act('나가기');
  await page.click('#duelBtn');
  await page.emulateMedia({reducedMotion:'reduce'});
  await act('자동 대결');
  await btn('다시 도전').waitFor({timeout:9000});
  assert.match(await page.innerText('#dText'),/무승부/);
  await act('나가기');
  assert.equal(await state(),before);
  assert.deepEqual(errors,[]);
  console.log('passed duel, overtime, auto defense and isolated progress');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
