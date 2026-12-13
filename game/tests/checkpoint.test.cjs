// node game/tests/checkpoint.test.cjs (Playwright Chromium)
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

async function test(browser, kind) {
  const page = await browser.newPage({viewport: {width: 844, height: 390}});
  page.setDefaultTimeout(6500);
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.route('https://fonts.googleapis.com/**', r => r.fulfill({contentType:'text/css',body:''}));
  await page.goto(pathToFileURL(__dirname + '/../index.html').href);
  await page.click('#goBtn');
  const read = () => page.evaluate(() => JSON.parse(localStorage.getItem('cheonha.campaign.v1')));
  const resume = async () => {
    await page.reload();
    await page.click('#resumeBtn');
  };
  const initial = await read();
  await resume();
  assert.deepEqual(await page.evaluate(() => __game.W), initial.W);
  await page.evaluate(kind => {
    const g=__game, w=g.W;
    if(kind==='defense'){
      g.defendCity(w.cities[w.capital],{o:1,send:900});
      return;
    }
    for(const c of w.cities){
      if(c.owner===0)continue;
      const owner=c.owner;
      if(kind==='boss') c.owner=9;
      g.sortie(c.id);
      if(!document.querySelector('#modal').hidden)break;
      c.owner=owner;
    }
  },kind);
  await page.getByText('직접 지휘',{exact:true}).click();
  await page.click('#bEndP');
  await page.waitForFunction(()=>__game.B.phase==='p' && __game.B.round===2);
  const snapshot=await read();
  assert.equal(snapshot.battle.cfg.kind,kind);
  await resume();
  const restored=await page.evaluate(()=>{
    const {W,B}=__game;
    return {W,round:B.round,units:B.units,gates:B.gates,m:B.m};
  });
  const {round,units,gates,m}=snapshot.battle;
  assert.deepEqual(JSON.parse(JSON.stringify(restored)),{W:snapshot.W,round,units,gates,m});
  if(kind==='boss'){
    // 복구된 토벌전에서 장각을 쓰러뜨린 상황으로 보상 정산 경로를 검증한다.
    await page.evaluate(()=>{__game.B.units.find(u=>u.boss).dead=true});
    await page.click('#bEndP');
  }else{
    await page.click('#bRet');
    await page.click('.mbtns button:first-child');
  }
  await page.getByText('전략 지도로',{exact:true}).click();
  if(kind==='boss')await page.getByText('확인',{exact:true}).click();
  await page.waitForFunction(()=>!JSON.parse(localStorage.getItem('cheonha.campaign.v1')).battle);
  if(kind==='defense'){
    await page.getByText('재기를 노린다').click();
    assert.ok((await read()).W.wander);
  }
  const after=await read();
  if(kind==='boss'){
    assert.equal(after.W.gold,snapshot.W.gold+3000);
    assert.ok(after.R.lubu.owned);
  }
  await resume();
  assert.deepEqual(await page.evaluate(()=>__game.W),after.W);
  assert.deepEqual(await page.evaluate(()=>__game.R),after.R);
  assert.deepEqual(errors,[]);
  await page.close();
  console.log('passed',kind);
}
(async()=>{
  const browser=await chromium.launch();
  try{for(const kind of ['siege','boss','defense'])await test(browser,kind)}
  finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
