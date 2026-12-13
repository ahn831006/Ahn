// rev1: 유랑군 안내가 시즌 정산 창·저장 실패 창·다른 창을 덮지 않는지 확인한다 (GPT 교차 검증).
// 실행: node tools/test.cjs wander-notice
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;

(async () => {
  const browser = await chromium.launch();
  const errors = [];
  const title = p => p.evaluate(() => (document.querySelector('#modal').hidden ? '' : document.querySelector('#mbox h2').textContent));
  const fresh = async () => {
    const p = await browser.newPage({ viewport: { width: 390, height: 844 } });
    p.on('pageerror', e => errors.push(e.message));
    await p.goto(PAGE); await p.evaluate(() => localStorage.clear()); await p.reload(); await p.waitForTimeout(400);
    await p.click('#goBtn'); await p.waitForTimeout(400);
    return p;
  };
  // 마지막 성을 잃게 한다 (플레이어의 성을 하나만 남긴 뒤 그 성을 빼앗긴다)
  const loseLast = p => p.evaluate(() => { const g = __game, W = g.W; const mine = W.cities.filter(c => c.owner === 0); mine.slice(1).forEach(c => { c.owner = 1; }); g.loseCity(mine[0], 1, 1000, '마지막 성이 함락되었습니다.', 300); return { wander: !!W.wander, notice: W.notice }; });

  // 1. 평소: 마지막 성을 잃으면 유랑군 안내가 뜬다. 닫으면 다시 뜨지 않는다
  let p = await fresh();
  let r = await loseLast(p);
  assert.deepEqual(r, { wander: true, notice: 'wander' });
  await p.waitForTimeout(200);
  assert.equal(await title(p), '유랑군');
  assert.equal(await p.evaluate(() => __game.W.notice), null, '띄운 안내는 지운다');
  // 안내가 떠 있는 동안 저장된 상태에는 안내가 걸려 있다(이때 닫으면 이어하기에서 다시 안내). 닫은 뒤에는 지워진다
  assert.equal(await p.evaluate(() => { const d = JSON.parse(localStorage.getItem('cheonha.campaign.v1')); return [!!d.W.wander, d.W.notice, d.battle]; }).then(x => x.join()), 'true,wander,');
  await p.click('.mbtns button'); await p.waitForTimeout(150);
  assert.equal(await title(p), ''); assert.equal(await p.evaluate(() => __game.flushNotice()), false);
  assert.equal(await p.evaluate(() => JSON.parse(localStorage.getItem('cheonha.campaign.v1')).W.notice), null, '닫은 뒤 저장에는 안내가 없다');
  await p.close();

  // 2. 마지막 성을 잃은 직후 시즌이 끝나면: 시즌 정산 창이 그대로 있고, 눌러서 끝낼 수 있다
  p = await fresh();
  await p.evaluate(() => { const g = __game, W = g.W; const mine = W.cities.filter(c => c.owner === 0); mine.slice(1).forEach(c => { c.owner = 1; }); g.loseCity(mine[0], 1, 1000, '마지막 성이 함락되었습니다.', 300); W.t = 49; g.checkEnd(); });
  await p.waitForTimeout(300);                                                   // 예전에는 50ms 뒤 유랑군 창이 덮었다
  assert.match(await title(p), /시즌|천하통일/, '시즌 정산 창이 덮이지 않는다');
  assert.equal(await p.evaluate(() => JSON.parse(localStorage.getItem('cheonha.v1')).stats.seasons), 1);
  await p.click('.mbtns button'); await p.waitForTimeout(300);
  assert.equal(await p.evaluate(() => !document.querySelector('#title').hidden && document.querySelector('#modal').hidden), true, '시즌 창을 눌러 제목 화면으로 돌아간다');
  await p.waitForTimeout(200);
  assert.equal(await title(p), '', '시즌이 끝난 뒤에는 유랑군 안내를 띄우지 않는다');
  await p.close();

  // 3. 저장 실패 창도 덮지 않는다
  p = await fresh();
  await p.evaluate(() => { const real = Storage.prototype.setItem; window.__real = real; Storage.prototype.setItem = function (k, v) { if (k === 'cheonha.v1') throw new Error('quota'); return real.call(this, k, v); };
    const g = __game, W = g.W; const mine = W.cities.filter(c => c.owner === 0); mine.slice(1).forEach(c => { c.owner = 1; }); g.loseCity(mine[0], 1, 1000, '마지막 성이 함락되었습니다.', 300); W.t = 49; g.checkEnd(); });
  await p.waitForTimeout(300);
  assert.equal(await title(p), '저장 실패', '저장 실패 창이 덮이지 않는다');
  await p.evaluate(() => { Storage.prototype.setItem = window.__real; });
  await p.click('.mbtns button'); await p.waitForTimeout(300);
  assert.match(await title(p), /시즌|천하통일/, '저장 다시 시도가 눌린다');
  await p.close();

  // 4. 다른 창이 열려 있으면 기다렸다가, 창이 닫히고 처리가 끝난 뒤에 뜬다
  p = await fresh();
  await p.evaluate(() => [...document.querySelectorAll('button')].find(x => /장수/.test(x.textContent) && x.offsetParent).click());
  await p.waitForTimeout(150);
  const open = await title(p); assert.ok(open && open !== '유랑군');
  await loseLast(p);
  await p.waitForTimeout(250);
  assert.equal(await title(p), open, '열려 있던 창을 덮지 않는다'); assert.equal(await p.evaluate(() => __game.W.notice), 'wander', '안내는 걸려 있다');
  await p.click('.mbtns button'); await p.waitForTimeout(150);
  assert.equal(await p.evaluate(() => __game.flushNotice()), true);
  assert.equal(await title(p), '유랑군');
  await p.close();

  // 5. 걸려 있는 안내는 저장되고, 이어하기 직후에 뜬다
  p = await fresh();
  await p.evaluate(() => [...document.querySelectorAll('button')].find(x => /장수/.test(x.textContent) && x.offsetParent).click());
  await p.waitForTimeout(150);
  await loseLast(p);
  await p.waitForTimeout(150);                                                   // 성을 잃은 직후의 시도는 창이 열려 있어 넘어간다
  await p.click('.mbtns button'); await p.waitForTimeout(100);
  assert.equal(await title(p), ''); assert.equal(await p.evaluate(() => __game.W.notice), 'wander');
  await p.evaluate(() => __game.checkpoint());
  await p.reload(); await p.waitForTimeout(400);
  await p.click('#resumeBtn'); await p.waitForTimeout(300);
  assert.equal(await title(p), '유랑군', '이어하기 직후 안내');
  await p.close();

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('wander-notice test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
