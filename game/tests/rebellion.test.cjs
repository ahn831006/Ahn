// 반란으로 성을 잃을 때의 회귀 테스트.
// 실행: 저장소 루트에서 `node game/tests/rebellion.test.cjs` (Playwright와 Chromium 필요)
const path = require('path');
const assert = require('assert');
const { chromium } = require('playwright');

const PAGE = 'file://' + path.resolve(__dirname, '..', 'index.html');

async function open(browser, errors) {
  const p = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  p.on('pageerror', e => errors.push(e.message));
  p.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await p.goto(PAGE);
  await p.waitForTimeout(500);
  await p.click('#goBtn');
  return p;
}

// 턴 종료를 누르고, 뜨는 창은 "나중에"/"자동 전투"를 우선 골라 닫는다.
async function endTurn(p) {
  p.evaluate(() => __game.endTurn()).catch(() => {});
  const titles = [];
  for (let k = 0; k < 15; k++) {
    await p.waitForTimeout(200);
    if (!(await p.$eval('#modal', m => !m.hidden))) continue;
    titles.push(await p.$eval('#mbox h2', e => e.textContent));
    const btns = await p.$$('.mbtns button');
    const labels = await Promise.all(btns.map(b => b.textContent()));
    const i = labels.findIndex(l => l.includes('나중에') || l.includes('자동'));
    await btns[i >= 0 ? i : 0].click();
  }
  return titles;
}

(async () => {
  const browser = await chromium.launch();
  const errors = [];

  // 1. 마지막 성을 반란으로 잃으면 유랑군으로 전환된다.
  let p = await open(browser, errors);
  await p.evaluate(() => { const W = __game.W; const c = W.cities[W.capital]; c.morale = 5; c.rebel = 1; W.t = 3; });
  const titles = await endTurn(p);
  const r1 = await p.evaluate(() => {
    const W = __game.W;
    return { mine: W.cities.filter(c => c.owner === 0).length, rebels: W.cities.filter(c => c.owner === 8).length, wander: W.wander };
  });
  assert.strictEqual(r1.mine, 0, '아군 성이 남아 있으면 안 된다');
  assert.strictEqual(r1.rebels, 1, '반란군이 성을 차지해야 한다');
  assert.ok(r1.wander, '유랑군으로 전환되어야 한다');
  assert.ok(titles.includes('유랑군'), '유랑군 안내 창이 떠야 한다');
  await p.close();

  // 2. 수도를 반란으로 잃고 다른 성이 남으면 수도가 옮겨지고 유랑군은 되지 않는다.
  p = await open(browser, errors);
  const other = await p.evaluate(() => {
    const W = __game.W; const cap = W.cities[W.capital];
    const n = W.cities.find(c => c.owner === -1); n.owner = 0; n.morale = 70;
    cap.morale = 5; cap.rebel = 1; W.t = 3; return n.id;
  });
  await endTurn(p);
  const r2 = await p.evaluate(() => ({ capital: __game.W.capital, capOwner: __game.W.cities[__game.W.capital].owner, wander: __game.W.wander }));
  assert.strictEqual(r2.capital, other, '남은 성으로 수도가 옮겨져야 한다');
  assert.strictEqual(r2.capOwner, 0);
  assert.strictEqual(r2.wander, null);
  await p.close();

  assert.deepStrictEqual(errors, [], '콘솔 오류가 없어야 한다');
  await browser.close();
  console.log('passed: rebellion → wanderer, capital relocation');
})().catch(e => { console.error(e); process.exit(1); });
