// 태수 임명 · 자동 내정 테스트.
// 실행: 저장소 루트에서 `node game/tests/governor.test.cjs` (Playwright와 Chromium 필요)
const path = require('path');
const assert = require('assert');
const { chromium } = require('playwright');

const PAGE = 'file://' + path.resolve(__dirname, '..', 'index.html');

async function open(ctx, errors, fresh = true) {
  const p = await ctx.newPage();
  p.on('pageerror', e => errors.push(e.message));
  p.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await p.goto(PAGE);
  if (fresh) { await p.evaluate(() => localStorage.clear()); await p.reload(); }
  await p.waitForTimeout(500);
  return p;
}

async function endTurn(p) {
  p.evaluate(() => __game.endTurn()).catch(() => {});
  for (let k = 0; k < 12; k++) {
    await p.waitForTimeout(200);
    if (!(await p.$eval('#modal', m => !m.hidden))) continue;
    const btns = await p.$$('.mbtns button');
    const labels = await Promise.all(btns.map(b => b.textContent()));
    const i = labels.findIndex(l => l.includes('나중에') || l.includes('자동'));
    await btns[i >= 0 ? i : 0].click();
  }
}

(async () => {
  const browser = await chromium.launch();
  // 이어하기 확인을 위해 두 페이지가 같은 localStorage를 쓰도록 컨텍스트를 공유한다.
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 720 } });
  const errors = [];
  let p = await open(ctx, errors);
  await p.click('#goBtn');
  await p.waitForTimeout(300);

  // 1. 성 화면에서 태수를 임명하고 방침을 고른다.
  await p.click('#gSet');
  await p.waitForTimeout(200);
  await p.click('.cand[data-g="xunyu"]');
  await p.waitForTimeout(200);
  let st = await p.evaluate(() => { const c = __game.W.cities[__game.W.capital]; return { gov: c.gov, policy: c.policy }; });
  assert.strictEqual(st.gov, 'xunyu', '순욱이 수도 태수가 되어야 한다');
  assert.strictEqual(st.policy, 'bal', '순욱은 균형 발전으로 시작한다');
  assert.ok(await p.$('[data-pol="food"]'), '방침 버튼이 보여야 한다');
  await p.click('[data-pol="food"]');
  assert.strictEqual(await p.evaluate(() => __game.W.cities[__game.W.capital].policy), 'food');

  // 2. 생산 보너스: 순욱(금화 +30%), 식량 우선(+20%)
  const prod = await p.evaluate(() => {
    const g = __game, c = g.W.cities[g.W.capital];
    const on = { f: g.foodProd(c), g: g.goldProd(c) };
    const k = c.gov; c.gov = null; const off = { f: g.foodProd(c), g: g.goldProd(c) }; c.gov = k;
    return { on, off };
  });
  assert.ok(Math.abs(prod.on.f / prod.off.f - 1.2) < 1e-6, '식량 우선 방침은 식량 +20%');
  assert.ok(Math.abs(prod.on.g / prod.off.g - 1.3) < 1e-6, '순욱은 금화 +30%');

  // 3. 무장 태수가 출진하면 그 시간 동안 효과가 멈춘다.
  const away = await p.evaluate(() => {
    const g = __game, W = g.W, c = W.cities[W.capital];
    g.setGov(c, 'guanyu'); c.policy = 'bal';
    const a = g.govActive(c); W.used.guanyu = 1; const b = g.govActive(c); const plan = g.govPlan(c);
    delete W.used.guanyu; W.injured.guanyu = 2; const d = g.govActive(c); delete W.injured.guanyu;
    return { a, b, plan, d };
  });
  assert.ok(away.a && !away.b && !away.d, '출진·부상 중인 무장 태수는 효과가 없어야 한다');
  assert.strictEqual(away.plan, null, '부재 중에는 자동 내정 계획도 없다');

  // 4. 자동 내정은 비축선을 지키며 한 시간에 한 가지만 한다.
  const auto = await p.evaluate(() => {
    const g = __game, W = g.W, c = W.cities[W.capital];
    g.setGov(c, 'xunyu'); c.policy = 'bal';
    W.reserve = 800; W.gold = 800 + 100;
    const before = { ...c.b }; const r1 = g.govStep(); const same = JSON.stringify(before) === JSON.stringify(c.b);
    W.gold = 5000; const r2 = g.govStep();
    const built = Object.keys(c.b).filter(k => c.b[k] !== before[k]);
    return { r1, same, r2, built, gold: W.gold };
  });
  assert.ok(auto.same && auto.r1.length === 0, '비축선 아래로는 건설하지 않는다');
  assert.strictEqual(auto.r2.length, 1, '한 시간에 한 가지만');
  assert.strictEqual(auto.built.length, 1, '건물 하나만 올라가야 한다');
  assert.ok(auto.gold >= 800, '금화가 비축선 아래로 내려가면 안 된다');

  // 5. 위기 때 태수가 긴급 구휼로 반란을 막는다.
  await p.evaluate(() => { const W = __game.W, c = W.cities[W.capital]; c.morale = 12; c.rebel = 2; c.food = 5000; W.t = 3; });
  await endTurn(p);
  const calm = await p.evaluate(() => { const W = __game.W, c = W.cities[W.capital]; return { owner: c.owner, rebel: c.rebel, morale: c.morale }; });
  assert.strictEqual(calm.owner, 0, '태수가 있으면 반란으로 성을 잃지 않아야 한다');
  assert.strictEqual(calm.rebel, 0, '반란 카운트가 풀려야 한다');

  // 6. 저장 후 이어하기에서 태수와 방침이 유지된다.
  await endTurn(p);
  await p.evaluate(() => { const c = __game.W.cities[__game.W.capital]; c.policy = 'calm'; __game.renderWorldUI(); });
  await p.waitForTimeout(100);
  const saved = await p.evaluate(() => JSON.parse(localStorage.getItem('cheonha.campaign.v1') || 'null')?.W.cities.find(c => c.gov)?.policy);
  assert.strictEqual(saved, 'calm', '방침 변경이 자동 저장되어야 한다');
  const p2 = await open(ctx, errors, false);
  assert.ok(await p2.isVisible('#resumeBtn'), '이어하기 버튼이 보여야 한다');
  await p2.click('#resumeBtn');
  await p2.waitForTimeout(400);
  const kept = await p2.evaluate(() => { const c = __game.W.cities[__game.W.capital]; return { gov: c.gov, policy: c.policy, reserve: __game.W.reserve }; });
  assert.deepStrictEqual(kept, { gov: 'xunyu', policy: 'calm', reserve: 800 }, '태수·방침·비축선이 저장되어야 한다');
  await p2.close();

  // 7. 성을 잃으면 태수 자리도 비고, 다른 성으로 옮겨 임명하면 원래 성은 빈다.
  const loss = await p.evaluate(() => {
    const g = __game, W = g.W, cap = W.cities[W.capital];
    const n = W.cities.find(c => c.owner === -1); n.owner = 0;
    g.setGov(n, 'xunyu'); const moved = cap.gov === null && n.gov === 'xunyu';
    g.loseCity(n, 1, 3000, '테스트 함락');
    return { moved, after: n.gov };
  });
  assert.ok(loss.moved, '같은 사람을 다른 성에 임명하면 원래 성은 비어야 한다');
  assert.strictEqual(loss.after, null, '함락된 성의 태수는 해임되어야 한다');

  await p.close();
  await browser.close();
  assert.deepStrictEqual(errors, [], '콘솔 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('governor test: ok');
})().catch(e => { console.error(e); process.exit(1); });
