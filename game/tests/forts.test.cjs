// rev1: 방어 시설(방어탑·보루), 설계도, 성 규모별 성문 내구를 확인한다. 실행: node game/tests/forts.test.cjs
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;

(async () => {
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 720 } });
  const errors = [];
  const p = await ctx.newPage();
  p.on('pageerror', e => errors.push(e.message));
  await p.goto(PAGE);
  await p.evaluate(() => localStorage.clear());
  await p.reload();
  await p.waitForTimeout(400);
  await p.click('#goBtn');
  await p.waitForTimeout(300);
  const F = await p.evaluate(() => __game.FORT);

  // 1. 건설: 방어탑은 금화만, 최대 2기. 보루는 설계도가 있어야 하고 지으면 1장 줄어든다
  const b = await p.evaluate(() => {
    const g = __game, W = g.W, c = W.cities[W.capital], o = {};
    W.gold = 5000;
    o.bpStart = g.STATS.bp || 0;
    o.noBp = g.fortBlock(c, 'bastion');
    o.t1 = g.buildFort(c, 'tower'); o.t2 = g.buildFort(c, 'tower'); o.t3 = g.buildFort(c, 'tower');
    o.goldAfterTowers = W.gold;
    o.b0 = g.buildFort(c, 'bastion');
    g.gainBlueprint(1, '시험');
    o.b1 = g.buildFort(c, 'bastion'); o.b2 = g.buildFort(c, 'bastion');
    o.forts = { ...c.forts }; o.gold = W.gold; o.bp = g.STATS.bp;
    o.saved = JSON.parse(localStorage.getItem('cheonha.v1')).stats.bp;
    const other = W.cities.find(x => x.owner !== 0); o.notMine = g.fortBlock(other, 'tower');
    W.gold = 0; c.forts.tower = 0; o.poor = g.fortBlock(c, 'tower'); c.forts.tower = 2; W.gold = 5000;
    return o;
  });
  assert.equal(b.bpStart, 0);
  assert.equal(b.noBp, '설계도 없음');
  assert.deepEqual([b.t1, b.t2, b.t3], [true, true, false], '방어탑은 2기까지');
  assert.equal(b.goldAfterTowers, 5000 - 2 * F.tower.cost);
  assert.deepEqual([b.b0, b.b1, b.b2], [false, true, false], '보루는 설계도가 있어야 하고 1기까지');
  assert.deepEqual(b.forts, { tower: 2, bastion: 1 });
  assert.equal(b.gold, 5000 - 2 * F.tower.cost - F.bastion.cost);
  assert.equal(b.bp, 0, '설계도 1장 소모'); assert.equal(b.saved, 0, '설계도 수는 영구 저장');
  assert.equal(b.notMine, '내 성이 아님'); assert.equal(b.poor, '금화 부족');

  // 2. 성 화면에 방어 시설 칸과 버튼이 보인다
  await p.evaluate(() => { const g = __game; g.W.cities[g.W.capital].forts = { tower: 1, bastion: 0 }; g.renderWorldUI(); });
  assert.match(await p.innerText('#side'), /방어 시설 · 설계도 0장/);
  assert.ok(await p.isDisabled('[data-fort="bastion"]'), '설계도가 없으면 보루 버튼이 꺼져 있다');
  await p.click('[data-fort="tower"]');
  assert.equal(await p.evaluate(() => __game.W.cities[__game.W.capital].forts.tower), 2, '버튼으로 방어탑 건설');

  // 3. 자동 전투 방어력: 방어탑 1기당 +8%, 보루 +15%
  const mul = await p.evaluate(() => { const g = __game; return [g.fortMul({ forts: { tower: 0, bastion: 0 } }), g.fortMul({ forts: { tower: 2, bastion: 0 } }), g.fortMul({ forts: { tower: 2, bastion: 1 } }), g.fortMul({})]; });
  assert.deepEqual(mul.map(x => +x.toFixed(2)), [1, 1.16, 1.31, 1]);

  // 4. 방어전 직접 지휘: 방어탑이 성문 근처의 적을 쏘고, 성문이 부서지면 멈춘다. 보루는 관청 주변 수비만 올린다
  const d = await p.evaluate(async () => {
    const g = __game, W = g.W, c = W.cities[W.capital]; c.forts = { tower: 2, bastion: 1 }; c.troops = 3000; c.wallDmg = 0;
    g.defendCity(c, { o: 1, send: 1500, from: null });
    await new Promise(r => setTimeout(r, 80));
    document.querySelector('.mbtns button').click();
    await new Promise(r => setTimeout(r, 900));
    const B = g.B, o = { towers: B.towers.length, bastion: B.bastion, gateMax: B.gates[0].max, size: c.size, wall: c.b.wall };
    const es = B.units.filter(u => u.side === 'e'), e0 = es[0], gate = B.gates[0];
    es.forEach(u => { u.x = 20; u.y = 20; });
    const far = e0.troops; g.towerFire(); o.farHit = far - e0.troops;
    e0.x = gate.x + 2; e0.y = gate.y; const t0 = e0.troops; g.towerFire(); o.hit = t0 - e0.troops;
    gate.hp = 0; const t1 = e0.troops; g.towerFire(); o.afterGate = t1 - e0.troops; o.alive = g.towersAlive().length;
    const me = B.units.find(u => u.side === 'p');
    me.x = 2; me.y = 3; o.near = g.bastionMul(me); me.x = 6; me.y = 6; o.away = g.bastionMul(me);
    e0.x = 2; e0.y = 1; o.enemy = g.bastionMul(e0);
    return o;
  });
  const GS = await p.evaluate(() => __game.GATE_SIZE);
  assert.equal(d.towers, 2); assert.equal(d.bastion, true);
  assert.equal(d.gateMax, Math.round((500 + 380 * d.wall) * GS[d.size]), '성 규모에 따라 성문 내구가 달라진다');
  assert.equal(d.farHit, 0, '사거리 밖은 쏘지 않는다');
  assert.equal(d.hit, F.tower.dmg, '성문 근처의 적 한 부대에 방어탑 한 기만 닿는다');
  assert.equal(d.afterGate, 0, '성문이 부서지면 그 방어탑은 멈춘다');
  assert.equal(d.alive, 1);
  assert.equal(+d.near.toFixed(2), 1 + F.bastion.def); assert.equal(d.away, 1); assert.equal(d.enemy, 1, '보루는 수비 측에만 적용');

  // 5. 성을 잃으면 보루는 부서지고 방어탑은 남은 수만 넘어간다. 예전 저장에는 빈 값으로 채워진다
  const f = await p.evaluate(() => __game.normalizeSave({ R: {}, W: { cities: [{ id: 0 }, { id: 1, forts: { tower: 1, bastion: 0 } }] } }).W.cities.map(x => x.forts));
  assert.deepEqual(f, [{ tower: 0, bastion: 0 }, { tower: 1, bastion: 0 }]);
  const p2 = await ctx.newPage();
  p2.on('pageerror', e => errors.push(e.message));
  await p2.goto(PAGE);
  await p2.evaluate(() => localStorage.clear());
  await p2.reload();
  await p2.waitForTimeout(400);
  await p2.click('#goBtn');
  await p2.waitForTimeout(300);
  const lost = await p2.evaluate(() => { const g = __game, c = g.W.cities[g.W.capital]; c.forts = { tower: 2, bastion: 1 }; g.loseCity(c, 1, 500, '시험'); return { forts: c.forts, owner: c.owner }; });
  assert.deepEqual(lost, { forts: { tower: 1, bastion: 0 }, owner: 1 });

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('forts test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
