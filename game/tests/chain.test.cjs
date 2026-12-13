// rev1: 연쇄 행동(격파 후 추가 이동·추가 공격)을 확인한다. 실행: node tools/test.cjs chain
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;

(async () => {
  const browser = await chromium.launch();
  const p = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  const errors = [];
  p.on('pageerror', e => errors.push(e.message));
  await p.goto(PAGE);
  await p.evaluate(() => localStorage.clear());
  await p.reload();
  await p.waitForTimeout(400);
  await p.click('#goBtn');
  await p.waitForTimeout(300);
  await p.evaluate(() => {
    const g = __game;
    for (const c of g.W.cities) {
      if (c.owner === 0) continue;
      // 소도시가 900명 이하일 때 적이 한 부대만 나온다. 이 시나리오는 적 셋이 필요하다.
      const previous = c.troops;
      c.troops = 2700;
      g.sortie(c.id);
      // 출진 창을 연 도시만 시험용 수비 병력을 유지한다.
      if (!document.querySelector('#modal').hidden && document.querySelector('#sGen')) break;
      c.troops = previous;
    }
  });
  await p.click('.mbtns button >> nth=0');
  await p.waitForSelector('#nx');
  await p.evaluate(() => { window.__ev = []; __game.BEV.on('chain', e => window.__ev.push(e)); });

  // 준비: 아군 관우(일반)·조운(추가 공격 장수)과 적 셋만 남기고 평지에 세운다
  const setup = await p.evaluate(() => {
    const g = __game, B = g.B, U = B.units;
    const gy = U.find(u => u.key === 'guanyu'), zy = U.find(u => u.key === 'zhaoyun'), es = U.filter(u => u.side === 'e');
    U.forEach(u => { if (u !== gy && u !== zy && !es.includes(u)) u.dead = true; });
    for (let y = 12; y <= 18; y++) for (let x = 12; x <= 20; x++) { B.m[y][x].t = 'plain'; B.m[y][x].h = 0; }
    window.T = { gy, zy, es };
    const place = (u, x, y) => { u.x = u.fx = x; u.y = u.fy = y; u.dead = false; u.stun = 0; u.defend = false; u.acted = false; u.moved = false; u.chained = false; u.chain = null; u.killNow = false; };
    window.place = place;
    return { n: es.length, kinds: [g.GENS.zhaoyun.chain, g.GENS.guanyu.chain || null], on: g.CHAIN.on };
  });
  assert.equal(setup.n, 3); assert.deepEqual(setup.kinds, ['attack', null]); assert.equal(setup.on, true);

  // 1. 일반 장수가 격파 → 행동이 끝나지 않고 '이동만' 연쇄. 공격 대상이 없고 필살기 버튼이 없다
  const r1 = await p.evaluate(async () => {
    const g = __game, B = g.B, { gy, es } = window.T, [e1, e2] = es;
    place(gy, 16, 15); place(e1, 15, 15); place(e2, 17, 15); e1.troops = 1; e2.troops = e2.max = 3000; gy.troops = gy.max = 2000; gy.mp = 100;
    B.phase = 'p'; B.selU = gy; B.state = 'act';
    await g.doAttack(gy, { u: e1, x: e1.x, y: e1.y });
    g.finishAct(gy);
    const o = { dead: e1.dead, acted: gy.acted, chain: gy.chain, chained: gy.chained, hint: document.querySelector('#hint').textContent, targets: g.attackTargetsFrom(gy, gy.x, gy.y).length };
    g.selectUnit(gy);
    o.skillBtn = !!document.querySelector('#aS'); o.attackDisabled = document.querySelector('#aA').disabled;
    // 연쇄 이동을 마치면(대기) 행동이 끝난다
    g.finishAct(gy);
    o.after = { acted: gy.acted, chain: gy.chain, chained: gy.chained };
    return o;
  });
  assert.equal(r1.dead, true);
  assert.equal(r1.acted, false, '격파한 부대는 아직 행동이 남았다');
  assert.equal(r1.chain, 'move'); assert.equal(r1.chained, true);
  assert.match(r1.hint, /연쇄 행동.*공격 불가/);
  assert.equal(r1.targets, 0, '이동만 연쇄 중에는 옆에 적이 있어도 공격할 수 없다');
  assert.equal(r1.skillBtn, false); assert.equal(r1.attackDisabled, true);
  assert.deepEqual(r1.after, { acted: true, chain: null, chained: true });

  // 2. 조운은 추가 공격까지. 연쇄 중에 또 격파해도 다시 얻지 못한다
  const r2 = await p.evaluate(async () => {
    const g = __game, B = g.B, { zy, gy, es } = window.T, [e1, e2] = es;
    gy.dead = true; place(zy, 16, 15); place(e1, 15, 15); place(e2, 17, 15); e1.troops = 1; e2.troops = 1; zy.troops = zy.max = 2000;
    B.phase = 'p'; B.selU = zy; B.state = 'act';
    await g.doAttack(zy, { u: e1, x: e1.x, y: e1.y });
    g.finishAct(zy);
    const o = { chain: zy.chain, acted: zy.acted, targets: g.attackTargetsFrom(zy, zy.x, zy.y).length };
    await g.doAttack(zy, { u: e2, x: e2.x, y: e2.y });
    g.finishAct(zy);
    o.after = { acted: zy.acted, chain: zy.chain, e2dead: e2.dead };
    return o;
  });
  assert.equal(r2.chain, 'attack'); assert.equal(r2.acted, false); assert.equal(r2.targets, 1, '추가 공격 장수는 연쇄 중에도 공격할 수 있다');
  assert.deepEqual(r2.after, { acted: true, chain: null, e2dead: true }, '연쇄 중의 격파로는 다시 연쇄를 얻지 못한다');

  // 3. 이벤트: 두 번 나왔고 종류가 맞다
  const ev = await p.evaluate(() => window.__ev.map(e => [e.unit.key, e.kind]));
  assert.deepEqual(ev, [['guanyu', 'move'], ['zhaoyun', 'attack']]);

  // 4. 반격으로 낸 격파는 연쇄가 되지 않는다. 격파하지 못한 행동도 마찬가지
  const r4 = await p.evaluate(async () => {
    const g = __game, B = g.B, { gy, es } = window.T, e1 = es[0];
    place(gy, 16, 15); place(e1, 15, 15); gy.troops = gy.max = 5000; e1.troops = e1.max = 5; e1.rng = 1; gy.rng = 1; e1.fdx = 1; e1.fdy = 0; gy.fdx = -1; gy.fdy = 0;
    B.phase = 'e'; // 적 차례에 적이 공격했다가 아군의 반격에 격파됨
    e1.troops = e1.max = 300; gy.hid = false; e1.hid = false;
    await g.doAttack(e1, { u: gy, x: gy.x, y: gy.y });
    const o = { e1dead: e1.dead, killNow: !!gy.killNow };
    B.phase = 'p'; place(e1, 15, 15); e1.troops = e1.max = 9000;
    await g.doAttack(gy, { u: e1, x: e1.x, y: e1.y }); g.finishAct(gy);
    o.noKill = { acted: gy.acted, chain: gy.chain };
    return o;
  });
  if (r4.e1dead) assert.equal(r4.killNow, false, '반격으로 낸 격파는 세지 않는다');
  assert.deepEqual(r4.noKill, { acted: true, chain: null });

  // 5. 규칙을 끄면 연쇄가 없다. 라운드가 바뀌면 다시 얻을 수 있다
  const r5 = await p.evaluate(async () => {
    const g = __game, B = g.B, { gy, es } = window.T, e1 = es[0];
    g.CHAIN.on = false; place(gy, 16, 15); place(e1, 15, 15); e1.troops = 1; B.phase = 'p';
    await g.doAttack(gy, { u: e1, x: e1.x, y: e1.y }); g.finishAct(gy);
    const off = { acted: gy.acted, chain: gy.chain };
    g.CHAIN.on = true; gy.chained = true; place(e1, 15, 15); e1.troops = 1; gy.acted = false;
    gy.chained = true; await g.doAttack(gy, { u: e1, x: e1.x, y: e1.y }); g.finishAct(gy);
    const used = { acted: gy.acted, chain: gy.chain };
    return { off, used };
  });
  assert.deepEqual(r5.off, { acted: true, chain: null });
  assert.deepEqual(r5.used, { acted: true, chain: null }, '이번 라운드에 이미 얻었으면 다시 얻지 못한다');

  // 6. 적 AI도 격파하면 한 번 더 움직인다
  const r6 = await p.evaluate(async () => {
    const g = __game, B = g.B, { gy, es } = window.T, e1 = es[0];
    window.__ev.length = 0; g.SIM.fast = true;
    place(e1, 15, 15); place(gy, 16, 15); e1.troops = e1.max = 4000; e1.mp = 0; gy.troops = 1; e1.guard = false; e1.alert = true; B.phase = 'e';
    await g.aiAct(e1);
    g.SIM.fast = false;
    return { gyDead: gy.dead, ev: window.__ev.map(e => [e.unit.side, e.kind]), chain: e1.chain, chained: e1.chained };
  });
  assert.equal(r6.gyDead, true);
  assert.deepEqual(r6.ev, [['e', 'move']]);
  assert.equal(r6.chain, null); assert.equal(r6.chained, true);

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('chain test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
