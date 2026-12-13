// rev1: 사기와 붕괴 규칙을 확인한다. 실행: node tools/test.cjs morale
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
  // 세계가 무작위라 적 부대 수가 달라지지 않도록, 부대 구성을 정해서 전투를 직접 연다 (아군 3, 적 3)
  await p.evaluate(() => {
    const g = __game;
    const eUnits = [['수비장', '守'], ['부장', '副'], ['궁병장', '弓']].map(n => g.enemyGen(n, 900, -1, false));
    g.runBattle({ kind: 'siege', title: '사기 시험', pUnits: ['guanyu', 'zhangfei', 'zhaoyun'].map(k => ({ key: k, troops: 800 })), eUnits, wall: 1, wallDmg: 0, maxRound: 20, size: 'm', forts: { tower: 0, bastion: 0 } });
  });
  await p.waitForTimeout(1200);
  const M = await p.evaluate(() => __game.MORALE);

  // 준비: 평지에 아군 3부대, 적 3부대. 사건을 모은다
  const s0 = await p.evaluate(() => {
    const g = __game, B = g.B;
    window.__ev = []; g.BEV.on('*', e => { if (['morale', 'rally', 'rout', 'desert', 'leader:down'].includes(e.type)) window.__ev.push(e); });
    for (let y = 10; y <= 20; y++) for (let x = 10; x <= 21; x++) { B.m[y][x].t = 'plain'; B.m[y][x].h = 0; }
    const P = B.units.filter(u => u.side === 'p'), E = B.units.filter(u => u.side === 'e');
    window.X = { P, E, place: (u, x, y) => { u.x = u.fx = x; u.y = u.fy = y; u.dead = false; u.routed = false; u.stun = 0; u.defend = false; u.morDrop = 0; u.troops = u.max = 2000; u.hid = false; u.rng = 1; }, reset: () => { B.units.forEach(u => { u.mor = g.MORALE.start; u.morDrop = 0; }); window.__ev.length = 0; B.fled = { p: 0, e: 0 }; } };
    return { start: E.every(u => u.mor === g.MORALE.start) && P.every(u => u.mor === g.MORALE.start + (u.grow ? u.grow.mor : 0)), leader: [B.leader.p === P[0].id, B.leader.e === E[0].id], nP: P.length, nE: E.length };
  });
  assert.ok(s0.start, '적은 기본 사기, 아군 장수는 통솔만큼 더해서 시작한다');
  assert.deepEqual(s0.leader, [true, true], '첫 부대가 대장이다');
  assert.ok(s0.nP >= 3 && s0.nE >= 3);

  // 1. 사기 구간에 따른 공격·방어 배율
  const mul = await p.evaluate(() => { const g = __game; return [100, 80, 79, 50, 49, 30, 29, 0].map(m => g.morMul({ mor: m })); });
  assert.deepEqual(mul, [M.mulHigh, M.mulHigh, 1, 1, M.mulLow, M.mulLow, M.mulShaken, M.mulShaken]);

  // 2. 후방 기습을 당하면 사기가 떨어진다. 정면 공격은 방향으로는 떨어지지 않는다
  const r2 = await p.evaluate(async () => {
    const g = __game, { P, E, place, reset } = window.X; const a = P[1], d = E[1];
    const B_ = g.B; B_.units.forEach(u => { if (u !== a && u !== d) { u.x = 21; u.y = 10 + u.id % 8; } });
    reset(); place(a, 14, 15); place(d, 15, 15); d.troops = d.max = 9000; d.fdx = 1; d.fdy = 0; a.hid = true; B_.phase = 'p';
    await g.doAttack(a, { u: d, x: d.x, y: d.y });
    const rear = d.mor;
    reset(); place(a, 16, 15); place(d, 15, 15); d.troops = d.max = 9000; d.fdx = 1; d.fdy = 0; a.hid = false;
    await g.doAttack(a, { u: d, x: d.x, y: d.y });
    return { rear, front: d.mor };
  });
  assert.equal(r2.rear, M.start - M.surprise - M.rear);
  assert.equal(r2.front, M.start);

  // 3. 큰 피해(최대 병력의 25% 이상)를 한 번에 입으면 떨어진다
  const r3b = await p.evaluate(async () => {
    const g = __game, { P, E, place, reset } = window.X; const a = P[1], d = E[1];
    reset(); place(a, 16, 15); place(d, 15, 15); d.fdx = 1; d.fdy = 0; a.troops = a.max = 30000; d.troops = d.max = 40000; a.hid = false;
    await g.doAttack(a, { u: d, x: d.x, y: d.y });
    return { lost: 40000 - d.troops, mor: d.mor };
  });
  if (r3b.lost >= 10000) assert.equal(r3b.mor, M.start - M.bigHit, '큰 피해로 사기 하락');
  else assert.equal(r3b.mor, M.start);

  // 4. 적을 격파하면 내 사기가 오르고, 주변 적은 떨어진다
  const r4 = await p.evaluate(async () => {
    const g = __game, { P, E, place, reset } = window.X; const a = P[1], a2 = P[2], d = E[1], d2 = E[2];
    reset(); place(a, 16, 15); place(a2, 17, 16); place(d, 15, 15); place(d2, 14, 16); d.troops = 1; d.fdx = 1; d.fdy = 0; g.B.phase = 'p';
    await g.doAttack(a, { u: d, x: d.x, y: d.y });
    return { killer: a.mor, friend: a2.mor, foeNear: d2.mor, dead: d.dead };
  });
  assert.equal(r4.dead, true);
  assert.equal(r4.killer, M.start + M.kill);
  assert.equal(r4.friend, M.start + M.killNear);
  assert.equal(r4.foeNear, M.start - M.allyLost);

  // 5. 대장이 격파되면 그 편 전체가 크게 떨어지고 leader:down 이 나온다
  const r5 = await p.evaluate(async () => {
    const g = __game, { P, E, place, reset } = window.X; const a = P[1], L = E[0], far = E[2];
    reset(); place(a, 16, 15); place(L, 15, 15); place(far, 11, 11); L.troops = 1; L.fdx = 1; L.fdy = 0; g.B.phase = 'p';
    await g.doAttack(a, { u: L, x: L.x, y: L.y });
    return { far: far.mor, ev: window.__ev.filter(e => e.type === 'leader:down').map(e => e.side) };
  });
  assert.equal(r5.far, M.start - M.leaderLost, '멀리 있는 부대도 대장 패배의 영향을 받는다');
  assert.deepEqual(r5.ev, ['e']);

  // 6. 연쇄 붕괴 제한: 아군을 잃어서 떨어지는 사기는 바닥(softFloor) 아래로 내려가지 않고, 한 라운드 하락에는 상한이 있다
  const r6 = await p.evaluate(() => {
    const g = __game, { E, reset } = window.X, u = E[1]; reset(); u.dead = false; u.routed = false;
    u.mor = 20; g.addMor(u, -30, '시험', { soft: true }); const soft = u.mor;
    u.mor = 12; u.morDrop = 0; g.addMor(u, -30, '시험', { soft: true }); const below = u.mor;
    u.mor = 90; u.morDrop = 0; g.addMor(u, -30, '시험'); g.addMor(u, -30, '시험'); const capped = u.mor;
    return { soft, below, capped, dead: u.dead };
  });
  assert.equal(r6.soft, M.softFloor); assert.equal(r6.below, 12, '이미 바닥 아래면 더 내려가지 않는다');
  assert.equal(r6.capped, 90 - M.roundCap); assert.equal(r6.dead, false);

  // 7. 직접 타격으로 사기가 0 이 되면 붕괴한다. 병력 절반이 살아 돌아오고, 주변 아군은 흔들리지만 따라 무너지지 않는다
  const r7 = await p.evaluate(() => {
    const g = __game, B = g.B, { E, place, reset } = window.X, u = E[1], n = E[2]; reset(); place(u, 15, 15); place(n, 15, 16); u.troops = 1000; n.mor = 18;
    u.mor = 5; g.addMor(u, -10, '시험');
    return { dead: u.dead, routed: u.routed, fled: B.fled.e, near: n.mor, nearDead: n.dead, ev: window.__ev.filter(e => e.type === 'rout').length };
  });
  assert.deepEqual([r7.dead, r7.routed], [true, true]);
  assert.equal(r7.fled, Math.round(1000 * M.fledRate));
  assert.equal(r7.near, Math.min(18, M.softFloor), '옆 부대는 바닥까지만 떨어진다'); assert.equal(r7.nearDead, false);
  assert.equal(r7.ev, 1);

  // 8. 라운드가 바뀔 때: 방어 태세·대장 곁은 회복, 포위는 하락, 동요한 부대는 병력이 이탈한다
  const r8 = await p.evaluate(() => {
    const g = __game, B = g.B, { P, E, place, reset } = window.X; reset(); B.units.forEach(u => { u.dead = false; u.routed = false; u.x = 21; u.y = 10 + u.id % 8; u.defend = false; });
    const L = P[0], d = P[1], s = P[2], e0 = E[0], e1 = E[1], e2 = E[2];
    place(L, 11, 11); place(d, 12, 11); d.defend = true; d.mor = 50;          // 대장 곁에서 방어: 재정비 + 대장 곁 + 숨 돌림
    place(s, 16, 16); s.mor = 25; s.troops = 1000;                            // 포위 + 동요
    place(e0, 15, 16); place(e1, 17, 16); place(e2, 16, 15);
    g.roundMorale();
    return { d: d.mor, s: s.mor, troops: s.troops, drop: s.morDrop, desert: window.__ev.filter(e => e.type === 'desert').map(e => [e.unit.id === s.id, e.lost]) };
  });
  assert.equal(r8.d, 50 + M.rallyDefend + M.rallyLeader + M.calm);
  assert.equal(r8.s, 25 - M.surround);
  assert.equal(r8.troops, 1000 - Math.round(1000 * M.desertRate));
  assert.equal(r8.drop, 0, '라운드 하락 상한은 매 라운드 비워진다');
  assert.deepEqual(r8.desert, [[true, Math.round(1000 * M.desertRate)]]);

  // 9. 규칙을 끄면 아무 일도 없다
  const r9 = await p.evaluate(() => { const g = __game, { E } = window.X, u = E[1]; u.dead = false; u.mor = 60; g.MORALE.on = false; g.addMor(u, -50, '시험'); const m = u.mor, k = g.morMul({ mor: 10 }); g.MORALE.on = true; return [m, k]; });
  assert.deepEqual(r9, [60, 1]);

  // 10. 부대 카드에 사기가 보인다
  await p.evaluate(() => { const g = __game, u = g.B.units.find(x => x.side === 'p' && !x.dead); u.mor = 85; g.B.phase = 'p'; g.selectUnit(u); });
  assert.match(await p.innerText('#ucard'), /사기\s*85 · 고양/);

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('morale test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
