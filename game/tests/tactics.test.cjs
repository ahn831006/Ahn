// rev1: 기습·매복·측면·후방 공격 규칙을 확인한다. 실행: node game/tests/tactics.test.cjs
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
  const TAC = await p.evaluate(() => __game.TAC);

  // 공성전 직접 지휘로 들어간다
  await p.evaluate(async () => {
    const g = __game;
    for (const c of g.W.cities) {
      if (c.owner === 0) continue;
      g.sortie(c.id);
      await new Promise(r => setTimeout(r, 60));
      if (!document.querySelector('#modal').hidden && document.querySelector('#sGen')) break;
    }
  });
  await p.click('.mbtns button >> nth=0');
  await p.waitForTimeout(1200);

  // 1. 시작할 때 모든 부대가 방향을 갖고, 멀리 떨어진 아군은 은신 상태다
  const s1 = await p.evaluate(() => { const u = __game.B.units; return { faced: u.every(x => x.fdx != null && Math.abs(x.fdx) + Math.abs(x.fdy) === 1), hid: u.filter(x => x.side === 'p').every(x => x.hid === true) }; });
  assert.ok(s1.faced, '모든 부대에 방향이 있다');
  assert.ok(s1.hid, '성 밖 멀리서 시작한 아군은 적에게 보이지 않는다');

  // 2. 방향 판정
  const ang = await p.evaluate(() => {
    const g = __game, d = { x: 5, y: 5, fdx: 1, fdy: 0 }, q = (x, y) => g.angleOf(d, x, y);
    return { rear: q(4, 5), rear2: q(3, 5), front: q(6, 5), flank: q(5, 6), flank2: q(5, 4), diag: q(4, 4), none: g.angleOf({ x: 5, y: 5 }, 4, 5) };
  });
  assert.deepEqual(ang, { rear: 'rear', rear2: 'rear', front: 'front', flank: 'flank', flank2: 'flank', diag: 'flank', none: 'front' });

  // 3. 전술 보정 값
  const t = await p.evaluate(() => {
    const g = __game, d = () => ({ x: 5, y: 5, fdx: 1, fdy: 0, defend: false }), r = o => [+o.mul.toFixed(2), o.noCounter, o.label];
    const o = {};
    o.front = r(g.tac({ x: 6, y: 5, hid: false }, d()));
    o.flank = r(g.tac({ x: 5, y: 6, hid: false }, d()));
    o.rear = r(g.tac({ x: 4, y: 5, hid: false }, d()));
    o.surprise = r(g.tac({ x: 6, y: 5, hid: true }, d()));
    o.ambush = r(g.tac({ x: 6, y: 5, hid: true, hidF: true }, d()));
    o.both = r(g.tac({ x: 4, y: 5, hid: true }, d()));
    o.guarded = r(g.tac({ x: 6, y: 5, hid: true }, { ...d(), defend: true }));
    return o;
  });
  assert.deepEqual(t.front, [1, false, '']);
  assert.deepEqual(t.flank, [1 + TAC.flank, false, '측면']);
  assert.deepEqual(t.rear, [1 + TAC.rear, true, '후방']);
  assert.deepEqual(t.surprise, [1 + TAC.surprise, true, '기습']);
  assert.deepEqual(t.ambush, [1 + TAC.ambush, true, '매복']);
  assert.deepEqual(t.both, [+(1 + TAC.surprise + TAC.rear).toFixed(2), true, '기습·후방']);
  assert.deepEqual(t.guarded, [1, false, ''], '방어 태세인 부대는 기습당하지 않는다');

  // 4. 은신 판정: 평지는 적 시야 안이면 들키고, 숲은 2칸 안까지 와야 들킨다
  const h = await p.evaluate(() => {
    const g = __game, B = g.B, me = B.units.find(u => u.side === 'p'), es = B.units.filter(u => u.side === 'e'), e = es[0];
    B.units.forEach(u => { if (u !== me && u !== e) u.dead = true; });
    const set = (t) => { B.m[15][15].t = t; };
    me.x = 15; me.y = 15; const o = {};
    set('plain'); e.x = 15; e.y = 18; o.plain3 = g.enemySees(me);
    e.x = 21; e.y = 21; o.plainFar = g.enemySees(me);
    set('forest'); e.x = 15; e.y = 18; o.forest3 = g.enemySees(me);
    e.x = 15; e.y = 17; o.forest2 = g.enemySees(me);
    set('forest'); e.x = 15; e.y = 18; g.markHidden('p'); o.mark = [me.hid, me.hidF];
    set('plain'); B.units.forEach(u => { u.dead = false; });
    return o;
  });
  assert.deepEqual(h, { plain3: true, plainFar: false, forest3: false, forest2: true, mark: [true, true] });

  // 5. 실제 공격: 뒤에서 기습하면 반격이 없고 피해가 크다. 정면에서 치면 반격을 받는다
  const a = await p.evaluate(async () => {
    const g = __game, B = g.B, me = B.units.find(u => u.side === 'p' && u.cls !== 'heal'), e = B.units.find(u => u.side === 'e');
    B.units.forEach(u => { if (u !== me && u !== e) u.dead = true; });
    B.m[15][15].t = 'plain'; B.m[15][16].t = 'plain'; B.m[15][14].t = 'plain';
    const reset = () => { me.troops = me.max = 1000; e.troops = e.max = 3000; e.x = 15; e.y = 15; e.fdx = 1; e.fdy = 0; e.defend = false; e.stun = 0; e.rng = 1; me.rng = 1; };
    const o = {};
    reset(); me.x = 14; me.y = 15; me.hid = true; me.hidF = false;
    await g.doAttack(me, { u: e, x: e.x, y: e.y });
    o.rearDmg = 3000 - e.troops; o.rearCounter = 1000 - me.troops; o.turned = [e.fdx, e.fdy]; o.revealed = me.hid;
    reset(); me.x = 16; me.y = 15; me.hid = false;
    await g.doAttack(me, { u: e, x: e.x, y: e.y });
    o.frontDmg = 3000 - e.troops; o.frontCounter = 1000 - me.troops; o.myFace = [me.fdx, me.fdy];
    return o;
  });
  assert.equal(a.rearCounter, 0, '뒤에서 기습하면 반격이 없다');
  assert.ok(a.frontCounter > 0, '정면에서 치면 반격을 받는다');
  // 피해에는 ±10% 무작위가 있다. 배율 1.55 와 1.0 의 차이는 그보다 크다
  assert.ok(a.rearDmg > a.frontDmg * 1.2, `기습·후방 피해(${a.rearDmg})가 정면 피해(${a.frontDmg})보다 뚜렷이 크다`);
  assert.deepEqual(a.turned, [-1, 0], '맞은 부대는 공격자 쪽으로 돌아선다');
  assert.equal(a.revealed, false, '공격하면 은신이 풀린다');
  assert.deepEqual(a.myFace, [-1, 0], '공격자는 대상을 바라본다');

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('tactics test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
