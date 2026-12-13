// rev1: 전투 이벤트 창구(BEV)와 대사 데이터 구조를 확인한다. 실행: node tools/test.cjs events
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

  // 모든 이벤트를 모은다
  await p.evaluate(() => { window.__ev = []; __game.BEV.on('*', e => window.__ev.push(e)); });
  // 사기 관련 이벤트(morale·rally·leader:down)는 morale 테스트에서 따로 본다
  const take = () => p.evaluate(() => { const a = window.__ev.filter(e => e.type !== 'morale' && e.type !== 'rally' && e.type !== 'leader:down').map(e => JSON.parse(JSON.stringify(e))); window.__ev.length = 0; return a; });

  // 1. 공성전 시작 → battle:start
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
  let ev = await take();
  const st = ev.find(e => e.type === 'battle:start');
  assert.ok(st, 'battle:start 가 나온다');
  assert.equal(st.kind, 'siege');
  assert.ok(st.units.length >= 2 && st.units.every(u => 'id' in u && 'side' in u && 'troops' in u && 'x' in u));

  // 2. 뒤에서 기습 → attack(후방·기습, 반격 없음) + hit, counter 없음
  await p.evaluate(async () => {
    const g = __game, B = g.B, me = B.units.find(u => u.side === 'p' && u.cls !== 'heal'), e = B.units.find(u => u.side === 'e');
    window.__me = me; window.__e = e;
    B.units.forEach(u => { if (u !== me && u !== e) u.dead = true; });
    [14, 15, 16].forEach(x => { B.m[15][x].t = 'plain'; });
    me.troops = me.max = 1000; e.troops = e.max = 3000; e.x = 15; e.y = 15; e.fdx = 1; e.fdy = 0; e.rng = 1; me.rng = 1; e.stun = 0; e.defend = false;
    me.x = 14; me.y = 15; me.hid = true; me.hidF = false;
    await g.doAttack(me, { u: e, x: e.x, y: e.y });
  });
  ev = await take();
  assert.deepEqual(ev.map(e => e.type), ['attack', 'hit'], '기습·후방 공격은 반격 이벤트가 없다');
  assert.equal(ev[0].angle, 'rear'); assert.equal(ev[0].surprise, true); assert.equal(ev[0].ambush, false);
  assert.equal(ev[0].noCounter, true); assert.equal(ev[0].label, '기습·후방');
  assert.equal(ev[1].src.id, ev[0].attacker.id); assert.ok(ev[1].dmg > 0); assert.equal(ev[1].killed, false);
  assert.equal(ev[1].target.troops, 3000 - ev[1].dmg, '이벤트의 부대 값은 피해가 반영된 뒤의 값');

  // 3. 정면 공격 → attack, hit, counter, hit
  await p.evaluate(async () => {
    const g = __game, me = window.__me, e = window.__e;
    e.fdx = 1; e.fdy = 0; me.x = 16; me.y = 15; me.hid = false;
    await g.doAttack(me, { u: e, x: e.x, y: e.y });
  });
  ev = await take();
  assert.deepEqual(ev.map(e => e.type), ['attack', 'hit', 'counter', 'hit']);
  assert.equal(ev[0].angle, 'front'); assert.equal(ev[0].label, '');
  assert.equal(ev[2].attacker.id, ev[0].target.id, '반격하는 쪽은 맞은 부대');

  // 4. 격파 → hit(killed) 뒤에 retreat
  await p.evaluate(async () => { const g = __game, me = window.__me, e = window.__e; e.troops = 1; await g.doAttack(me, { u: e, x: e.x, y: e.y }); });
  ev = await take();
  assert.deepEqual(ev.map(e => e.type), ['attack', 'hit', 'retreat']);
  assert.equal(ev[1].killed, true); assert.equal(ev[2].unit.id, ev[0].target.id); assert.equal(ev[2].by.id, ev[0].attacker.id);

  // 5. 받는 쪽에서 오류가 나도 규칙은 멈추지 않는다. 구독 해제가 된다
  const iso = await p.evaluate(() => {
    const g = __game; let n = 0;
    const off1 = g.BEV.on('x:test', () => { throw new Error('연출 코드 오류'); });
    const off2 = g.BEV.on('x:test', () => { n++; });
    const orig = console.error; console.error = () => {};
    g.BEV.emit('x:test', {}); off2(); g.BEV.emit('x:test', {}); off1();
    console.error = orig;
    return { n, recent: g.BEV.recent(1)[0].type };
  });
  assert.deepEqual(iso, { n: 1, recent: 'x:test' });

  // 6. 대사: 장수 전용 → 공용 → 없음
  const ln = await p.evaluate(() => {
    const g = __game, first = a => a[0];
    return { hero: g.lineFor('battle:start', 'guanyu', first), any: g.lineFor('battle:start', 'machao', first), none: g.lineFor('duel:win', 'guanyu', first), bad: g.lineFor('없는상황', 'guanyu', first), keys: Object.keys(g.LINES).every(k => g.LINE_SITUATIONS.includes(k)) };
  });
  assert.equal(ln.hero, '관운장이 여기 있다!'); assert.equal(ln.any, '전군, 진격하라!');
  assert.equal(ln.none, null); assert.equal(ln.bad, null); assert.ok(ln.keys, '대사 표의 상황 이름은 목록에 있는 것만 쓴다');

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('events test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
