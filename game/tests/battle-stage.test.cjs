// rev1: 전투 화면 rev2 (연출 무대·부대 대열) 검증.
//  1 병사 수가 병력을 따라 줄고 되살아난다  2 공격 연출이 끝나면 부대와 카메라가 제자리로 돌아온다
//  3 연출을 켜든 끄든 전투 결과가 같다      4 숨은 적이 맞아도 화면에 숫자가 뜨지 않는다
//  5 필살기 컷인은 누르면 건너뛰고, 다시 쓰면 짧게 나온다  6 연출 끔·움직임 줄이기에서는 기다리지 않는다
//  7 머리 위 이름표가 서로 겹치지 않는다
// 실행: node tools/test.cjs battle-stage
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');
const URL_ = pathToFileURL(path.resolve(__dirname, '../index.html')).href;

async function open(browser, opt = {}) {
  const p = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true, ...opt });
  p.setDefaultTimeout(9000);
  const errors = []; p.on('pageerror', e => errors.push(e.message));
  await p.goto(URL_); await p.click('#goBtn');
  return { p, errors };
}
// 같은 씨앗으로 같은 공성전을 시작하고, 들판에 부대를 마주 세운다
async function start(p, skip = false) {
  await p.evaluate(skip => {
    const g = __game; g.SIM.seed = 4242; g.simSeed(4242); // 적 부대의 능력치도 난수로 정해지므로, 만들기 전에 씨앗을 맞춘다
    const eUnits = [['수비장', '수'], ['부장', '부'], ['궁병장', '궁']].map((n, i) => g.enemyGen(n, 3000 + i * 200, 1, false));
    void g.runBattle({ kind: 'siege', title: '시험 공성', pUnits: ['guanyu', 'zhangfei', 'zhaoyun', 'zhuge', 'huatuo'].map(k => ({ key: k, troops: 1500 })), eUnits, wall: 1, wallDmg: 0, maxRound: 20, size: 'm', forts: { tower: 0, bastion: 0 } });
    const B = g.B, put = (u, x, y) => { u.x = u.fx = x; u.y = u.fy = y; };
    const P = k => B.units.find(u => u.key === k), E = B.units.filter(u => u.side === 'e');
    for (let y = 9; y < 21; y++) for (let x = 9; x < 21; x++) if (['forest', 'hill'].includes(B.m[y][x].t)) Object.assign(B.m[y][x], { t: 'plain', h: 0 });
    put(P('guanyu'), 16, 17); put(P('zhangfei'), 17, 17); put(P('zhaoyun'), 19, 19); put(P('zhuge'), 17, 19); put(P('huatuo'), 16, 19);
    put(E[0], 17, 16); put(E[1], 16, 14); put(E[2], 12, 10); E.forEach(e => { e.guard = false; e.fdx = 0; e.fdy = 1; });
    B.units.filter(u => u.side === 'p').forEach(u => { u.mp = 100; u.fdx = 0; u.fdy = -1; });
    B.skipCut = skip; B.phase = 'p'; g.computeVision(); g.markHidden('p'); g.centerOn(17, 16);
  }, skip);
  await p.waitForFunction(() => __game.visibleLabels.length > 0);
}
const frames = p => p.evaluate(() => new Promise(r => { let n = 4; const f = () => --n ? requestAnimationFrame(f) : r(); requestAnimationFrame(f); }));

(async () => {
  const browser = await chromium.launch();
  try {
    const { p, errors } = await open(browser);

    // 1 병사 수
    await start(p);
    const rig = async frac => { await p.evaluate(f => { const u = __game.B.units.find(u => u.key === 'zhangfei'); u.troops = Math.max(1, Math.round(u.max * f)); }, frac); await frames(p); return p.evaluate(() => __game.rigInfo(__game.B.units.find(u => u.key === 'zhangfei'))); };
    const full = await rig(1);
    assert.ok(full.n >= 4 && full.live === full.n && full.shown, '병력이 가득하면 대열이 모두 선다');
    assert.equal((await rig(.34)).live, Math.ceil(full.n * .34), '병력 34% → 병사도 그만큼');
    assert.equal((await rig(0)).live, 1, '살아 있는 부대는 병사가 한 명은 남는다');
    assert.equal((await rig(1)).live, full.n, '병력이 돌아오면 병사도 돌아온다');
    const hidden = await p.evaluate(() => { const g = __game, e = g.B.units.filter(u => u.side === 'e')[2]; return { vis: g.visibleLabels.some(l => l.id === e.id), shown: g.rigInfo(e).shown }; });
    assert.deepEqual(hidden, { vis: false, shown: false }, '시야 밖 적은 이름표도 그림도 없다');
    console.log('passed 1 soldiers follow troops');

    // 2 공격 연출의 처음과 끝
    await start(p);
    const atk = await p.evaluate(async () => {
      const g = __game, B = g.B, a = B.units.find(u => u.key === 'zhangfei'), d = B.units.filter(u => u.side === 'e')[0];
      const cam0 = { ...g.camB }, t0 = performance.now(); let maxOff = 0, auto = false, stop = false; const seen = new Set();
      const watch = setInterval(() => { maxOff = Math.max(maxOff, Math.hypot(a.ox, a.oy)); auto = auto || g.stage.camAuto; stop = stop || g.stage.hitstop; g.stage.texts.filter(t => t.kind === 'dmg').forEach(t => seen.add(t.x + ',' + t.y)); }, 8);
      const before = [a.troops, d.troops];
      await g.doAttack(a, { u: d, x: d.x, y: d.y }); clearInterval(watch);
      const out = { ms: performance.now() - t0, maxOff, auto, stop, off: [a.ox, a.oy, d.ox, d.oy], impact: B.fx.some(f => f.k === 'impact'), dmg: before[1] - d.troops, counter: before[0] - a.troops,
        nums: [...seen], at: [d.x + ',' + d.y, a.x + ',' + a.y], cam0 };
      await new Promise(r => setTimeout(r, 900));
      out.camBack = Math.hypot(g.camB.x - cam0.x, g.camB.y - cam0.y) < 1.5 && Math.abs(g.camB.z - cam0.z) < .01; return out;
    });
    assert.ok(atk.dmg > 0 && atk.counter > 0, '공격과 반격이 들어갔다');
    assert.ok(atk.maxOff > .3, '공격하는 부대가 상대 쪽으로 달려든다');
    assert.ok(atk.auto && atk.stop, '교전 중 카메라가 움직이고 타격 순간에 멈춤이 있다');
    assert.deepEqual(atk.off, [0, 0, 0, 0], '끝나면 두 부대 모두 제자리');
    assert.ok(atk.impact, '타격 표지');
    assert.ok(atk.camBack, '카메라가 원래 시점으로 돌아온다');
    assert.ok(atk.ms > 500 && atk.ms < 3500, `공격 한 번의 길이 ${Math.round(atk.ms)}ms`);
    for (const at of atk.at) assert.ok(atk.nums.includes(at), '맞은 칸에 피해 숫자가 뜬다');
    console.log('passed 2 attack choreography', Math.round(atk.ms) + 'ms');

    // 3 연출을 켜든 끄든 결과가 같다 (일반 공격 + 직선 필살기 + 화공)
    const result = async skip => {
      await start(p, skip);
      return p.evaluate(async () => {
        const g = __game, B = g.B, P = k => B.units.find(u => u.key === k), E = B.units.filter(u => u.side === 'e');
        await g.doAttack(P('zhangfei'), { u: E[0], x: E[0].x, y: E[0].y });
        await g.doSkill(P('guanyu'), 16, 16);
        await g.doSkill(P('zhuge'), 16, 15);
        return B.units.map(u => [u.id, u.troops, u.mp, u.mor, u.dead, u.x, u.y, u.fdx, u.fdy, u.ox, u.oy]);
      });
    };
    p.setDefaultTimeout(25000);
    const on = await result(false), off = await result(true);
    assert.deepEqual(on, off, '연출을 켠 결과와 끈 결과가 다르다');
    p.setDefaultTimeout(9000);
    console.log('passed 3 same result with effects on and off');

    // 4 숲에 숨은 적이 화공에 맞아도 숫자가 뜨지 않는다
    await start(p);
    await p.evaluate(() => {
      const g = __game, B = g.B, E = B.units.filter(u => u.side === 'e'), e = E[1];
      Object.assign(B.m[e.y][e.x], { t: 'forest', h: 0 }); E[0].x = E[0].fx = 9; g.computeVision();
    });
    await frames(p);
    const fog = await p.evaluate(async () => {
      const g = __game, B = g.B, e = B.units.filter(u => u.side === 'e')[1], z = B.units.find(u => u.key === 'zhuge');
      const tile = B.vis[e.y * B.N + e.x], seen = g.visibleLabels.some(l => l.id === e.id), before = e.troops; let leak = false;
      const watch = setInterval(() => { leak = leak || g.stage.texts.some(t => t.x === e.x && t.y === e.y && t.kind !== 'label') || g.visibleLabels.some(l => l.id === e.id); }, 8);
      await g.doSkill(z, e.x, e.y); clearInterval(watch);
      return { tile, seen, hit: before - e.troops, leak, dead: e.dead };
    });
    assert.ok(fog.tile === 1 && !fog.seen, '칸은 보이지만 숲에 숨어 보이지 않는 적');
    assert.ok(fog.hit > 0 && !fog.dead, '화공은 맞았다');
    assert.equal(fog.leak, false, '숨은 적의 피해 숫자·이름표가 드러났다');
    console.log('passed 4 hidden enemy stays hidden');

    // 5 컷인: 누르면 건너뛰고, 같은 전투에서 다시 쓰면 짧다
    await start(p);
    await p.evaluate(() => { const g = __game; window.__sk = g.doSkill(g.B.units.find(u => u.key === 'guanyu'), 16, 16).then(() => window.__skDone = true); });
    await p.waitForFunction(() => __game.stage.cut);
    assert.equal(await p.evaluate(() => __game.stage.cutShort), false, '처음에는 긴 컷인');
    const tSkip = Date.now(); await p.touchscreen.tap(195, 420);
    await p.waitForFunction(() => !__game.stage.cut, null, { timeout: 600 });
    assert.ok(Date.now() - tSkip < 600, '누르면 컷인이 바로 닫힌다');
    await p.waitForFunction(() => window.__skDone);
    assert.equal(await p.evaluate(() => __game.B.selU), null, '건너뛰는 누름이 부대를 고르지는 않는다');
    await p.evaluate(() => { const g = __game, u = g.B.units.find(u => u.key === 'guanyu'); u.mp = 100; window.__skDone = false; g.doSkill(u, 16, 16).then(() => window.__skDone = true); });
    await p.waitForFunction(() => __game.stage.cut);
    assert.equal(await p.evaluate(() => __game.stage.cutShort), true, '다시 쓰면 짧은 컷인');
    await p.waitForFunction(() => window.__skDone);
    console.log('passed 5 cut-in skip and short repeat');

    // 6 연출 끔: 기다리지 않고, 효과도 만들지 않는다
    await start(p); await p.click('#bSkip');
    const quick = await p.evaluate(async () => {
      const g = __game, B = g.B, a = B.units.find(u => u.key === 'zhangfei'), d = B.units.filter(u => u.side === 'e')[0], t0 = performance.now();
      await g.doAttack(a, { u: d, x: d.x, y: d.y });
      return { ms: performance.now() - t0, on: g.stage.on, parts: g.stage.parts, impact: B.fx.some(f => f.k === 'impact'), nums: g.stage.texts.filter(t => t.kind === 'dmg').length };
    });
    assert.ok(!quick.on && quick.ms < 700 && quick.parts === 0 && !quick.impact, `연출 끔: ${JSON.stringify(quick)}`);
    assert.ok(quick.nums >= 2, '연출을 꺼도 피해 숫자는 보인다');
    console.log('passed 6 effects off', Math.round(quick.ms) + 'ms');

    // 7 이름표(머리 위 군기)가 서로 겹치지 않는다. 처음 배치 그대로 본다
    await p.evaluate(() => { const g = __game; g.SIM.seed = 99; g.simSeed(99); void g.runBattle({ kind: 'siege', title: '시험 공성', pUnits: ['guanyu', 'zhangfei', 'zhaoyun', 'zhuge', 'huatuo'].map(k => ({ key: k, troops: 1500 })), eUnits: [g.enemyGen(['수비장', '수'], 1000, 1, false)], wall: 1, wallDmg: 0, maxRound: 20, size: 'm', forts: { tower: 0, bastion: 0 } }); });
    await p.waitForFunction(() => __game.labelBoxes.length === 5);
    const boxes = await p.evaluate(() => __game.labelBoxes);
    for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i], b = boxes[j];
      assert.ok(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y, `이름표 ${a.id} 와 ${b.id} 가 겹친다`);
    }
    console.log('passed 7 banners do not overlap');
    assert.deepEqual(errors, [], '페이지 오류');
    await p.close();

    // 6-2 움직임 줄이기 설정에서도 기다리지 않는다
    const r = await open(browser, { reducedMotion: 'reduce' });
    await start(r.p);
    const calm = await r.p.evaluate(async () => { const g = __game, B = g.B, a = B.units.find(u => u.key === 'zhangfei'), d = B.units.filter(u => u.side === 'e')[0], t0 = performance.now(); await g.doAttack(a, { u: d, x: d.x, y: d.y }); return { ms: performance.now() - t0, on: g.stage.on, parts: g.stage.parts }; });
    assert.ok(!calm.on && calm.ms < 700 && calm.parts === 0, `움직임 줄이기: ${JSON.stringify(calm)}`);
    assert.deepEqual(r.errors, [], '페이지 오류');
    console.log('passed 6-2 reduced motion');
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exitCode = 1; });
