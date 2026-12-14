// rev1: 장수 RPG 성장 1단계를 확인한다. 실행: node tools/test.cjs growth
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;
const near = (a, b, m) => assert.ok(Math.abs(a - b) < 1e-9, `${m}: ${a} != ${b}`);

(async () => {
  const browser = await chromium.launch();
  const p = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  const errors = [];
  p.on('pageerror', e => errors.push(e.message));
  await p.goto(PAGE);

  // 1. 예전 저장(능력치 칸이 없는 저장)을 읽으면 레벨만큼 자유 능력치를 받는다
  await p.evaluate(() => { localStorage.clear(); localStorage.setItem('cheonha.v1', JSON.stringify({ roster: { guanyu: { lv: 9, exp: 40, owned: true }, zhangfei: { lv: 250, exp: 0, owned: true } }, stats: { seasons: 0, wins: 0, best: 0 } })); });
  await p.reload();
  await p.waitForTimeout(400);
  const G = await p.evaluate(() => __game.GROW);
  let r = await p.evaluate(() => { const R = __game.R; return { gy: R.guanyu, zf: R.zhangfei, zy: R.zhaoyun }; });
  assert.deepEqual([r.gy.lv, r.gy.exp, r.gy.owned, r.gy.free], [9, 40, true, 24], '레벨·경험치는 그대로, 자유 능력치 (9-1)×3');
  assert.deepEqual(r.gy.pts, { str: 0, agi: 0, vit: 0, ldr: 0, int: 0, foc: 0 });
  assert.deepEqual([r.gy.traits, r.gy.awk], [[], 0]);
  assert.equal(r.zf.lv, G.maxLv, '100을 넘는 레벨은 100으로 읽는다');
  assert.equal(r.zy.free, (r.zy.lv - 1) * 3, '저장에 없던 장수도 시작 레벨만큼 받는다');

  // 2. 점감 표
  const eff = await p.evaluate(() => [0, 12, 50, 100, 150, 297].map(n => __game.effPts(n)));
  assert.deepEqual(eff, [0, 12, 50, 85, 107.5, 144.25]);

  // 3. 레벨 배율은 레벨당 1%, 능력치는 유효 1점당 0.4%. 병종에 따라 공격 능력치가 다르다
  r = await p.evaluate(() => {
    const g = __game, R = g.R; const o = {};
    o.lv = g.lvMul('guanyu');
    o.atk0 = g.growOf('guanyu', 'atk'); o.def0 = g.growOf('guanyu', 'def');
    o.n = g.allocStat('guanyu', 'str', 10); o.atk1 = g.growOf('guanyu', 'atk'); o.free = R.guanyu.free;
    o.over = g.allocStat('guanyu', 'ldr', 999); o.free2 = R.guanyu.free; o.def1 = g.growOf('guanyu', 'def');
    o.none = g.allocStat('guanyu', 'str', 1); o.bad = g.allocStat('zhaoyun', 'xxx', 1);
    o.zgInt = g.growOf('zhuge', 'atk'); g.allocStat('zhuge', 'str', 3); o.zgStr = g.growOf('zhuge', 'atk'); g.allocStat('zhuge', 'int', 3); o.zgInt2 = g.growOf('zhuge', 'atk');
    o.saved = JSON.parse(localStorage.getItem('cheonha.v1')).roster.guanyu;
    return o;
  });
  near(r.lv, 1.08, '관우 Lv9 배율');
  near(r.atk0, 1 + 9 * G.rate, '기병 힘 초기값 9'); near(r.def0, 1 + 6 * G.rate, '기병 통솔 초기값 6');
  assert.equal(r.n, 10); near(r.atk1, 1 + 19 * G.rate, '힘 10점 뒤'); assert.equal(r.free, 14);
  assert.equal(r.over, 14, '남은 점수까지만 찍힌다'); assert.equal(r.free2, 0); near(r.def1, 1 + 20 * G.rate, '통솔 14점 뒤');
  assert.equal(r.none, 0); assert.equal(r.bad, 0);
  near(r.zgInt, 1 + 10 * G.rate, '책사는 지력이 공격'); near(r.zgStr, r.zgInt, '책사에게 힘은 공격을 올리지 않는다'); near(r.zgInt2, 1 + 13 * G.rate, '지력 3점 뒤');
  assert.deepEqual([r.saved.pts.str, r.saved.pts.ldr, r.saved.free], [10, 14, 0], '배분은 바로 저장된다');

  // 4. 자동 배분: 병종 틀 비율대로, 남김 없이
  r = await p.evaluate(() => { const g = __game, R = g.R; R.zhangfei.pts = { str: 0, agi: 0, vit: 0, ldr: 0, int: 0, foc: 0 }; R.zhangfei.free = 30; const n = g.autoAlloc('zhangfei'); return { n, pts: R.zhangfei.pts, free: R.zhangfei.free }; });
  assert.equal(r.n, 30); assert.equal(r.free, 0);
  assert.deepEqual(r.pts, { str: 8, agi: 2, vit: 8, ldr: 8, int: 2, foc: 2 }, '보병 틀 그대로');
  r = await p.evaluate(() => { const g = __game, R = g.R; R.zhaoyun.free = 7; g.autoAlloc('zhaoyun'); return Object.values(R.zhaoyun.pts).reduce((a, b) => a + b, 0); });
  assert.equal(r, 7, '나누어떨어지지 않아도 합이 맞는다');

  // 5. 경험치와 레벨: 오를 때마다 3점, 100에서 멈춘다
  r = await p.evaluate(() => {
    const g = __game, R = g.R; R.huatuo.lv = 3; R.huatuo.exp = 0; R.huatuo.free = 0;
    const up = g.gainExp('huatuo', 3 * g.GROW.expPerLv + 4 * g.GROW.expPerLv + 5); const a = { up, lv: R.huatuo.lv, exp: R.huatuo.exp, free: R.huatuo.free };
    R.huatuo.lv = 99; R.huatuo.exp = 0; g.gainExp('huatuo', 999999); const b = { lv: R.huatuo.lv, exp: R.huatuo.exp };
    const c = g.gainExp('huatuo', 500);
    return { a, b, c };
  });
  assert.deepEqual(r.a, { up: true, lv: 5, exp: 5, free: 6 });
  assert.deepEqual(r.b, { lv: 100, exp: 0 }); assert.equal(r.c, false);

  // 6. 재배분은 초기화권이 있어야 한다
  r = await p.evaluate(() => { const g = __game, R = g.R; const no = g.resetStats('guanyu'); const before = { ...R.guanyu.pts }; return { no, before }; });
  assert.equal(r.no, false, '초기화권이 없으면 안 된다'); assert.equal(r.before.str, 10);

  // 7. 전투에 반영: 공격·방어, 시작 사기(통솔), 기습 추가 피해(민첩), 기력 회복(집중)
  await p.click('#goBtn');
  await p.waitForTimeout(300);
  await p.evaluate(() => {
    const g = __game; g.R.zhaoyun.pts.agi = 50; g.R.zhaoyun.pts.foc = 50;
    g.runBattle({ kind: 'siege', title: '성장 시험', pUnits: ['guanyu', 'zhaoyun'].map(k => ({ key: k, troops: 800 })), eUnits: [g.enemyGen(['수비장', '수'], 900, -1, false)], wall: 1, wallDmg: 0, maxRound: 20, size: 'm', forts: { tower: 0, bastion: 0 } });
  });
  await p.waitForTimeout(1200);
  r = await p.evaluate(() => {
    const g = __game, B = g.B, u = B.units.find(x => x.key === 'guanyu'), z = B.units.find(x => x.key === 'zhaoyun'), e = B.units.find(x => x.side === 'e');
    const o = { atk: u.atk / g.GENS.guanyu.atk, def: u.def / g.GENS.guanyu.def, mor: u.mor, eMor: e.mor, zTac: z.grow.tac, zMp: z.grow.mp, ldr: g.statEff('guanyu', 'ldr') };
    return o;
  });
  near(r.atk, 1.08 * (1 + 19 * G.rate), '전투 공격'); near(r.def, 1.08 * (1 + 20 * G.rate), '전투 방어');
  assert.equal(r.mor, 70 + Math.floor(r.ldr / G.morPer), '통솔 10당 시작 사기 +1'); assert.equal(r.eMor, 70);
  near(r.zTac, 1 + (7 + 50) * G.rate, '민첩'); near(r.zMp, 1 + (2 + 50) * G.mpRate, '집중');

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('growth test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
