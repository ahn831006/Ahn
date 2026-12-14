// rev1: 장수 개체(STEP 1 데이터 통합)를 확인한다. 실행: node tools/test.cjs instances
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;
const near = (a, b, m, tol = 1e-9) => assert.ok(Math.abs(a - b) <= tol, `${m}: ${a} != ${b}`);

(async () => {
  const browser = await chromium.launch();
  const p = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  const errors = [];
  p.on('pageerror', e => errors.push(e.message));
  await p.goto(PAGE);

  // 1. 예전 저장 이전: 개체 칸이 없던 저장(성장 전 형식과 #36 형식)을 읽으면 첫 개체가 되고 값은 그대로다
  await p.evaluate(() => { localStorage.clear(); localStorage.setItem('cheonha.v1', JSON.stringify({ roster: {
    guanyu: { lv: 9, exp: 40, owned: true },
    zhaoyun: { lv: 31, exp: 5, owned: true, pts: { str: 20, agi: 10, vit: 0, ldr: 0, int: 0, foc: 0 }, free: 60, traits: ['van', 'van', 'disc'], awk: 1, rr: 2 },
    lubu: { lv: 8, exp: 0, owned: false },
  }, stats: { seasons: 0, wins: 0, best: 0 } })); });
  await p.reload();
  await p.waitForTimeout(400);
  let r = await p.evaluate(() => { const g = __game, R = g.R; return { gy: R.guanyu, zy: R.zhaoyun, ids: g.heroIds(), grade: g.gradeOf('guanyu'), n: Object.keys(R).length }; });
  assert.deepEqual([r.gy.lv, r.gy.exp, r.gy.owned, r.gy.key, r.gy.variant], [9, 40, true, 'guanyu', null]);
  assert.deepEqual(r.gy.iv, { pow: 0, ldr: 0, int: 0, agi: 0 }, '예전 장수의 초기 편차는 0');
  assert.deepEqual(r.gy.ivFree, { pow: 1, ldr: 1, int: 1, agi: 1 }, '무료 재설정 4회(초안)');
  assert.deepEqual([r.zy.lv, r.zy.pts.str, r.zy.pts.agi, r.zy.free, r.zy.traits, r.zy.awk, r.zy.rr], [31, 20, 10, 60, ['van', 'van', 'disc'], 1, 2], '성장 기록 유지');
  assert.equal(r.grade, 'A', '편차 0 은 A'); assert.equal(r.n, 30, '인물 30칸');
  assert.ok(r.ids.includes('guanyu') && r.ids.includes('zhaoyun') && !r.ids.includes('lubu'), '보유 개체만');

  // 2. 개체 얻기: 첫 개체는 id = 키, 둘째부터 키#번호. 변종과 등급
  await p.evaluate(() => { window.__ev = []; ['hero:gain', 'hero:iv', 'hero:levelup', 'hero:trait'].forEach(t => __game.BEV.on(t, e => window.__ev.push(e))); });
  r = await p.evaluate(() => {
    const g = __game, R = g.R;
    const a = g.addHero('lubu', { iv: { pow: .03, ldr: -.04, int: .06, agi: .01 } });
    const b = g.addHero('lubu', { variant: 'lubu_mage', iv: { pow: .1, ldr: .1, int: .1, agi: .1 } });
    const c = g.addHero('lubu'); const bad = g.addHero('nobody'); const wrong = g.addHero('guanyu', { variant: 'lubu_mage' });
    return { a, b, c, bad, wrong, wrongVar: R[wrong].variant, grades: [a, b].map(g.gradeOf), cIv: Object.values(R[c].iv), lv: [R[a].lv, R[b].lv],
      ha: { name: g.heroOf(a).name, cls: g.heroOf(a).cls }, hb: { name: g.heroOf(b).name, cls: g.heroOf(b).cls, rng: g.heroOf(b).rng, c: g.heroOf(b).c === g.heroOf(a).c },
      pk: [g.pkOf(a), g.pkOf(b)], ev: window.__ev.filter(e => e.type === 'hero:gain').map(e => [e.id, e.dup, e.variant, e.grade]) };
  });
  assert.equal(r.a, 'lubu'); assert.match(r.b, /^lubu#\d+$/); assert.match(r.c, /^lubu#\d+$/); assert.notEqual(r.b, r.c); assert.equal(r.bad, null);
  assert.match(r.wrong, /^guanyu#\d+$/); assert.equal(r.wrongVar, null, '다른 인물의 변종은 붙지 않는다');
  assert.deepEqual(r.grades, ['A', 'SSSS']);
  // 등급 rev2: +10% 인 능력치 한 개당 S 하나. 합계가 커도 +10% 가 아니면 세지 않는다
  const gr = await p.evaluate(() => { const g = __game; const mk = iv => { const id = g.addHero('diaochan', { iv }); const x = g.gradeOf(id); return x; };
    return [mk({ pow: .09, ldr: .09, int: .09, agi: .09 }), mk({ pow: .1, ldr: -.1, int: -.1, agi: -.1 }), mk({ pow: .1, ldr: .1, int: 0, agi: 0 }), mk({ pow: .1, ldr: .1, int: .1, agi: .09 }), mk({ pow: .1, ldr: .1, int: .1, agi: .1 }), mk({ pow: -.01, ldr: 0, int: 0, agi: 0 })]; });
  assert.deepEqual(gr, ['A', 'S', 'SS', 'SSS', 'SSSS', 'B'], 'S 가 없으면 합계 0 이상 A, 음수 B');
  assert.ok(r.cIv.every(v => v >= -.1 && v <= .1 && Math.abs(v * 100 - Math.round(v * 100)) < 1e-9), '무작위 초기값은 -10% ~ +10%, 1% 단위');
  assert.deepEqual(r.ha, { name: '여포', cls: 'cav' }); assert.deepEqual(r.hb, { name: '마법사 여포', cls: 'str', rng: 2, c: true });
  assert.deepEqual(r.pk, ['lubu', 'lubu']);
  assert.deepEqual(r.ev.slice(0, 2), [['lubu', false, null, 'A'], [r.b, true, 'lubu_mage', 'SSSS']]);
  const mage = r.b;

  // 3. 계산: 초기값은 성장과 곱으로만 만난다. 마법사 여포는 지력이 공격
  r = await p.evaluate(mage => {
    const g = __game, R = g.R, G = g.GROW; const o = {};
    o.atkA = g.growOf('lubu', 'atk'); o.defA = g.growOf('lubu', 'def'); o.tacA = g.growOf('lubu', 'tac');
    o.atkM = g.growOf(mage, 'atk'); o.baseM = g.statEff(mage, 'int'); o.baseA = g.statEff('lubu', 'str');
    R.lubu.free = 30; g.allocStat('lubu', 'str', 10); o.atkA2 = g.growOf('lubu', 'atk'); o.magePts = R[mage].pts.str; o.atkM2 = g.growOf(mage, 'atk');
    o.rate = G.rate; o.ldrA = g.statEff('lubu', 'ldr'); o.agiA = g.statEff('lubu', 'agi');
    return o;
  }, mage);
  near(r.atkA, 1.03 * (1 + r.rate * r.baseA), '일반 여포 공격 = 무력 +3% × 힘'); near(r.defA, 0.96 * (1 + r.rate * r.ldrA), '통솔 -4%'); near(r.tacA, 1.01 * (1 + r.rate * r.agiA), '민첩 +1%');
  near(r.atkM, 1.10 * (1 + r.rate * r.baseM), '마법사 여포 공격 = 지력 +10% × 지력'); assert.equal(r.baseM, 10, '책사 틀의 지력');
  near(r.atkA2, 1.03 * (1 + r.rate * (r.baseA + 10)), '힘 10점 뒤'); assert.equal(r.magePts, 0, '다른 개체의 성장은 섞이지 않는다'); near(r.atkM2, r.atkM, '마법사 여포는 그대로');

  // 4. 초기 능력치 재설정: 무료 1회 → 재설정권. 대기 값은 저장되고, 유지/적용을 고른다
  r = await p.evaluate(() => {
    const g = __game, R = g.R; const o = {};
    o.roll = g.ivRoll('lubu', 'pow', .08); o.again = g.ivRoll('lubu', 'ldr'); o.pend = R.lubu.ivPend; o.ivNow = R.lubu.iv.pow; o.free = R.lubu.ivFree.pow;
    return o;
  });
  assert.deepEqual(r.roll, { stat: 'pow', old: .03, value: .08 }); assert.equal(r.again, null, '고르기 전에는 다시 못 굴린다'); assert.equal(r.ivNow, .03); assert.equal(r.free, 0);
  await p.reload();
  await p.waitForTimeout(400);
  r = await p.evaluate(mage => {
    const g = __game, R = g.R; const o = { pend: R.lubu.ivPend, mage: !!R[mage], mageVar: R[mage].variant, mageGrade: g.gradeOf(mage), str: R.lubu.pts.str };
    o.keep = g.ivDecide('lubu', false); o.afterKeep = R.lubu.iv.pow; o.noFree = g.ivRoll('lubu', 'pow');           // 무료는 썼고 재설정권이 없다
    o.r2 = g.ivRoll('lubu', 'ldr', .09); o.apply = g.ivDecide('lubu', true); o.ldr = R.lubu.iv.ldr; o.none = g.ivDecide('lubu', true);
    o.badStat = g.ivRoll('lubu', 'vit'); o.items = g.items();
    return o;
  }, mage);
  assert.deepEqual(r.pend, { stat: 'pow', old: .03, value: .08 }, '껐다 켜도 대기 값이 그대로'); assert.deepEqual([r.mage, r.mageVar, r.mageGrade, r.str], [true, 'lubu_mage', 'SSSS', 10], '추가 개체와 성장도 저장된다');
  assert.deepEqual([r.keep, r.afterKeep, r.noFree], [true, .03, null]); assert.deepEqual([r.apply, r.ldr, r.none, r.badStat], [true, .09, false, null]);
  assert.deepEqual(Object.keys(r.items).sort(), ['awkItem', 'ivTix', 'rerollTix', 'resetTix']);
  // 최고값(+10%)은 잠긴다: 굴릴 수 없고 무료 기회도 줄지 않는다
  const lock = await p.evaluate(mage => { const g = __game, R = g.R; const before = { ...R[mage].ivFree }; const x = g.ivRoll(mage, 'pow', -.1); return { x, same: JSON.stringify(before) === JSON.stringify(R[mage].ivFree), pend: R[mage].ivPend, v: g.heroView(mage) }; }, mage);
  assert.deepEqual([lock.x, lock.same, lock.pend], [null, true, null]); assert.deepEqual(lock.v.ivLocked, { pow: true, ldr: true, int: true, agi: true }); assert.deepEqual(lock.v.ivGrade, { pow: 'S', ldr: 'S', int: 'S', agi: 'S' }); assert.ok(lock.v.no > 0, '보유 번호');
  r = await p.evaluate(() => { const st = JSON.parse(localStorage.getItem('cheonha.v1')); st.stats.ivTix = 1; localStorage.setItem('cheonha.v1', JSON.stringify(st)); });
  await p.reload();
  await p.waitForTimeout(400);
  r = await p.evaluate(() => { const g = __game; const a = g.ivRoll('lubu', 'pow', -.1); g.ivDecide('lubu', true); return { ok: !!a, tix: g.items().ivTix, pow: g.R.lubu.iv.pow, b: g.ivRoll('lubu', 'pow') }; });
  assert.deepEqual([r.ok, r.tix, r.pow, r.b], [true, 0, -.1, null], '재설정권 1장으로 1회');

  // 5. 화면용 창구
  r = await p.evaluate(mage => { const g = __game; return { v: g.heroView(mage), n: g.heroList().length, ids: g.heroIds(), none: g.heroView('dongzhuo') }; }, mage);
  assert.equal(r.none, null, '미보유는 없음'); assert.equal(r.n, r.ids.length);
  assert.deepEqual([r.v.id, r.v.key, r.v.name, r.v.variant, r.v.variantName, r.v.rare, r.v.grade, r.v.cls, r.v.art], [mage, 'lubu', '마법사 여포', 'lubu_mage', '마법사 여포', true, 'SSSS', 'str', 'lubu_mage']);
  assert.deepEqual(Object.keys(r.v.stats), ['str', 'agi', 'vit', 'ldr', 'int', 'foc']); assert.deepEqual(Object.keys(r.v.stats.int), ['name', 'base', 'pts', 'value', 'eff', 'text']);
  assert.ok(r.v.power.atk > 0 && r.v.power.rng === 2 && r.v.skill.name && r.v.expNeed > 0 && Array.isArray(r.v.traits) && Array.isArray(r.v.offer));
  assert.ok(r.ids.indexOf('lubu') < r.ids.indexOf(mage), '같은 인물은 얻은 순서');

  // 6. 편성과 전투: 같은 인물은 한 전투에 한 명. 전투 부대는 변종의 병종·사거리, 이벤트에는 인물 키와 개체 id
  await p.click('#goBtn');
  await p.waitForTimeout(300);
  r = await p.evaluate(mage => { const g = __game; return { both: g.assignHeroes(['lubu', mage], 'sortie', false), one: g.assignHeroes(['guanyu', mage], 'sortie', false) }; }, mage);
  assert.equal(r.both.ok, false); assert.match(JSON.stringify(r.both.bad), /같은 인물은 한 전투에 한 명/); assert.equal(r.one.ok, true);
  await p.evaluate(mage => {
    const g = __game; window.__bev = []; g.BEV.on('attack', e => window.__bev.push(e));
    g.runBattle({ kind: 'siege', title: '개체 시험', pUnits: ['guanyu', mage].map(k => ({ key: k, troops: 2000 })), eUnits: [g.enemyGen(['수비장', '수'], 2000, -1, false)], wall: 1, wallDmg: 0, maxRound: 20, size: 'm', forts: { tower: 0, bastion: 0 } });
  }, mage);
  await p.waitForTimeout(1200);
  r = await p.evaluate(async mage => {
    const g = __game, B = g.B, u = B.units.find(x => x.key === mage), e = B.units.find(x => x.side === 'e'), G = g.GENS.lubu, V = g.VARIANTS.lubu_mage;
    for (let y = 10; y <= 20; y++) for (let x = 10; x <= 21; x++) { B.m[y][x].t = 'plain'; B.m[y][x].h = 0; }
    u.x = u.fx = 14; u.y = u.fy = 15; e.x = e.fx = 16; e.y = e.fy = 15; e.troops = e.max = 9000; B.phase = 'p';
    const o = { cls: u.cls, rng: u.rng, name: u.name, sk: u.sk.name, atk: u.atk / (V.atk * g.lvMul(mage) * g.growOf(mage, 'atk')), label: g.visibleLabels !== undefined };
    await g.doAttack(u, { u: e, x: e.x, y: e.y }); const ev = window.__bev[0];
    o.ev = [ev.attacker.key, ev.attacker.hid, ev.attacker.variant];
    return o;
  }, mage);
  assert.deepEqual([r.cls, r.rng, r.name, r.sk], ['str', 2, '마법사 여포', '천뢰결계']); near(r.atk, 1, '부대 공격 = 변종 공격 × 레벨 × (초기값 × 성장)');
  assert.deepEqual(r.ev, ['lubu', mage, 'lubu_mage']);
  await p.waitForTimeout(600);

  // 7. 이벤트: 레벨업, 특성, 초기값
  r = await p.evaluate(mage => {
    const g = __game, R = g.R; window.__ev = []; ['hero:levelup', 'hero:trait'].forEach(t => g.BEV.on(t, e => window.__ev.push(e))); R[mage].lv = 9; R[mage].exp = 0; g.gainExp(mage, 9 * g.GROW.expPerLv + 1);
    const t = g.traitOffer(mage)[0]; const inBattle = g.pickTrait(mage, t);   // 전투 중에는 장수 변경을 받지 않는다
    return { ev: window.__ev.map(e => [e.type, e.id, e.lv ?? null]), inBattle, err: g.heroErr, n: R[mage].traits.length };
  }, mage);
  assert.deepEqual(r.ev, [['hero:levelup', mage, 10]]); assert.deepEqual([r.inBattle, r.n], [false, 0]); assert.match(r.err, /전투 중/);

  // 8. 장수 목록 화면에 두 여포가 따로 보이고, 성장 화면에 등급과 초기 능력치가 보인다
  await p.reload();
  await p.waitForTimeout(400);
  await p.click('#goBtn');
  await p.waitForTimeout(300);
  r = await p.evaluate(mage => { const g = __game; const ev = []; g.BEV.on('hero:trait', e => ev.push([e.id, e.lv])); g.R[mage].lv = 10; const ok = g.pickTrait(mage, g.traitOffer(mage)[0]); return { ok, ev }; }, mage);
  assert.deepEqual([r.ok, r.ev], [true, [[mage, 1]]], '전투 밖에서는 특성 선택과 이벤트');
  await p.evaluate(() => [...document.querySelectorAll('button')].find(x => /장수/.test(x.textContent) && x.offsetParent).click());
  await p.waitForTimeout(200);
  assert.equal(await p.locator('[data-grow="lubu"]').count(), 1); assert.equal(await p.locator(`[data-grow="${mage}"]`).count(), 1);
  assert.match(await p.innerText('#mbox'), /마법사 여포/);
  await p.click(`[data-grow="${mage}"]`);
  assert.match(await p.innerText('#mbox'), /등급 SSSS[\s\S]*무력 \+10%[\s\S]*최고값/);
  assert.equal(await p.locator('[data-iv]').count(), 0, '최고값인 칸에는 재설정 버튼이 없다');
  await p.click('.mbtns button');
  await p.click('[data-grow="lubu"]');
  const int0 = await p.evaluate(() => __game.R.lubu.iv.int);
  await p.click('[data-iv="int"]');
  assert.match(await p.innerText('#mbox'), /새 값 적용[\s\S]*기존 유지/);
  await p.click('[data-ivd="0"]');
  assert.equal(await p.evaluate(() => __game.R.lubu.iv.int), int0, '기존 유지를 고르면 그대로');

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('instances test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
