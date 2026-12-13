// rev1: 특성과 각성(장수 성장 2단계)을 확인한다. 실행: node tools/test.cjs traits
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
  await p.evaluate(() => localStorage.clear());
  await p.reload();
  await p.waitForTimeout(400);

  // 1. 선택 횟수와 후보: 10레벨마다 1번, 후보는 서로 다른 셋, 껐다 켜도 같다
  let r = await p.evaluate(() => {
    const g = __game, R = g.R; R.guanyu.lv = 9; const a = g.traitPicks('guanyu'), none = g.traitOffer('guanyu');
    R.guanyu.lv = 25; const b = g.traitPicks('guanyu'), offer = g.traitOffer('guanyu');
    g.allocStat('guanyu', 'str', 1); // 저장을 일으킨다
    return { a, none, b, offer, again: g.traitOffer('guanyu') };
  });
  assert.equal(r.a, 0); assert.deepEqual(r.none, []); assert.equal(r.b, 2);
  assert.equal(new Set(r.offer).size, 3); assert.deepEqual(r.again, r.offer);
  const offer1 = r.offer;
  await p.reload();
  await p.waitForTimeout(400);
  assert.deepEqual(await p.evaluate(() => __game.traitOffer('guanyu')), offer1, '다시 켜도 같은 후보');

  // 2. 고르기: 후보에 없는 것은 안 되고, 고르면 남은 선택이 줄고 다음 후보가 나온다
  r = await p.evaluate(o => {
    const g = __game, R = g.R; const bad = g.pickTrait('guanyu', Object.keys(g.TRAITS).find(t => !o.includes(t)));
    const ok = g.pickTrait('guanyu', o[0]); const left = g.traitPicks('guanyu'); g.pickTrait('guanyu', g.traitOffer('guanyu')[0]);
    return { bad, ok, left, traits: R.guanyu.traits.length, picks: g.traitPicks('guanyu'), offer: g.traitOffer('guanyu'), saved: JSON.parse(localStorage.getItem('cheonha.v1')).roster.guanyu.traits.length };
  }, offer1);
  assert.deepEqual([r.bad, r.ok, r.left, r.traits, r.picks, r.saved], [false, true, 1, 2, 0, 2]); assert.deepEqual(r.offer, []);

  // 3. 강화 단계와 상한, 조건이 붙은 특성
  r = await p.evaluate(() => {
    const g = __game, R = g.R, T = g.TRAITS; const o = {};
    R.guanyu.traits = ['disc']; o.d1 = g.traitVal('guanyu', 'disc'); R.guanyu.traits = ['disc', 'disc']; o.d2 = g.traitVal('guanyu', 'disc'); R.guanyu.traits = ['disc', 'disc', 'disc']; o.d3 = g.traitVal('guanyu', 'disc');
    o.guard = T.guard.v; o.fire = T.fire.v; o.once = ['scout', 'march', 'firm'].map(t => T[t].v.length);
    // 후보를 여러 번 바꿔 가며(다시 뽑은 횟수를 직접 바꿈) 나오면 안 되는 것이 나오는지 본다
    const seen = (k, lv, traits) => { R[k].lv = lv; R[k].traits = traits; const s = new Set(); for (let i = 0; i < 60; i++) { R[k].rr = i; g.traitOffer(k).forEach(t => s.add(t)); } R[k].rr = 0; return [...s]; };
    o.maxed = seen('guanyu', 100, ['disc', 'disc', 'disc', 'scout']);          // 다 강화한 군기, 이미 가진 척후
    o.early = seen('zhangfei', 40, []);                                         // 50레벨 전
    o.late = seen('zhangfei', 100, ['van', 'van', 'van', 'chase']);             // 다섯 번째 선택(50레벨)
    o.cav = seen('zhaoyun', 100, []); o.healer = seen('huatuo', 100, []); o.fireHero = seen('zhuge', 100, []);
    return o;
  });
  near(r.d1, .25, '군기 1단계'); near(r.d2, .4, '군기 2단계'); near(r.d3, .5, '군기 3단계');
  assert.deepEqual(r.guard, [.5, .65, .75]); assert.deepEqual(r.fire, [1, 2]); assert.deepEqual(r.once, [1, 1, 1]);
  assert.ok(!r.maxed.includes('disc') && !r.maxed.includes('scout'), '상한에 닿은 특성은 다시 나오지 않는다');
  assert.ok(r.maxed.length >= 10, '60번 바꾸면 대부분의 특성이 나온다');
  assert.ok(!r.early.includes('march'), '강행군은 50레벨 선택부터'); assert.ok(r.late.includes('march'));
  assert.ok(!r.cav.includes('ranged') && !r.cav.includes('heal') && !r.cav.includes('fire'), '기병에게 원거리·의술·화공은 나오지 않는다');
  assert.ok(r.healer.includes('heal')); assert.ok(r.fireHero.includes('fire') && r.fireHero.includes('ranged'));

  // 4. 다시 뽑기는 다시 뽑기권이 있어야 한다
  r = await p.evaluate(() => {
    const g = __game, R = g.R; R.zhangfei.lv = 10; R.zhangfei.traits = []; R.zhangfei.rr = 0;
    const no = g.rerollTraits('zhangfei'); const before = g.traitOffer('zhangfei');
    const st = JSON.parse(localStorage.getItem('cheonha.v1')); st.stats.rerollTix = 1; st.stats.awkItem = 3; st.stats.resetTix = 1; st.roster = R; localStorage.setItem('cheonha.v1', JSON.stringify(st));
    return { no, before };
  });
  assert.equal(r.no, false);
  await p.reload(); // 아이템 보유 수는 저장에서 읽는다
  await p.waitForTimeout(400);
  r = await p.evaluate(() => { const g = __game, R = g.R; const yes = g.rerollTraits('zhangfei'); return { yes, rr: R.zhangfei.rr, again: g.rerollTraits('zhangfei'), offer: g.traitOffer('zhangfei') }; });
  assert.deepEqual([r.yes, r.rr, r.again], [true, 1, false], '한 장으로 한 번'); assert.equal(r.offer.length, 3);

  // 5. 각성: 레벨과 각성 아이템이 모두 있어야 한다. 단계별 효과
  r = await p.evaluate(() => {
    const g = __game, R = g.R, G = g.GENS.guanyu; const o = {};
    R.guanyu.lv = 29; R.guanyu.awk = 0; o.early = g.awaken('guanyu');
    R.guanyu.lv = 30; o.ready = g.awkReady('guanyu'); o.a1 = g.awaken('guanyu'); o.twice = g.awaken('guanyu');
    const sk = g.heroSkill('guanyu'); o.mul1 = sk.mul / G.sk.mul; o.cost1 = G.sk.cost - sk.cost; o.orig = G.sk.mul;
    const ldr0 = g.statEff('guanyu', 'ldr'), mor0 = g.growOf('guanyu', 'mor');
    R.guanyu.lv = 60; o.a2 = g.awaken('guanyu'); o.ldr = g.statEff('guanyu', 'ldr') - ldr0; o.mor = g.growOf('guanyu', 'mor') - mor0;
    R.guanyu.lv = 90; o.a3 = g.awaken('guanyu'); o.mul3 = g.heroSkill('guanyu').mul / G.sk.mul; o.awk = R.guanyu.awk;
    R.guanyu.lv = 100; o.a4 = g.awaken('guanyu'); o.noItem = g.awkReady('zhangfei');
    return o;
  });
  assert.deepEqual([r.early, r.ready, r.a1, r.twice], [false, true, true, false], '30레벨에 한 번, 다음은 60레벨');
  near(r.mul1, 1.1, '1차 필살기 위력', 1e-3); assert.equal(r.cost1, 10);
  assert.equal(r.a2, true); assert.equal(r.ldr, 5); assert.ok(r.mor >= 5 && r.mor <= 6, '시작 사기 +5 (통솔 +5 로 1 더 오를 수 있다)');
  assert.equal(r.a3, true); near(r.mul3, 1.25, '3차 필살기 위력', 1e-3); assert.equal(r.awk, 3); assert.equal(r.a4, false, '아이템 3개를 다 썼고 4차는 없다');

  // 6. 초기화권은 능력치와 특성을 함께 되돌리고 각성은 남긴다
  r = await p.evaluate(() => {
    const g = __game, R = g.R; R.guanyu.traits = ['disc', 'van']; R.guanyu.pts.str = 7; R.guanyu.free = 0;
    const ok = g.resetStats('guanyu'); return { ok, traits: R.guanyu.traits, str: R.guanyu.pts.str, free: R.guanyu.free, awk: R.guanyu.awk, picks: g.traitPicks('guanyu'), again: g.resetStats('guanyu') };
  });
  assert.deepEqual([r.ok, r.traits.length, r.str, r.awk, r.picks, r.again], [true, 0, 0, 3, 10, false]); assert.ok(r.free >= 7);

  // 7. 전투 반영
  await p.click('#goBtn');
  await p.waitForTimeout(300);
  await p.evaluate(() => {
    const g = __game, R = g.R;
    R.guanyu.traits = ['scout', 'march', 'van', 'chase', 'disc', 'disc', 'firm', 'flank', 'sur', 'combo'];
    R.zhangfei.lv = 60; R.zhangfei.awk = 0; R.zhangfei.traits = ['wall', 'last', 'guard', 'terrain', 'inspire', 'medit'];
    g.runBattle({ kind: 'siege', title: '특성 시험', pUnits: ['guanyu', 'zhangfei'].map(k => ({ key: k, troops: 2000 })), eUnits: [g.enemyGen(['수비장', '守'], 2000, -1, false), g.enemyGen(['부장', '副'], 2000, -1, false)], wall: 1, wallDmg: 0, maxRound: 20, size: 'm', forts: { tower: 0, bastion: 0 } });
  });
  await p.waitForTimeout(1200);
  r = await p.evaluate(() => {
    const g = __game, B = g.B, G = g.GENS, u = B.units.find(x => x.key === 'guanyu'), z = B.units.find(x => x.key === 'zhangfei'), [e, e2] = B.units.filter(x => x.side === 'e'); const o = {};
    for (let y = 10; y <= 20; y++) for (let x = 10; x <= 21; x++) { B.m[y][x].t = 'plain'; B.m[y][x].h = 0; B.m[y][x].fire = 0; }
    const put = (a, x, y) => { a.x = a.fx = x; a.y = a.fy = y; a.defend = false; a.hid = false; a.troops = a.max = 2000; a.mor = 70; a.morDrop = 0; };
    put(u, 14, 15); put(z, 12, 12); put(e, 15, 15); put(e2, 13, 12); e.fdx = -1; e.fdy = 0; e2.fdx = -1; e2.fdy = 0; e.rng = e2.rng = 1; e.tr = e2.tr = undefined;
    o.vis = u.vis - G.guanyu.vis; o.mv = u.mv - G.guanyu.mv; o.mp = u.mp; o.awkMp = g.AWK.mp;
    // 같은 씨앗으로 두 번 계산해 특성이 있을 때와 없을 때의 피해 비율을 본다
    const ratio = (a, d, set, mul) => { const keep = a.tr, kd = d.tr; g.simSeed(7); const w = g.dmgCalc(a, d, mul || 1); set(); g.simSeed(7); const n = g.dmgCalc(a, d, mul || 1); a.tr = keep; d.tr = kd; return w / n; };
    B.round = 1; o.van = ratio(u, e, () => { u.tr = { ...u.tr, van: 0 }; });
    B.round = 3; o.vanLate = ratio(u, e, () => { u.tr = { ...u.tr, van: 0 }; });
    e.troops = 900; o.chase = ratio(u, e, () => { u.tr = { ...u.tr, chase: 0 }; }); e.troops = 2000; o.chaseFull = ratio(u, e, () => { u.tr = { ...u.tr, chase: 0 }; });
    z.defend = true; o.wall = ratio(e2, z, () => { z.tr = { ...z.tr, wall: 0 }; }); z.defend = false; o.wallOff = ratio(e2, z, () => { z.tr = { ...z.tr, wall: 0 }; });
    z.troops = 500; o.last = ratio(e2, z, () => { z.tr = { ...z.tr, last: 0 }; }); z.troops = 2000;
    B.m[12][12].t = 'forest'; o.terrain = ratio(e2, z, () => { z.tr = { ...z.tr, terrain: 0 }; }); B.m[12][12].t = 'plain';
    // 전술 배율: 정면에 선 적을 뒤에서, 숨어서
    u.x = 16; e.fdx = -1; const t1 = g.tac(u, e).mul; const k = u.tr; u.tr = {}; const t0 = g.tac(u, e).mul; u.tr = k; o.rear = (t1 - 1) / (t0 - 1); u.x = 14;
    e2.hid = true; z.fdx = 1; z.fdy = 0; const s1 = g.tac(e2, z).mul; const kz = z.tr; z.tr = {}; const s0 = g.tac(e2, z).mul; z.tr = kz; e2.hid = false; o.guard = (s1 - 1) / (s0 - 1);
    // 사기
    o.firm = [g.morMul({ mor: 10, tr: { firm: 1 } }), g.morMul({ mor: 10 }), g.morMul({ mor: 90, tr: { firm: 1 } })];
    u.mor = 70; u.morDrop = 0; g.addMor(u, -20, '시험'); o.disc = 70 - u.mor;
    // 격파: 장비(고무)가 적을 격파하면 주변 아군 사기가 더 오른다. 관우를 4칸 안에 둔다
    put(u, 12, 14); put(z, 12, 12); put(e2, 13, 12); e2.troops = 1; e2.fdx = 1; e2.fdy = 0; B.phase = 'p';
    return o;
  });
  assert.equal(r.vis, 1); assert.equal(r.mv, 1); assert.equal(r.mp, r.awkMp, '3차 각성: 시작 기력 60');
  near(r.van, 1.1, '선봉', .01); near(r.vanLate, 1, '선봉은 3라운드부터 없음', .005);
  near(r.chase, 1.12, '추격', .01); near(r.chaseFull, 1, '병력이 절반 이상이면 없음', .005);
  near(r.wall, .9, '철벽', .01); near(r.wallOff, 1, '방어 명령이 아니면 없음', .005);
  near(r.last, 1 / 1.15, '배수진', .01); near(r.terrain, 1 / 1.1, '지형 숙련', .01);
  near(r.rear, 1.2, '측후방 숙련'); near(r.guard, .5, '경계');
  assert.deepEqual(r.firm, [1, .8, 1.1], '불굴은 감소만 막는다'); assert.equal(r.disc, 12, '군기 2단계: 20 → 12');
  r = await p.evaluate(async () => {
    const g = __game, B = g.B, u = B.units.find(x => x.key === 'guanyu'), z = B.units.find(x => x.key === 'zhangfei'), e2 = B.units.filter(x => x.side === 'e')[1];
    const mp0 = z.mp; await g.doAttack(z, { u: e2, x: e2.x, y: e2.y });
    return { dead: e2.dead, near: u.mor, M: g.MORALE };
  });
  assert.equal(r.dead, true); assert.equal(r.near, 70 + r.M.killNear + 4, '고무: 주변 아군 사기 +4 추가');

  // 8. 성장 화면에 특성과 각성이 보이고 눌린다
  await p.reload();
  await p.waitForTimeout(400);
  await p.click('#goBtn');
  await p.waitForTimeout(300);
  await p.evaluate(() => { const g = __game; g.R.zhaoyun.lv = 30; g.R.zhaoyun.traits = []; g.R.zhaoyun.awk = 0; [...document.querySelectorAll('button')].find(x => /장수/.test(x.textContent) && x.offsetParent).click(); });
  await p.waitForTimeout(200);
  assert.match(await p.innerText('[data-grow="zhaoyun"]'), /특성 선택 3.*각성 가능/);
  await p.click('[data-grow="zhaoyun"]');
  await p.click('[data-tr] >> nth=0');
  assert.match(await p.innerText('#mbox'), /고를 수 있는 선택 2번/);
  const hasItem = await p.evaluate(() => !document.querySelector('#gAwk').disabled);
  if (hasItem) { await p.click('#gAwk'); assert.match(await p.innerText('#mbox'), /각성 1\/3단계/); }
  assert.equal(await p.evaluate(() => __game.R.zhaoyun.traits.length), 1);

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('traits test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
