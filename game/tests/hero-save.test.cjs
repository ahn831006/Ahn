// rev1: GPT 교차 검증(PR #38) 1~3번의 회귀 테스트.
//  1) 성장 화면의 변경은 창을 닫지 않고 강제 종료해도 정확히 한 번 반영된다 (영구 저장과 시즌 이어하기 양쪽)
//  2) 자동 선발(방어전 직접 지휘, 출진 추천)에 같은 인물이 둘 들어가지 않는다
//  3) 등급은 +10% 능력치 한 개당 S 하나, 최고값은 잠긴다
// 실행: node tools/test.cjs hero-save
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
  await p.waitForTimeout(400);
  const perm = () => p.evaluate(() => JSON.parse(localStorage.getItem('cheonha.v1')));
  const camp = () => p.evaluate(() => JSON.parse(localStorage.getItem('cheonha.campaign.v1')));
  // 강제 종료 뒤 다시 켜서 이어하기
  const killAndResume = async () => { await p.reload(); await p.waitForTimeout(400); const before = await p.evaluate(() => ({ R: JSON.parse(JSON.stringify(__game.R)), S: { ...__game.STATS } })); await p.click('#resumeBtn'); await p.waitForTimeout(300); return before; };
  const openGrow = async id => { await p.evaluate(() => [...document.querySelectorAll('button')].find(x => /장수/.test(x.textContent) && x.offsetParent).click()); await p.waitForTimeout(150); await p.click(`[data-grow="${id}"]`); await p.waitForTimeout(100); };

  // 준비: 마법사 여포와 아이템을 가진 상태를 시즌 저장과 영구 저장에 함께 둔다
  const mage = await p.evaluate(() => {
    const g = __game; g.addHero('lubu', { iv: { pow: 0, ldr: 0, int: 0, agi: 0 } }); const m = g.addHero('lubu', { variant: 'lubu_mage', iv: { pow: 0, ldr: 0, int: 0, agi: 0 } });
    g.R.lubu.lv = 50; g.R[m].lv = 30; g.R[m].free = 87;
    g.heroTx(() => { Object.assign(g.STATS, { ivTix: 1, awkItem: 1, rerollTix: 1, resetTix: 1 }); return true; });
    return m;
  });
  assert.ok((await camp()).R[mage], '준비 상태가 시즌 저장에 있다'); assert.equal((await perm()).stats.ivTix, 1);

  // 1-1. 무료 재설정 직후 강제 종료 (창을 닫지 않음)
  await openGrow(mage);
  await p.click('[data-iv="ldr"]');
  const rolled = await p.evaluate(m => __game.R[m].ivPend, mage);
  assert.equal(rolled.stat, 'ldr');
  let b = await killAndResume();
  assert.deepEqual(b.R[mage].ivPend, rolled, '영구 저장에 후보가 남는다'); assert.equal(b.R[mage].ivFree.ldr, 0);
  let r = await p.evaluate(m => ({ pend: __game.R[m].ivPend, free: __game.R[m].ivFree.ldr, world: !!__game.W }), mage);
  assert.deepEqual(r.pend, rolled, '이어하기 뒤에도 같은 후보'); assert.equal(r.free, 0, '무료 기회는 한 번만 쓰인다'); assert.ok(r.world);

  // 1-2. 유지 직후 강제 종료
  await openGrow(mage);
  await p.click('[data-ivd="0"]');
  await killAndResume();
  r = await p.evaluate(m => ({ pend: __game.R[m].ivPend, ldr: __game.R[m].iv.ldr, free: __game.R[m].ivFree.ldr }), mage);
  assert.deepEqual([r.pend, r.ldr, r.free], [null, 0, 0], '유지: 값 그대로, 후보 없음, 무료 기회는 돌아오지 않는다');

  // 1-3. 재설정권 사용 직후, 적용 직후 강제 종료
  await openGrow(mage);
  await p.click('[data-iv="ldr"]');
  const rolled2 = await p.evaluate(m => __game.R[m].ivPend, mage);
  await killAndResume();
  r = await p.evaluate(m => ({ pend: __game.R[m].ivPend, tix: __game.STATS.ivTix }), mage);
  assert.deepEqual(r.pend, rolled2); assert.equal(r.tix, 0, '재설정권은 정확히 한 장 줄었다');
  await openGrow(mage);
  await p.click('[data-ivd="1"]');
  await killAndResume();
  r = await p.evaluate(m => ({ pend: __game.R[m].ivPend, ldr: __game.R[m].iv.ldr, tix: __game.STATS.ivTix }), mage);
  assert.deepEqual([r.pend, r.ldr, r.tix], [null, rolled2.value, 0], '적용한 값이 남는다');

  // 1-4. 성장·특성·각성·초기화도 같은 흐름
  await openGrow(mage);
  await p.click('[data-st="int"][data-n="5"]');
  await p.click('[data-tr] >> nth=0');
  await p.click('#gAwk');
  await killAndResume();
  r = await p.evaluate(m => { const R = __game.R[m], S = __game.STATS; return { int: R.pts.int, free: R.free, traits: R.traits.length, awk: R.awk, item: S.awkItem }; }, mage);
  assert.deepEqual(r, { int: 5, free: 82, traits: 1, awk: 1, item: 0 }, '능력치·특성·각성과 아이템 소모가 한 번씩');
  await openGrow(mage);
  await p.click('#gReroll');
  await p.click('#gReset');
  await killAndResume();
  r = await p.evaluate(m => { const R = __game.R[m], S = __game.STATS; return { int: R.pts.int, free: R.free, traits: R.traits.length, rr: R.rr, reroll: S.rerollTix, reset: S.resetTix, awk: R.awk }; }, mage);
  assert.deepEqual(r, { int: 0, free: 87, traits: 0, rr: 1, reroll: 0, reset: 0, awk: 1 }, '다시 뽑기권·초기화권도 한 번씩');

  // 1-5. 저장에 실패하면 성공으로 안내하지 않고, 메모리도 저장도 그대로다
  r = await p.evaluate(m => {
    const g = __game, before = JSON.stringify(g.R[m]), s0 = localStorage.getItem('cheonha.v1'), c0 = localStorage.getItem('cheonha.campaign.v1');
    const real = Storage.prototype.setItem; const res = [];
    for (const failAt of [1, 2]) { // 첫 번째 쓰기(시즌 저장)에서 실패, 두 번째 쓰기(영구 저장)에서 실패
      let n = 0; Storage.prototype.setItem = function (k, v) { if (++n === failAt) throw new Error('quota'); return real.call(this, k, v); };
      const out = g.allocStat(m, 'int', 3), err = g.heroErr; Storage.prototype.setItem = real;
      res.push({ out, err, same: before === JSON.stringify(g.R[m]), perm: s0 === localStorage.getItem('cheonha.v1'), camp: c0 === localStorage.getItem('cheonha.campaign.v1') });
    }
    return { res, after: g.allocStat(m, 'int', 3), err2: g.heroErr };
  }, mage);
  for (const x of r.res) { assert.equal(x.out, false); assert.match(x.err, /저장하지 못해/); assert.deepEqual([x.same, x.perm, x.camp], [true, true, true], '실패하면 메모리와 두 저장을 모두 되돌린다'); }
  assert.equal(r.after, 3, '저장이 되면 다시 된다'); assert.equal(r.err2, '');

  // 1-6. 영구 저장만 뒤처진 경우(두 번의 쓰기 사이에 종료): 켤 때 시즌 저장의 장수 상태를 따른다
  await p.evaluate(m => { const s = JSON.parse(localStorage.getItem('cheonha.v1')); s.roster[m].pts.int = 0; s.roster[m].free = 87; s.stats.hv -= 1; localStorage.setItem('cheonha.v1', JSON.stringify(s)); }, mage);
  b = await killAndResume();
  assert.equal(b.R[mage].pts.int, 3, '이어하기를 누르기 전에도 최신 상태를 읽는다');
  assert.equal(await p.evaluate(m => __game.R[m].pts.int, mage), 3);

  // 1-7. (GPT 재검증) 시즌 저장은 쓰였는데 영구 저장과 되돌리는 쓰기까지 계속 실패하는 경우.
  //      안내는 '확인 중', 어느 경로로 복구해도 결과는 하나(적용: 재설정권 1장 차감, 후보 대기), 두 번 차감되지 않는다
  const holdCase = async () => p.evaluate(m => {
    const g = __game, R = g.R[m]; window.__iv = []; if (!window.__ivOn) { window.__ivOn = 1; g.BEV.on('hero:iv', e => window.__iv.push(e.value)); }
    g.heroTx(() => { R.ivPend = null; R.ivFree.ldr = 0; R.iv.ldr = .09; g.STATS.ivTix = 2; return true; });
    const real = Storage.prototype.setItem; window.__real = real; let n = 0; Storage.prototype.setItem = function (k, v) { if (++n >= 2) throw new Error('quota'); return real.call(this, k, v); };
    const out = g.ivRoll(m, 'ldr', .07), err = g.heroErr, hold = g.heroHold;
    const again = g.ivRoll(m, 'pow', .05), err2 = g.heroErr, other = g.allocStat(m, 'int', 1);       // 확인이 끝나기 전의 재시도와 다른 변경
    const mem = { tix: g.STATS.ivTix, pend: R.ivPend }, evDuring = window.__iv.length;
    Storage.prototype.setItem = real;                                                               // 저장 차단을 푼다
    return { out, err, hold, again, err2, other, mem, evDuring };
  }, mage);
  const want = { stat: 'ldr', old: .09, value: .07 };
  // 경로 B: 창을 닫고 정상 자동 저장이 한 번 돈 뒤 다시 켠다
  r = await holdCase();
  assert.equal(r.out, false); assert.match(r.err, /저장을 확인하는 중/); assert.equal(r.hold, true);
  assert.deepEqual([r.again, r.other], [false, false], '확인이 끝나기 전에는 다른 변경을 받지 않는다'); assert.match(r.err2, /저장을 확인하는 중/);
  assert.deepEqual(r.mem, { tix: 1, pend: want }, '메모리는 기록된 쪽(적용)과 같다'); assert.equal(r.evDuring, 0, '확정 전에는 이벤트를 내지 않는다');
  r = await p.evaluate(m => { const g = __game; g.checkpoint(); return { hold: g.heroHold, tix: g.STATS.ivTix, ev: window.__iv.slice(), perm: JSON.parse(localStorage.getItem('cheonha.v1')).stats.ivTix, camp: JSON.parse(localStorage.getItem('cheonha.campaign.v1')).STATS.ivTix }; }, mage);
  assert.deepEqual(r, { hold: false, tix: 1, ev: [.07], perm: 1, camp: 1 }, '자동 저장 때 기록이 끝나고 한 번만 차감된다');
  await killAndResume();
  const pathB = await p.evaluate(m => ({ tix: __game.STATS.ivTix, pend: __game.R[m].ivPend }), mage);
  // 경로 A: 저장이 풀리자마자 바로 다시 켠다
  r = await holdCase();
  assert.equal(r.hold, true);
  await killAndResume();
  const pathA = await p.evaluate(m => ({ tix: __game.STATS.ivTix, pend: __game.R[m].ivPend, hold: __game.heroHold }), mage);
  assert.deepEqual(pathB, { tix: 1, pend: want }); assert.deepEqual(pathA, { tix: 1, pend: want, hold: false }, '두 복구 경로의 결과가 같다');
  r = await p.evaluate(m => { const g = __game; const ok = g.ivDecide(m, false); return { ok, tix: g.STATS.ivTix, ldr: g.R[m].iv.ldr }; }, mage);
  assert.deepEqual(r, { ok: true, tix: 1, ldr: .09 }, '복구 뒤 정상 동작, 추가 차감 없음');

  // 1-8. (GPT 재검증 2) 확인 중에 같은 버튼을 다시 눌러도 새 요청이 되지 않는다. [저장 다시 시도]는 저장만 한다
  await p.evaluate(m => { const g = __game, R = g.R[m]; g.heroTx(() => { R.lv = 30; R.traits = []; R.rr = 0; R.awk = 0; R.pts.int = 0; R.free = 87; R.ivPend = null; R.ivFree.pow = 1; R.iv.pow = 0; Object.assign(g.STATS, { rerollTix: 2, awkItem: 1, ivTix: 1 }); return true; }); }, mage);
  await openGrow(mage);
  await p.evaluate(() => { const real = Storage.prototype.setItem; window.__real = real; let n = 0; Storage.prototype.setItem = function (k, v) { if (++n >= 2) throw new Error('quota'); return real.call(this, k, v); }; });
  await p.click('#gReroll');
  assert.match(await p.innerText('#mbox'), /저장을 확인하는 중[\s\S]*저장 다시 시도/);
  r = await p.evaluate(() => ({ enabled: [...document.querySelectorAll('#mbox .mbody button')].filter(x => !x.disabled).map(x => x.id), tix: __game.STATS.rerollTix }));
  assert.deepEqual(r.enabled, ['gRetry'], '확인 중에는 [저장 다시 시도]만 눌린다'); assert.equal(r.tix, 1);
  await p.click('#gRetry');                                                    // 저장이 아직 막혀 있다
  assert.equal(await p.evaluate(() => __game.heroHold), true); assert.match(await p.innerText('#mbox'), /저장을 확인하는 중/);
  await p.evaluate(() => { Storage.prototype.setItem = window.__real; });     // 저장 차단 해제
  // 잠긴 버튼을 억지로 다시 누르거나, 같은 기능을 직접 다시 불러도 새 요청이 되지 않는다 (다른 성장 기능 포함)
  r = await p.evaluate(m => {
    const g = __game, R = g.R[m]; document.querySelector('#gReroll').click();
    const tries = { reroll: g.rerollTraits(m), alloc: g.allocStat(m, 'int', 5), auto: g.autoAlloc(m), trait: g.pickTrait(m, g.traitOffer(m)[0]), awk: g.awaken(m), iv: g.ivRoll(m, 'pow', .05), reset: g.resetStats(m) };
    return { tries, hold: g.heroHold, tix: g.STATS.rerollTix, rr: R.rr, int: R.pts.int, traits: R.traits.length, awk: R.awk, item: g.STATS.awkItem, pend: R.ivPend, free: R.ivFree.pow, ivTix: g.STATS.ivTix };
  }, mage);
  assert.ok(Object.values(r.tries).every(v => !v), '확인 중에는 모든 변경을 거절: ' + JSON.stringify(r.tries));
  assert.deepEqual([r.hold, r.tix, r.rr, r.int, r.traits, r.awk, r.item, r.pend, r.free, r.ivTix], [true, 1, 1, 0, 0, 0, 1, null, 1, 1], '저장이 풀린 뒤 다시 눌러도 한 번만 반영');
  await p.click('#gRetry');
  r = await p.evaluate(m => ({ hold: __game.heroHold, tix: __game.STATS.rerollTix, rr: __game.R[m].rr, perm: JSON.parse(localStorage.getItem('cheonha.v1')).stats.rerollTix, camp: JSON.parse(localStorage.getItem('cheonha.campaign.v1')).STATS.rerollTix, permRr: JSON.parse(localStorage.getItem('cheonha.v1')).roster[m].rr }), mage);
  assert.deepEqual(r, { hold: false, tix: 1, rr: 1, perm: 1, camp: 1, permRr: 1 }, '[저장 다시 시도]는 저장만 한다: 1장 남음, 다시 뽑기 1회');
  assert.match(await p.innerText('#mbox'), /저장되었습니다/);
  assert.ok(await p.evaluate(() => !document.querySelector('#gReroll').disabled), '확정 뒤에는 버튼이 다시 열린다');
  await p.click('#gReroll');                                                   // 확정 뒤의 클릭은 새 요청이다
  await killAndResume();
  r = await p.evaluate(m => ({ tix: __game.STATS.rerollTix, rr: __game.R[m].rr }), mage);
  assert.deepEqual(r, { tix: 0, rr: 2 });

  // 2-1. 방어전 직접 지휘: 일반 여포(50)와 마법사 여포(30)가 함께 뽑히지 않는다
  r = await p.evaluate(async mage => {
    const g = __game, W = g.W, c = W.cities[W.capital];
    const cand = g.heroIds().filter(k => g.assignHeroes([k], 'defend', false).ok).length;
    g.defendCity(c, { o: 1, send: 900 }); await new Promise(r => setTimeout(r, 200));
    return { cand };
  }, mage);
  await p.getByText('직접 지휘', { exact: true }).click();
  await p.waitForTimeout(1200);
  r = await p.evaluate(mage => { const g = __game, ks = g.B.units.filter(u => u.side === 'p' && u.key).map(u => u.key); return { ks, pk: ks.map(g.pkOf), hs: Object.keys(g.W.hs).filter(k => g.W.hs[k].def === g.W.t), mageFat: (g.W.hs[mage] || {}).fat || 0 }; }, mage);
  assert.equal(r.ks.length, 3); assert.equal(new Set(r.pk).size, 3, '세 명 모두 다른 인물: ' + r.ks.join(','));
  assert.ok(r.ks.includes('lubu') && !r.ks.includes(mage), '레벨이 높은 일반 여포가 나간다');
  assert.deepEqual(r.hs.sort(), [...r.ks].sort(), '참전 기록은 확정된 명단에만'); assert.equal(r.mageFat, 0, '뽑히지 않은 개체는 피로가 쌓이지 않는다');

  // 2-2. 출진 추천 명단
  await p.evaluate(() => localStorage.removeItem('cheonha.campaign.v1'));
  await p.reload();
  await p.waitForTimeout(400);
  await p.click('#goBtn');
  await p.waitForTimeout(400);
  await p.evaluate(async () => { const g = __game; for (const c of g.W.cities) { if (c.owner === 0) continue; g.sortie(c.id); await new Promise(r => setTimeout(r, 60)); if (!document.querySelector('#modal').hidden && document.querySelector('#sGen')) break; } });
  r = await p.evaluate(() => { const on = [...document.querySelectorAll('#sGen .gchip.on')].map(x => x.dataset.k); return { on, pk: on.map(__game.pkOf) }; });
  assert.ok(r.on.length >= 2); assert.equal(new Set(r.pk).size, r.pk.length, '추천 명단에 같은 인물이 둘 없다: ' + r.on.join(','));

  // 3. 등급: 21^4 = 194,481 조합 전부에서 S 의 수 = +10% 인 칸의 수. 레벨·각성은 등급을 바꾸지 않는다
  r = await p.evaluate(mage => {
    const g = __game, R = g.R[mage]; let bad = 0, all = 0; const keep = { ...R.iv };
    for (let a = -10; a <= 10; a++) for (let b = -10; b <= 10; b++) for (let c = -10; c <= 10; c++) for (let d = -10; d <= 10; d++) {
      R.iv = { pow: a / 100, ldr: b / 100, int: c / 100, agi: d / 100 }; const n = [a, b, c, d].filter(x => x === 10).length, gr = g.gradeOf(mage);
      const want = n ? 'S'.repeat(n) : (a + b + c + d >= 0 ? 'A' : 'B'); if (gr !== want) bad++; all++;
    }
    R.iv = { pow: .1, ldr: .1, int: 0, agi: -.1 }; const g1 = g.gradeOf(mage); R.lv = 100; R.awk = 3; const g2 = g.gradeOf(mage); R.iv = keep;
    return { all, bad, g1, g2 };
  }, mage);
  assert.deepEqual(r, { all: 194481, bad: 0, g1: 'SS', g2: 'SS' });

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('hero-save test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
