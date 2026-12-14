// rev1: 장수 모집(STEP 2)을 확인한다. 실행: node tools/test.cjs recruit
//  확률 분포 · 1회/10회 · 거절 조건 · 저장 실패 때의 원자성(모집권·개체·이벤트) · 강제 종료와 재접속 · 묶음 기록과 정리 ·
//  결과 사본 보존 · 조건 영입 기록 분리 · 잠금과 내보내기 · 모집권 지급 · 화면(세로형 기준)
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;

(async () => {
  const browser = await chromium.launch();
  const p = await browser.newPage({ viewport: { width: 390, height: 844 } });
  const errors = [];
  p.on('pageerror', e => errors.push(e.message));
  await p.goto(PAGE);
  const perm = () => p.evaluate(() => JSON.parse(localStorage.getItem('cheonha.v1')));
  const camp = () => p.evaluate(() => JSON.parse(localStorage.getItem('cheonha.campaign.v1')));
  const give = n => p.evaluate(n => { const g = __game; return g.heroTx(() => { g.STATS.recruitTix = n; return true; }); }, n);
  const listen = () => p.evaluate(() => { const g = __game; window.__ev = []; if (window.__on) return; window.__on = 1; ['recruit:result', 'hero:gain', 'recruit:seen', 'hero:release'].forEach(t => g.BEV.on(t, e => window.__ev.push(e.type))); }); // 페이지마다 한 번만 건다
  const count = t => p.evaluate(t => window.__ev.filter(x => x === t).length, t);

  // 0. 예전 저장 이전: 보유한 인물의 조건 영입은 '받은 것'으로 옮긴다
  await p.evaluate(() => { localStorage.clear(); localStorage.setItem('cheonha.v1', JSON.stringify({ roster: { machao: { lv: 7, exp: 0, owned: true } }, stats: { seasons: 2, wins: 0, best: 3 } })); });
  await p.reload(); await p.waitForTimeout(400);
  let r = await p.evaluate(() => { const g = __game; return { rw: g.STATS.rewards, city: g.recruitCands({ kind: 'city', city: { name: '장안', size: 'c' } }).includes('machao'), info: g.recruitInfo() }; });
  assert.deepEqual(r.rw, { machao: true }); assert.equal(r.city, false, '이미 받은 조건 영입은 다시 나오지 않는다');
  assert.deepEqual([r.info.tix, r.info.pulls, r.info.cap, r.info.unseenCap, r.info.pool.length], [0, 0, 100, 30, 30]);
  assert.deepEqual(r.info.rates, { s: .1, other: .045, variant: { lubu_mage: .05 } }, '확률은 한 곳에서 읽는다');

  // 1. 확률 분포 (표본 40,000칸): +10% 는 10%, 나머지 20개 값은 각 4.5%
  r = await p.evaluate(() => {
    const g = __game, cnt = {}; let a = 20261214; g.recruitRng = () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; // mulberry32
    const R0 = JSON.stringify(g.R), S0 = JSON.stringify(g.STATS);
    for (let i = 0; i < 10000; i++) { const id = g.addHero('diaochan'); for (const v of Object.values(g.R[id].iv)) { const k = Math.round(v * 100); cnt[k] = (cnt[k] || 0) + 1; } delete g.R[id]; }
    const o = JSON.parse(R0); for (const k in g.R) if (!o[k]) delete g.R[k]; g.R.diaochan = o.diaochan; Object.assign(g.STATS, JSON.parse(S0)); g.recruitRng = null;
    const vals = Object.keys(cnt).map(Number).sort((a, b) => a - b); return { n: 40000, max: cnt[10], vals, lo: Math.min(...vals.filter(v => v !== 10).map(v => cnt[v])), hi: Math.max(...vals.filter(v => v !== 10).map(v => cnt[v])) };
  });
  assert.deepEqual(r.vals, [...Array(21)].map((_, i) => i - 10), '값은 -10 ~ +10 의 21가지');
  assert.ok(Math.abs(r.max / r.n - .10) < .01, `+10% 비율 ${r.max / r.n}`); assert.ok(r.lo / r.n > .040 && r.hi / r.n < .050, `나머지 값은 각 4.5% 근처 (${r.lo / r.n} ~ ${r.hi / r.n})`);
  await p.evaluate(() => localStorage.clear()); await p.reload(); await p.waitForTimeout(400);

  // 2. 거절: 모집권 없음, 잘못된 횟수. 모집권과 장수는 그대로
  await listen();
  r = await p.evaluate(() => { const g = __game; const a = g.recruitDraw(1), e1 = g.heroErr, b = g.recruitDraw(3), e2 = g.heroErr; return { a, e1, b, e2, n: g.heroIds().length, tix: g.recruitInfo().tix }; });
  assert.equal(r.a, false); assert.match(r.e1, /모집권이 부족/); assert.equal(r.b, false); assert.match(r.e2, /1회 또는 10회/); assert.equal(await count('recruit:result'), 0);
  const n0 = r.n;

  // 3. 1회 모집과 10회 모집: 모집권 차감, 개체 생성, 묶음 기록, 이벤트가 한 번에
  await give(12);
  r = await p.evaluate(() => { const g = __game; const a = g.recruitDraw(1); return { a, n: g.heroIds().length, info: g.recruitInfo(), pend: g.recruitPending(), v: g.heroView(a.results[0].id), perm: JSON.parse(localStorage.getItem('cheonha.v1')) }; });
  assert.equal(r.a.results.length, 1); assert.equal(r.a.tixLeft, 11); assert.equal(r.n, n0 + 1); assert.deepEqual([r.info.tix, r.info.pulls, r.info.unseen], [11, 1, 1]);
  const x = r.a.results[0];
  assert.deepEqual(Object.keys(x).sort(), ['art', 'bid', 'cls', 'dup', 'grade', 'id', 'idx', 'iv', 'ivGrade', 'key', 'name', 'no', 'rare', 'variant', 'variantName'], '결과 규격');
  assert.equal(x.bid, r.a.bid); assert.equal(x.idx, 0); assert.equal(r.v.bid, r.a.bid); assert.equal(r.v.grade, x.grade); assert.deepEqual(r.v.iv, x.iv);
  assert.deepEqual(r.pend.map(b => [b.bid, b.n, b.seen]), [[r.a.bid, 1, false]]);
  assert.equal(r.perm.stats.recruitTix, 11); assert.ok(r.perm.roster[x.id].owned, '바로 저장된다'); assert.equal(r.perm.stats.rlog.length, 1);
  assert.deepEqual([await count('recruit:result'), await count('hero:gain')], [1, 1]);
  r = await p.evaluate(() => { const g = __game; const a = g.recruitDraw(10); return { a, n: g.heroIds().length, tix: g.recruitInfo().tix, ids: new Set(a.results.map(x => x.id)).size, idx: a.results.map(x => x.idx), nos: a.results.map(x => x.no) }; });
  assert.equal(r.a.results.length, 10); assert.equal(r.ids, 10, '개체 id 가 모두 다르다'); assert.deepEqual(r.idx, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]); assert.equal(new Set(r.nos).size, 10);
  assert.equal(r.n, n0 + 11); assert.equal(r.tix, 1);
  assert.deepEqual([await count('recruit:result'), await count('hero:gain')], [2, 11], '10회 모집은 묶음 신호 1번, 획득 신호 10번');

  // 4. 변종: 여포일 때만 5% 판정. 무작위를 끼워 넣어 확인한다
  r = await p.evaluate(() => {
    const g = __game, pool = g.recruitInfo().pool, li = pool.indexOf('lubu'), gi = pool.indexOf('guanyu'); g.heroTx(() => { g.STATS.recruitTix = 3; return true; });
    const seq = q => { let i = 0; g.recruitRng = () => q[Math.min(i++, q.length - 1)]; };
    seq([(li + .5) / 30, .04, .5]); const a = g.recruitDraw(1).results[0];     // 여포, 변종 판정 0.04 < 0.05
    seq([(li + .5) / 30, .05, .5]); const b = g.recruitDraw(1).results[0];     // 여포, 0.05 는 변종 아님
    seq([(gi + .5) / 30, .0, .99]); const c = g.recruitDraw(1).results[0];     // 관우: 변종 판정 자체가 없다 → 두 번째 값이 능력치에 쓰인다
    g.recruitRng = null; return { a, b, c, hv: g.heroView(a.id) };
  });
  assert.deepEqual([r.a.key, r.a.variant, r.a.variantName, r.a.rare, r.a.cls, r.a.art], ['lubu', 'lubu_mage', '마법사 여포', true, 'str', 'lubu_mage']);
  assert.deepEqual([r.b.key, r.b.variant, r.b.rare, r.b.art], ['lubu', null, false, 'lubu']); assert.equal(r.b.dup, true, '이미 가진 인물');
  assert.deepEqual([r.c.key, r.c.variant, r.c.dup, r.c.iv.pow], ['guanyu', null, true, .1], '관우는 변종 판정 없이 바로 능력치(0.0 → +10%)');
  assert.equal(r.hv.variant, 'lubu_mage');
  const mage = r.a.id;

  // 5. 결과 사본은 뽑은 순간의 값이다: 재설정해도, 내보내도 기록은 그대로
  r = await p.evaluate(mage => {
    const g = __game; const before = g.recruitLog().find(b => b.results.some(x => x.id === mage)).results[0];
    const st = ['pow', 'ldr', 'int', 'agi'].find(s => g.R[mage].iv[s] < .1); g.ivRoll(mage, st, .1); g.ivDecide(mage, true);
    const after = g.recruitLog().find(b => b.results.some(x => x.id === mage)).results[0];
    return { same: JSON.stringify(before) === JSON.stringify(after), nowGrade: g.gradeOf(mage), snapGrade: after.grade, st, now: g.R[mage].iv[st], snap: after.iv[st] };
  }, mage);
  assert.equal(r.same, true); assert.equal(r.now, .1); assert.ok(r.snap < .1, '기록의 능력치는 바뀌지 않는다');

  // 6. 결과 확인: recruitSeen 은 한 번만 기록되고, 두 번 불러도 같다. 본 묶음은 대기 목록에서 빠진다
  r = await p.evaluate(() => { const g = __game; const pend = g.recruitPending().map(b => b.bid); const a = g.recruitSeen(pend[0]), b = g.recruitSeen(pend[0]), c = g.recruitSeen(99999); return { pend, a, b, c, left: g.recruitPending().map(b => b.bid), log: g.recruitLog().length }; });
  assert.deepEqual([r.a, r.b, r.c], [true, true, true]); assert.deepEqual(r.left, r.pend.slice(1)); assert.equal(r.log, r.pend.length, '본 묶음도 기록에는 남는다');
  assert.equal(await count('recruit:seen'), 1, '확인 신호는 한 번');

  // 7. 저장 실패 때의 원자성 (GPT 시험): 시즌 저장이 실패하거나 영구 저장이 실패하면 모집권·개체 수·번호·이벤트가 모두 그대로다
  await p.click('#goBtn'); await p.waitForTimeout(400);
  await give(10); await listen();
  r = await p.evaluate(() => {
    const g = __game, real = Storage.prototype.setItem, res = [];
    const snap = () => JSON.stringify({ n: g.heroIds().length, keys: Object.keys(g.R).length, tix: g.STATS.recruitTix, hseq: g.STATS.hseq, rb: g.STATS.rbatch, pulls: g.STATS.pulls, log: g.STATS.rlog.length, perm: localStorage.getItem('cheonha.v1'), camp: localStorage.getItem('cheonha.campaign.v1') });
    for (const failAt of [1, 2]) { const s0 = snap(); let n = 0; Storage.prototype.setItem = function (k, v) { if (++n === failAt) throw new Error('quota'); return real.call(this, k, v); };
      const out = g.recruitDraw(10), err = g.heroErr; Storage.prototype.setItem = real; res.push({ out, err, same: s0 === snap(), ev: window.__ev.length }); }
    return res;
  });
  for (const x2 of r) { assert.equal(x2.out, false); assert.match(x2.err, /저장하지 못해/); assert.equal(x2.same, true, '메모리와 두 저장이 모두 그대로'); assert.equal(x2.ev, 0, '실패한 모집은 이벤트를 내지 않는다'); }

  // 7-2. rev2: 반환값·신호·기록이 iv, ivGrade 객체를 함께 쓰지 않는다
  r = await p.evaluate(() => {
    const g = __game; g.STATS.recruitTix = (g.STATS.recruitTix || 0) + 1; let evp = null; const off = g.BEV.on('recruit:result', d => { evp = d; });
    const out = g.recruitDraw(1), id = out.results[0].id, key = Object.keys(out.results[0].iv)[0];
    const before = JSON.stringify(g.STATS.rlog.find(b => b.bid === out.bid)), iv0 = g.R[id].iv[key];
    const shared = { evOut: evp.results[0] === out.results[0] || evp.results[0].iv === out.results[0].iv, evOutG: evp.results[0].ivGrade === out.results[0].ivGrade };
    out.results[0].iv[key] = 9; out.results[0].ivGrade[key] = 'X'; evp.results[0].iv[key] = 8; evp.results[0].ivGrade[key] = 'Y'; g.recruitPending()[0].results[0].iv[key] = 7;
    if (typeof off === 'function') off();
    return { shared, logSame: before === JSON.stringify(g.STATS.rlog.find(b => b.bid === out.bid)), heroSame: g.R[id].iv[key] === iv0, outV: out.results[0].iv[key], evV: evp.results[0].iv[key], pendV: g.recruitPending().find(b => b.bid === out.bid).results[0].iv[key] === iv0, bid: out.bid };
  });
  assert.deepEqual(r.shared, { evOut: false, evOutG: false }, '신호와 반환값이 같은 객체를 쓴다');
  assert.ok(r.logSame && r.heroSame && r.pendV, '반환값·신호를 고쳐도 기록과 개체는 그대로');
  assert.deepEqual([r.outV, r.evV], [9, 8], '반환값과 신호는 서로 다른 사본');
  await p.evaluate(bid => { __game.recruitSeen(bid); window.__ev.length = 0; }, r.bid);

  // 8. 연속 저장 실패(확인 중) → [저장 다시 시도] → 정확히 한 번. 그 사이의 재시도는 받지 않는다
  r = await p.evaluate(() => {
    const g = __game, real = Storage.prototype.setItem; window.__real = real; const n0 = g.heroIds().length; let n = 0; Storage.prototype.setItem = function (k, v) { if (++n >= 2) throw new Error('quota'); return real.call(this, k, v); };
    const out = g.recruitDraw(10), err = g.heroErr, hold = g.heroHold, again = g.recruitDraw(1), mem = { n: g.heroIds().length - n0, tix: g.STATS.recruitTix }, ev = window.__ev.length;
    // rev2: 확인 중에는 결과도 새 개체도 화면 창구에 나오지 않는다 (이미 본 예전 기록은 그대로 보인다)
    const bid = g.STATS.rbatch, shownList = g.heroList().length;
    const hid = { pend: g.recruitPending().some(b => b.bid === bid), log: g.recruitLog().some(b => b.bid === bid), info: g.recruitInfo().holding, list: g.heroList().some(v => g.R[v.id].bid === bid), raw: g.heroIds().length - shownList };
    Storage.prototype.setItem = real; const again2 = g.recruitDraw(1); const ok = g.retryHeroSave();
    const shown = { pend: g.recruitPending().filter(b => b.bid === bid).map(b => b.results.length), info: g.recruitInfo().holding, list: g.heroList().filter(v => g.R[v.id].bid === bid).length };
    return { hid, shown, out, err, hold, again, again2, mem, ev, ok, after: { n: g.heroIds().length - n0, tix: g.STATS.recruitTix, hold: g.heroHold }, perm: JSON.parse(localStorage.getItem('cheonha.v1')).stats.recruitTix, camp: JSON.parse(localStorage.getItem('cheonha.campaign.v1')).STATS.recruitTix };
  });
  assert.equal(r.out, false); assert.match(r.err, /저장을 확인하는 중/); assert.equal(r.hold, true); assert.deepEqual([r.again, r.again2], [false, false], '확인 중에는 새 모집을 받지 않는다');
  assert.deepEqual(r.mem, { n: 10, tix: 0 }); assert.equal(r.ev, 0, '확정 전에는 이벤트 없음');
  assert.deepEqual(r.hid, { pend: false, log: false, info: true, list: false, raw: 10 }, '저장 확인 중에는 모집 결과와 새 개체를 화면에 내놓지 않는다');
  assert.deepEqual(r.shown, { pend: [10], info: false, list: 10 }, '저장이 확정되면 결과 10명이 보인다');
  assert.equal(r.ok, true); assert.deepEqual(r.after, { n: 10, tix: 0, hold: false }); assert.deepEqual([r.perm, r.camp], [0, 0]);
  assert.deepEqual([await count('recruit:result'), await count('hero:gain')], [1, 10], '확정 뒤 묶음 신호 1번, 획득 신호 10번');

  // 9. 강제 종료와 재접속: 기록된 모집은 다시 뽑히지 않고, 안 본 결과는 남아 있으며, 이벤트는 다시 나오지 않는다
  const pendBefore = await p.evaluate(() => __game.recruitPending());
  const heroesBefore = await p.evaluate(() => __game.heroIds());
  await p.reload(); await p.waitForTimeout(400); await listen();
  r = await p.evaluate(() => ({ pend: __game.recruitPending(), ids: __game.heroIds(), tix: __game.recruitInfo().tix }));
  assert.deepEqual(r.pend, pendBefore, '안 본 묶음과 그 결과 사본이 그대로'); assert.deepEqual(r.ids, heroesBefore); assert.equal(r.tix, 0);
  await p.click('#resumeBtn'); await p.waitForTimeout(400);
  r = await p.evaluate(() => ({ pend: __game.recruitPending().length, ids: __game.heroIds().length, ev: window.__ev.length }));
  assert.deepEqual([r.pend, r.ids, r.ev], [pendBefore.length, heroesBefore.length, 0], '이어하기 뒤에도 같고, 연출 신호는 다시 나오지 않는다');

  // 10. 기록 정리: 본 묶음만 20개로 줄인다. 안 본 묶음은 지우지 않는다. 안 본 묶음이 30개면 새 모집을 받지 않는다
  r = await p.evaluate(() => {
    const g = __game; g.RECRUIT_CFG.cap = 9999; g.heroTx(() => { g.STATS.recruitTix = 80; return true; });
    for (const b of g.recruitPending()) g.recruitSeen(b.bid);
    const seen0 = g.recruitLog().length;
    for (let i = 0; i < 24; i++) { const a = g.recruitDraw(1); g.recruitSeen(a.bid); }                    // 본 묶음을 많이 만든다
    const seenKept = g.recruitLog().filter(b => b.seen).length, newest = g.recruitLog().slice(-1)[0].bid, rb = g.STATS.rbatch;
    const un = []; for (let i = 0; i < 30; i++) un.push(g.recruitDraw(1).bid);                             // 안 본 묶음 30개
    const log = g.recruitLog(), tix = g.recruitInfo().tix, refused = g.recruitDraw(1), err = g.heroErr, tix2 = g.recruitInfo().tix;
    g.recruitSeen(un[0]); const ok = !!g.recruitDraw(1);
    return { seen0, seenKept, newestIsLast: newest === rb, unseen: log.filter(b => !b.seen).length, allUnseenKept: un.every(b => log.some(x => x.bid === b && !x.seen)), seenStill: log.filter(b => b.seen).length, tix, refused, err, tix2, ok, heroes: g.heroIds().length };
  });
  assert.equal(r.seenKept, 20, '본 묶음은 20개만 남긴다'); assert.equal(r.newestIsLast, true, '오래된 것부터 지운다');
  assert.equal(r.unseen, 30); assert.equal(r.allUnseenKept, true, '안 본 묶음은 하나도 지워지지 않는다'); assert.equal(r.seenStill, 20);
  assert.equal(r.refused, false); assert.match(r.err, /확인하지 않은 모집 결과/); assert.equal(r.tix2, r.tix, '거절되면 모집권이 줄지 않는다'); assert.equal(r.ok, true, '하나를 확인하면 다시 모집된다');
  // 보관 한도
  r = await p.evaluate(() => { const g = __game; for (const b of g.recruitPending()) g.recruitSeen(b.bid); g.RECRUIT_CFG.cap = g.heroIds().length; const t = g.recruitInfo().tix, out = g.recruitDraw(1), err = g.heroErr; g.RECRUIT_CFG.cap = 9999; return { out, err, same: t === g.recruitInfo().tix }; });
  assert.equal(r.out, false); assert.match(r.err, /보관 한도/); assert.equal(r.same, true);

  // 11. 조건 영입 기록 분리: 뽑기로 여포를 가졌어도 보스 보상은 여포가 따로 나오고, 한 번 받으면 끝
  r = await p.evaluate(() => {
    const g = __game, own = g.heroIds().some(id => g.pkOf(id) === 'lubu'), c0 = g.recruitCands({ kind: 'boss' }), n0 = g.heroIds().filter(id => g.pkOf(id) === 'lubu').length;
    const got = g.recruitHero({ kind: 'boss' }), n1 = g.heroIds().filter(id => g.pkOf(id) === 'lubu').length, c1 = g.recruitCands({ kind: 'boss' });
    const last = g.heroIds().filter(id => g.pkOf(id) === 'lubu').slice(-1)[0];
    return { own, c0, got, add: n1 - n0, c1, variant: g.R[last].variant, rw: g.STATS.rewards.lubu };
  });
  assert.equal(r.own, true); assert.deepEqual(r.c0, ['lubu', 'zhangjiao']); assert.equal(r.got, 'lubu'); assert.equal(r.add, 1, '여포를 한 명 더 받는다');
  assert.equal(r.variant, null, '보스 보상은 일반 여포'); assert.deepEqual(r.c1, ['zhangjiao'], '다음 보스 보상은 장각'); assert.equal(r.rw, true);

  // 12. 잠금과 내보내기
  r = await p.evaluate(mage => {
    const g = __game, o = {}; o.start = g.releaseBlock('guanyu'); o.dupStarter = g.heroIds().find(id => g.pkOf(id) === 'guanyu' && id !== 'guanyu');
    o.lock = g.setLock(mage, true); o.blocked = g.releaseHero(mage); o.err = g.heroErr; o.view = [g.heroView(mage).lock, g.heroView(mage).canRelease];
    o.unlock = g.setLock(mage, false); const n0 = g.heroIds().length; o.rel = g.releaseHero(mage); o.n = n0 - g.heroIds().length; o.gone = !(g.R[mage] && g.R[mage].owned); o.again = g.releaseHero(mage);
    o.relDup = o.dupStarter ? g.releaseHero(o.dupStarter) : true;
    // 첫 개체(id = 키)를 내보내면 그 id 는 다시 쓰지 않는다
    const first = g.heroIds().find(id => g.GENS[id] && g.GENS[id].recruit.type !== 'start' && !g.releaseBlock(id)); o.first = first; o.relFirst = g.releaseHero(first); o.relErr = g.heroErr;
    o.placeholder = g.R[first] && g.R[first].owned === false; const nid = g.addHero(first); o.newId = nid !== first && nid.startsWith(first + '#');
    o.perm = !(JSON.parse(localStorage.getItem('cheonha.v1')).roster[mage] || {}).owned;
    return o;
  }, mage);
  assert.match(r.start, /처음부터 함께한/); assert.equal(r.lock, true); assert.equal(r.blocked, false); assert.match(r.err, /잠긴/); assert.deepEqual(r.view, [true, false]);
  assert.deepEqual([r.unlock, r.rel, r.n, r.gone, r.again, r.relDup, r.perm], [true, true, 1, true, false, true, true]);
  assert.deepEqual([r.relFirst, r.placeholder, r.newId], [true, true, true], '내보낸 첫 개체의 id 는 다시 쓰지 않는다: ' + r.first + ' / ' + r.relErr);
  assert.ok(await count('hero:release') >= 2);

  // 13. 모집 화면 (세로형 390×844): 모집권, 1회 모집, 결과 확인
  await give(1);
  await p.evaluate(() => [...document.querySelectorAll('button')].find(x => /장수/.test(x.textContent) && x.offsetParent).click()); await p.waitForTimeout(150);
  assert.match(await p.innerText('#rcOpen'), /모집권 1장/);
  await p.click('#rcOpen'); await p.waitForTimeout(100);
  assert.match(await p.innerText('#mbox'), /능력치 한 칸이 \+10%\(S\)일 확률 10%, 그 밖의 값은 각 4\.5%[\s\S]*여포는 5% 확률로 마법사 여포/);
  assert.equal(await p.evaluate(() => document.querySelector('#rc10').disabled), true, '모집권이 모자라면 10회는 잠긴다');
  await p.click('#rc1'); await p.waitForSelector('#rcSeen');
  assert.match(await p.innerText('#mbox'), /모집권 0장[\s\S]*모집 결과 · 1명[\s\S]*무력 [+-]?\d+%/);
  assert.equal(await p.evaluate(() => { const b = document.querySelector('#rcSeen').getBoundingClientRect(); return b.width > 0 && b.right <= innerWidth + 1; }), true, '확인 버튼이 화면 안에 있다');
  await p.evaluate(() => { const b = document.querySelector('#rcSeen'); b.scrollIntoView(); b.click(); }); await p.waitForTimeout(100);
  assert.equal(await p.evaluate(() => __game.recruitPending().length), 0); assert.equal(await p.locator('#rcSeen').count(), 0);

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('recruit test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
