// rev1: 보상 연출 연결 규격 — 지급 기록 번호, 저장이 확인된 뒤에만 나오는 신호(item:grant, season:report), 본 표시(itemSeen)가 수량을 바꾸지 않는지, 재접속, 예전 저장
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;
(async () => {
  const browser = await chromium.launch();
  try {
    const errors = [];
    const open = async (clear = true) => { const p = await browser.newPage({ viewport: { width: 390, height: 844 } }); p.on('pageerror', e => errors.push(e.message)); await p.goto(PAGE); if (clear) { await p.evaluate(() => localStorage.clear()); await p.reload(); } await p.waitForTimeout(300); return p; };
    const listen = p => p.evaluate(() => { window.__ev = []; ['item:grant', 'season:report'].forEach(t => __game.BEV.on(t, e => window.__ev.push(JSON.parse(JSON.stringify(e))))); });
    const ev = p => p.evaluate(() => window.__ev);
    const perm = p => p.evaluate(() => JSON.parse(localStorage.getItem('cheonha.v1')));
    const failPerm = (p, on) => p.evaluate(on => { if (on) { const real = Storage.prototype.setItem; window.__real = real; Storage.prototype.setItem = function (k, v) { if (k === 'cheonha.v1') throw new Error('quota'); return real.call(this, k, v); }; } else Storage.prototype.setItem = window.__real; }, on);
    // ---- 1. 모집으로 장수 10명: 저장이 실패한 동안에는 신호도 대기 목록도 없다 ----
    let p = await open(); await p.click('#goBtn'); await p.waitForTimeout(200); await listen(p);
    await p.evaluate(() => { const g = __game; g.heroTx(() => { g.STATS.recruitTix = 15; return true }); for (let i = 0; i < 3; i++) { const o = g.recruitDraw(1); g.recruitSeen(o.bid) } });
    assert.deepEqual([(await ev(p)).length, await p.evaluate(() => __game.itemPending().length)], [0, 0], '보상이 없으면 조용하다');
    const held = await p.evaluate(() => { const g = __game, old = Storage.prototype.setItem; let n = 0; Storage.prototype.setItem = function (k, v) { if (++n > 1) throw Error('quota'); return old.call(this, k, v) }; try { return g.recruitDraw(1) } finally { Storage.prototype.setItem = old } }); // 두 저장 중 하나만 쓰인 상태(확인 중)
    assert.equal(held, false); assert.deepEqual([(await ev(p)).filter(e => e.type === 'item:grant').length, await p.evaluate(() => __game.itemPending().length), await p.evaluate(() => __game.heroHold)], [0, 0, true], '저장 확인 전에는 내보내지 않는다');
    await p.evaluate(() => { __game.retryHeroSave(); __game.retryHeroSave() });
    let e = (await ev(p)).filter(x => x.type === 'item:grant'); assert.equal(e.length, 1, '저장이 확인되면 한 번 나온다');
    assert.deepEqual([e[0].code, e[0].first, e[0].items, e[0].reason, typeof e[0].id, e[0].season], ['first:heroes10', true, { ivTix: 3 }, '장수 10명 보유', 'number', 1]);
    assert.equal((await perm(p)).stats.glog.find(x => x.id === e[0].id).code, 'first:heroes10', '저장에도 같은 번호로 들어 있다');
    await p.evaluate(() => { __game.itemSync(); __game.checkpoint(); }); assert.equal((await ev(p)).filter(x => x.type === 'item:grant').length, 1, '같은 기록을 두 번 알리지 않는다');
    // ---- 2. 다시 켜면 아직 보지 않은 것은 다시 나온다. 본 표시는 수량을 바꾸지 않는다 ----
    await p.reload(); await p.waitForTimeout(300); await listen(p); await p.click('#resumeBtn'); await p.waitForTimeout(200);
    const pend = await p.evaluate(() => __game.itemPending()); assert.deepEqual(pend.map(x => [x.id, x.code, x.seen]), [[e[0].id, 'first:heroes10', false]]);
    await p.evaluate(() => __game.checkpoint()); assert.equal((await ev(p)).filter(x => x.type === 'item:grant').length, 1, '재접속 뒤 한 번 다시 알린다');
    const seen = await p.evaluate(id => { const g = __game, n0 = g.STATS.ivTix, a = g.itemSeen(id), b = g.itemSeen(id), c = g.itemSeen('all'); return { a, b, c, same: g.STATS.ivTix === n0, n: n0, pending: g.itemPending().length, log: g.itemLog().map(x => [x.id, x.seen]) }; }, e[0].id);
    assert.deepEqual(seen, { a: 1, b: 0, c: 0, same: true, n: 3, pending: 0, log: [[e[0].id, true]] }, '본 표시는 한 번, 수량은 그대로');
    await p.reload(); await p.waitForTimeout(300); await p.click('#resumeBtn'); await p.waitForTimeout(200);
    assert.equal(await p.evaluate(() => __game.itemPending().length), 0, '본 것은 다시 나오지 않는다'); await p.close();
    // ---- 3. 시즌 정산: 영구 저장이 실패한 동안에는 신호가 없고, 성공하면 정산 기록이 한 번 나온다 ----
    p = await open(); await p.click('#goBtn'); await p.waitForTimeout(300); await listen(p);
    await p.evaluate(() => { const g = __game; g.gainExp('guanyu', 100); g.W.t = 49; g.checkpoint(); });
    const lvBefore = await p.evaluate(() => Object.fromEntries(Object.keys(__game.R).filter(k => __game.R[k].owned).map(k => [k, __game.R[k].lv])));
    await failPerm(p, true); await p.evaluate(() => { __game.checkEnd(); }); await p.waitForTimeout(200);
    assert.equal(await p.evaluate(() => document.querySelector('#mbox h2').textContent), '저장 실패'); assert.equal((await ev(p)).length, 0, '저장 전에는 정산 신호가 없다');
    await failPerm(p, false); await p.click('.mbtns button'); await p.waitForTimeout(300);
    const all = await ev(p), rep = all.filter(x => x.type === 'season:report'), grants = all.filter(x => x.type === 'item:grant');
    assert.equal(rep.length, 1); const { type: _t, round: _r, ...r } = rep[0], st = (await perm(p)).stats; // 신호에는 type·round 가 덧붙는다
    assert.deepEqual([r.season, r.turns, r.ranks.length, r.ranks.filter(x => x.me).length, r.ranks[r.myRank - 1].me, r.myCities], [1, 49, 4, 1, true, r.ranks[r.myRank - 1].cities]);
    assert.deepEqual(r.ranks.map(x => x.rank), [1, 2, 3, 4]); assert.ok(r.ranks.every((x, i) => i === 0 || r.ranks[i - 1].cities >= x.cities), '성 수 순서');
    assert.equal(r.recruitTix.total, st.recruitTix); assert.ok(r.recruitTix.gain >= 1);
    assert.deepEqual(r.items.total, { ivTix: st.ivTix || 0, rerollTix: st.rerollTix || 0, resetTix: st.resetTix || 0, awkItem: st.awkItem || 0 }, '정산 기록의 보유 수량 = 저장된 수량');
    assert.deepEqual(grants.map(g => g.id), r.items.grantIds, '정산에서 생긴 지급 기록 번호와 item:grant 신호가 같다'); assert.ok(grants.some(g => g.code === 'season@0') && grants.some(g => g.code === 'first:season1' && g.first));
    let sum = {}; grants.forEach(g => { for (const k in g.items) sum[k] = (sum[k] || 0) + g.items[k]; }); sum = Object.fromEntries(Object.entries(sum).sort()); assert.deepEqual(sum, Object.fromEntries(['ivTix', 'rerollTix', 'resetTix', 'awkItem'].filter(k => st[k] > 0).map(k => [k, st[k]]).sort()), '지급 기록의 합 = 받은 수량(새 계정)');
    const gyRow = r.exp.heroes.find(h => h.id === 'guanyu'); assert.equal(r.exp.heroes.length, Object.keys(lvBefore).length);
    assert.ok(gyRow.gain >= 100 + r.exp.seasonBonus && gyRow.bonus === r.exp.seasonBonus, '시즌 동안 번 경험치(전투 + 시즌 보상)'); assert.equal(gyRow.lv1, st && (await perm(p)).roster.guanyu.lv); assert.ok(gyRow.lv1 >= gyRow.lv0 && gyRow.up === gyRow.lv1 - gyRow.lv0);
    assert.deepEqual(st.lastSeason, r, '정산 기록은 영구 저장에 들어 있다');
    await p.reload(); await p.waitForTimeout(300); assert.deepEqual(await p.evaluate(() => __game.seasonReport()), r, '다시 켜도 같은 기록을 읽는다');
    assert.deepEqual(await p.evaluate(() => __game.itemPending().map(x => x.id)), r.items.grantIds, '보지 않은 지급 기록은 남아 있다'); await p.close();
    // ---- 4. 예전 저장(번호 없는 기록)은 번호를 받고 '이미 본 것'이 된다 ----
    p = await open(); await p.evaluate(() => localStorage.setItem('cheonha.v1', JSON.stringify({ roster: { guanyu: { lv: 5, exp: 0, owned: true } }, stats: { seasons: 2, ivTix: 2, grants: { 'season@0': 1 }, glog: [{ src: '시즌 2위', items: { ivTix: 1 }, s: 0 }, { src: '첫 시즌 완주', items: { ivTix: 1 }, s: 0 }] } })));
    await p.reload(); await p.waitForTimeout(300);
    assert.deepEqual(await p.evaluate(() => { const g = __game; return [g.itemPending().length, g.itemLog().map(x => [x.id, x.seen, x.code]), g.STATS.ivTix, g.seasonReport()]; }), [0, [[1, true, 'old'], [2, true, 'old']], 2, null]);
    assert.deepEqual(errors, []); console.log('reward-link: ok');
  } finally { await browser.close(); }
})().catch(e => { console.error(String(e.stack || e).slice(0, 900)); process.exitCode = 1; });
