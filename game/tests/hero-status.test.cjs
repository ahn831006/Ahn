// rev1: 장수 상태(출정·방어·귀환·부상·피로)와 중복 편성 방지를 확인한다.
// 실행: node game/tests/hero-status.test.cjs
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;

async function clickThrough(p, n = 12) {
  for (let k = 0; k < n; k++) {
    await p.waitForTimeout(150);
    if (!(await p.$eval('#modal', m => !m.hidden))) continue;
    const btns = await p.$$('.mbtns button');
    const labels = await Promise.all(btns.map(b => b.textContent()));
    const i = labels.findIndex(l => l.includes('나중에') || l.includes('자동'));
    await btns[i >= 0 ? i : 0].click();
  }
}
async function openSortie(p) {
  return p.evaluate(async () => {
    const g = __game, W = g.W;
    for (const c of W.cities) {
      if (c.owner === 0) continue;
      const keep = [c.owner, c.troops];
      c.owner = -1; c.troops = 100000; // 자동 전투가 반드시 실패하도록 수비를 크게 둔다
      g.sortie(c.id);
      await new Promise(r => setTimeout(r, 60));
      if (!document.querySelector('#modal').hidden && document.querySelector('#sGen')) return c.id;
      [c.owner, c.troops] = keep;
    }
    return -1;
  });
}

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
  const st = k => p.evaluate(k => { const s = __game.heroStatus(k); return { code: s.code, sortie: s.sortie, defend: s.defend, fat: __game.W.hs?.[k]?.fat || 0 }; }, k);
  const FAT = await p.evaluate(() => __game.FAT);

  // 1. 처음에는 모두 대기
  assert.deepEqual(await st('guanyu'), { code: 'idle', sortie: true, defend: true, fat: 0 });

  await p.evaluate(()=>{__game.W.back={guanyu:1};__game.W.hs.guanyu.fat=__game.FAT.max});
  assert.equal((await st("guanyu")).sortie,false);
  assert.equal((await st("guanyu")).defend,false);
  await p.evaluate(()=>{__game.W.back={};__game.W.hs.guanyu.fat=0});
  // 2. 편성 검사: 중복, 미보유, 인원 초과, 장각 토벌전의 장각
  const chk = await p.evaluate(() => {
    const g = __game, a = (k, u, b) => g.assignHeroes(k, u, b).ok;
    g.R.zhangjiao.owned = true;
    const r = {
      ok: a(['guanyu', 'zhangfei'], 'sortie'), dup: a(['guanyu', 'guanyu'], 'sortie'), unowned: a(['machao'], 'sortie'),
      six: a(['liubei', 'guanyu', 'zhangfei', 'zhaoyun', 'zhuge', 'huatuo'], 'sortie'), four: a(['guanyu', 'zhangfei', 'zhaoyun', 'zhuge'], 'defend'),
      twinBoss: a(['zhangjiao'], 'sortie', true), twinDef: a(['zhangjiao'], 'defend', true), twinOther: a(['zhangjiao'], 'sortie', false),
    };
    g.R.zhangjiao.owned = false; return r;
  });
  assert.deepEqual(chk, { ok: true, dup: false, unowned: false, six: false, four: false, twinBoss: false, twinDef: false, twinOther: true });

  // 3. 병력 차감: 보유량을 넘으면 거절하고 아무것도 빼지 않는다
  const tr = await p.evaluate(() => {
    const g = __game, c = g.W.cities[g.W.capital], have = c.troops;
    const over = g.commitTroops(c.id, false, have), afterOver = c.troops;
    const small = g.commitTroops(c.id, false, 150);
    const ok = g.commitTroops(c.id, false, 1000), afterOk = c.troops;
    c.troops = have;
    return { have, over, afterOver, small, ok, afterOk };
  });
  assert.equal(tr.over, 0); assert.equal(tr.afterOver, tr.have, '거절하면 병력이 그대로');
  assert.equal(tr.small, 0, '200 미만은 거절');
  assert.equal(tr.ok, 1000); assert.equal(tr.afterOk, tr.have - 1000, '뺀 만큼만 줄어든다');

  // 4. 자동 전투로 출진(실패) → 출진한 장수는 귀환 중, 피로 +25, 병력은 생존분만 돌아온다
  const tid = await openSortie(p);
  assert.ok(tid >= 0);
  const chosen = await p.$$eval('#sGen .gchip.on', a => a.map(x => x.dataset.k));
  assert.ok(chosen.includes('guanyu'));
  const before = await p.evaluate(() => __game.W.cities[__game.W.capital].troops);
  await p.click('.mbtns button >> nth=1'); // 자동 전투
  await clickThrough(p, 6);
  const s4 = await st('guanyu');
  assert.equal(s4.code === 'back' || s4.code === 'hurt', true, '출진한 장수는 귀환 중이거나 부상');
  assert.equal(s4.sortie, false); assert.equal(s4.defend, false);
  assert.equal(s4.fat, FAT.sortie);
  const after = await p.evaluate(() => __game.W.cities[__game.W.capital].troops);
  assert.ok(after <= before, '병력이 늘어나지 않는다');
  assert.equal(await p.evaluate(k => __game.assignHeroes([k], 'sortie').ok, 'guanyu'), false, '같은 시간에 다시 출진할 수 없다');
  // 같은 시간에 출진 창을 다시 열면 그 장수는 고를 수 없게 표시된다
  await openSortie(p);
  assert.ok(await p.locator('#sGen .gchip.off[data-k="guanyu"]').count(), '출진 창에서 비활성');
  await p.click('.mbtns button >> nth=2'); // 취소
  await p.waitForTimeout(100);

  // 5. 한 시간이 지나면: 피로 회복, 직전 출진 장수는 다음 방어전에 나가지 않는다
  await p.evaluate(() => { const W = __game.W; W.t = 2; for (const k in W.injured) delete W.injured[k]; }); // 신규 군주 보호 시간 안이라 적의 공격이 없다
  p.evaluate(() => __game.endTurn()).catch(() => {});
  await clickThrough(p);
  const s5 = await st('guanyu');
  assert.equal(s5.fat, FAT.sortie - FAT.rest, '시간당 회복');
  assert.equal(s5.sortie, true, '다음 시간에는 다시 출진할 수 있다');
  assert.equal(s5.defend, false, '직전 시간에 출진한 장수는 방어전에 나가지 않는다');

  // 6. 태수로 있는 장수는 덜 회복한다
  const rest = await p.evaluate(async () => {
    const g = __game, W = g.W; W.hs.zhangfei = { fat: 40, def: 0 }; W.hs.zhaoyun = { fat: 40, def: 0 };
    g.setGov(W.cities[W.capital], 'zhangfei'); return true;
  });
  p.evaluate(() => __game.endTurn()).catch(() => {});
  await clickThrough(p);
  assert.equal((await st('zhaoyun')).fat, 40 - FAT.rest);
  assert.equal((await st('zhangfei')).fat, 40 - FAT.govRest);

  // 7. 피로 기준, 부상, 방어 참전 표시
  const s7 = await p.evaluate(() => {
    const g = __game, W = g.W, q = k => { const s = g.heroStatus(k); return [s.code, s.sortie, s.defend]; };
    W.hs.zhaoyun = { fat: g.FAT.tired, def: 0 }; const tired = q('zhaoyun');
    W.hs.zhaoyun.fat = g.FAT.max; const spent = q('zhaoyun');
    W.hs.zhaoyun = { fat: 0, def: W.t }; const guard = q('zhaoyun');
    W.hs.zhaoyun.def = 0; W.injured.zhaoyun = 2; const hurt = q('zhaoyun'); delete W.injured.zhaoyun;
    return { tired, spent, guard, hurt };
  });
  assert.deepEqual(s7, { tired: ['tired', true, true], spent: ['spent', false, true], guard: ['guard', false, false], hurt: ['hurt', false, false] });

  // 8. 보유 장수와 이름이 같은 적 장수는 다른 무장으로 바뀐다
  const lg = await p.evaluate(() => {
    const g = __game; const a = g.lordGens(1).map(x => x[0]);
    g.R.xiahoudun.owned = true; g.R.zhangliao.owned = true; const b = g.lordGens(1).map(x => x[0]);
    g.R.xiahoudun.owned = false; g.R.zhangliao.owned = false; return { a, b };
  });
  assert.deepEqual(lg.a, ['하후돈', '장료', '허저', '전위']);
  assert.equal(lg.b.length, 4);
  assert.ok(!lg.b.includes('하후돈') && !lg.b.includes('장료'), '보유한 장수 이름은 적으로 나오지 않는다');

  // 9. 방어전 직접 지휘: 귀환 직후·부상 장수는 빠지고, 참전한 장수는 그 시간 출진 불가 + 피로
  const d = await p.evaluate(async () => {
    const g = __game, W = g.W; W.hs = { zhangfei: { fat: g.FAT.tired, def: 0 } }; W.injured = { zhuge: 2 }; W.back = { guanyu: 1 }; W.used = {};
    const c = W.cities[W.capital]; c.gov = null; c.troops = 3000;
    g.defendCity(c, { o: 1, send: 1500, from: null });
    await new Promise(r => setTimeout(r, 80));
    document.querySelector('.mbtns button').click(); // 직접 지휘
    await new Promise(r => setTimeout(r, 900));
    const keys = g.B.units.filter(u => u.side === 'p').map(u => u.key);
    return { keys, st: keys.map(k => { const s = g.heroStatus(k); return s.code; }), fat: keys.map(k => W.hs[k].fat), def: keys.map(k => W.hs[k].def === W.t), n: g.DEF_PARTY };
  });
  assert.equal(d.keys.length, d.n);
  assert.equal(new Set(d.keys).size, d.n, '같은 장수가 두 번 나오지 않는다');
  assert.ok(!d.keys.includes('guanyu') && !d.keys.includes('zhuge'), '귀환 직후·부상 장수는 방어전에 나가지 않는다');
  assert.deepEqual(d.st, ['march', 'march', 'march'], '전투 중에는 출정 상태');
  assert.ok(d.keys.includes('zhangfei'));
  assert.deepEqual(d.fat, d.keys.map(k => (k === 'zhangfei' ? FAT.tired : 0) + FAT.defend));
  assert.deepEqual(d.def, [true, true, true]);

  // 10. 피로한 장수는 전투 능력치가 줄어든다
  const m = await p.evaluate(() => {
    const g = __game, r = {};
    g.B.units.filter(x => x.side === 'p').forEach(u => { r[u.key] = u.atk / (g.GENS[u.key].atk * g.lvMul(u.key) * g.growOf(u.key, 'atk')); /* 성장 rev1: 레벨·능력치 배율을 뺀 값 */ });
    return r;
  });
  for (const k of d.keys) assert.ok(Math.abs(m[k] - (k === 'zhangfei' ? FAT.mul : 1)) < 1e-6, k + ' 능력치 배율');

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('hero-status test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
