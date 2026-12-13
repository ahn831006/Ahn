// rev1: 장수 30명 구조, 유비·장각 처리, 예전 저장 호환을 확인한다.
// 실행: node game/tests/hero-data.test.cjs  (Playwright와 Chromium 필요)
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const { pathToFileURL } = require('node:url');

const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;
const OLD = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures/save-duel-94582f6.json'), 'utf8'));

(async () => {
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 720 } });
  const errors = [];
  const open = async () => {
    const p = await ctx.newPage();
    p.on('pageerror', e => errors.push(e.message));
    await p.goto(PAGE);
    return p;
  };

  // 1. 새로 시작: 30명, 국가별 8·8·8·6, 필수 필드
  let p = await open();
  await p.evaluate(() => localStorage.clear());
  await p.reload();
  await p.waitForTimeout(400);
  const info = await p.evaluate(() => {
    const g = __game;
    return {
      order: g.ORDER,
      per: Object.fromEntries(Object.entries(g.HERO_KEYS).map(([n, a]) => [n, a.length])),
      bad: g.ORDER.filter(k => {
        const h = g.GENS[k];
        return !(h && h.name && h.h && h.cls && h.sk && h.sk.name && g.NATIONS[h.nation] && h.recruit && Array.isArray(h.bonds) && Array.isArray(h.skills) && 'passive' in h);
      }),
      names: g.ORDER.map(k => g.GENS[k].name),
      owned: g.ORDER.filter(k => g.R[k].owned),
      guanyu: g.GENS.guanyu,
      liubeiSame: g.GENS.liubei.officer === g.OFFICERS.liubei,
    };
  });
  assert.equal(info.order.length, 30, '장수는 30명');
  assert.equal(new Set(info.order).size, 30, '키 중복 없음');
  assert.equal(new Set(info.names).size, 30, '이름 중복 없음');
  assert.deepEqual(info.per, { shu: 8, wei: 8, wu: 8, qun: 6 });
  assert.deepEqual(info.bad, [], '모든 장수에 필수 필드가 있어야 한다');
  assert.deepEqual(info.owned.sort(), ['guanyu', 'huatuo', 'liubei', 'zhangfei', 'zhaoyun', 'zhuge']);
  assert.equal(info.guanyu.atk, 96, '기존 장수 능력치는 그대로');
  assert.equal(info.guanyu.draft, false);
  assert.ok(info.liubeiSame, '유비의 문관 정의와 전투 장수 정의가 같은 것을 가리킨다');

  // 2. 유비는 태수 후보에 한 번만 나온다
  await p.click('#goBtn');
  await p.waitForTimeout(300);
  await p.click('#gSet');
  await p.waitForTimeout(200);
  assert.equal(await p.locator('.cand[data-g="liubei"]').count(), 1, '유비 후보는 한 줄');
  await p.click('.cand[data-g="liubei"]');
  await p.waitForTimeout(200);
  const gov = await p.evaluate(() => {
    const g = __game, c = g.W.cities[g.W.capital];
    const on = g.govActive(c); g.W.used.liubei = 1; const away = g.govActive(c); delete g.W.used.liubei;
    return { gov: c.gov, policy: c.policy, on, away };
  });
  assert.deepEqual(gov, { gov: 'liubei', policy: 'calm', on: true, away: false }, '유비가 출진하면 태수 효과가 멈춘다');

  // 3. 장각 토벌전에서는 보유한 장각을 고를 수 없고, 다른 전투에서는 고를 수 있다
  const res = await p.evaluate(async () => {
    const g = __game, W = g.W; g.R.zhangjiao.owned = true;
    const out = {};
    for (const owner of [9, -1]) {
      // 수도와 도로로 이어진 성을 찾는다: 출진 창이 열리는 성이 이웃이다
      for (const c of W.cities) {
        if (c.owner === 0) continue;
        const keep = c.owner; c.owner = owner;
        g.sortie(c.id);
        await new Promise(r => setTimeout(r, 50));
        const m = document.querySelector('#modal');
        if (!m.hidden && document.querySelector('#sGen')) {
          out[owner] = !!document.querySelector('#sGen [data-k="zhangjiao"]');
          [...document.querySelectorAll('.mbtns button')].pop().click();
          await new Promise(r => setTimeout(r, 50));
          c.owner = keep; break;
        }
        c.owner = keep;
      }
    }
    g.R.zhangjiao.owned = false;
    return out;
  });
  assert.deepEqual(res, { 9: false, '-1': true }, '장각은 장각 토벌전에만 빠진다');
  await p.close();

  // 4. 예전(장수 7명) 저장: 영구 성장 유지, 시즌 이어하기 가능
  p = await open();
  await p.evaluate(o => { localStorage.clear(); localStorage.setItem('cheonha.v1', o.roster); localStorage.setItem('cheonha.campaign.v1', o.campaign); }, OLD);
  await p.reload();
  await p.waitForTimeout(400);
  const old = JSON.parse(OLD.campaign);
  let r = await p.evaluate(() => ({ g: __game.R.guanyu, lubu: __game.R.lubu.owned, n: Object.keys(__game.R).length, liubei: __game.R.liubei, resume: !document.querySelector('#resumeBtn').hidden }));
  assert.deepEqual({ lv: r.g.lv, exp: r.g.exp, owned: r.g.owned }, { lv: 9, exp: 77, owned: true }, '관우 레벨과 경험치 유지'); /* 성장 rev1: 능력치 칸이 더해져 세 값만 비교 */
  assert.ok(r.lubu, '영입한 여포 유지');
  assert.equal(r.n, 30);
  assert.deepEqual({ lv: r.liubei.lv, exp: r.liubei.exp, owned: r.liubei.owned, free: r.liubei.free }, { lv: 3, exp: 0, owned: true, free: 6 }); /* 성장 rev1: 시작 레벨만큼 자유 능력치 */
  assert.ok(r.resume, '예전 시즌 저장으로 이어하기 버튼이 보여야 한다');
  await p.click('#resumeBtn');
  await p.waitForTimeout(400);
  r = await p.evaluate(() => { const g = __game, W = g.W; return { t: W.t, n: Object.keys(g.R).length, gov: W.cities[W.capital].gov, active: g.govActive(W.cities[W.capital]), lv: g.R.guanyu.lv, mine: W.cities.filter(c => c.owner === 0).length }; });
  assert.equal(r.t, old.W.t, '저장한 시간에서 이어진다');
  assert.equal(r.n, 30, '이어한 뒤에도 장수 30명');
  assert.equal(r.gov, 'liubei', '예전 저장의 유비 태수 유지');
  assert.ok(r.active, '유비 태수 효과 유지');
  assert.equal(r.lv, 9);
  assert.equal(r.mine, old.W.cities.filter(c => c.owner === 0).length);
  // 이어한 뒤 한 시간을 넘겨도 오류가 없어야 한다
  p.evaluate(() => __game.endTurn()).catch(() => {});
  for (let k = 0; k < 12; k++) {
    await p.waitForTimeout(150);
    if (!(await p.$eval('#modal', m => !m.hidden))) continue;
    const btns = await p.$$('.mbtns button');
    const labels = await Promise.all(btns.map(b => b.textContent()));
    const i = labels.findIndex(l => l.includes('나중에') || l.includes('자동'));
    await btns[i >= 0 ? i : 0].click();
  }
  assert.equal(await p.evaluate(() => __game.W.t), old.W.t + 1);

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('hero-data test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
