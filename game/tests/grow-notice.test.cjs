// rev1: 성장 화면의 저장 안내 (GPT 교차 검증). 가로 844×390, 세로 390×844 에서
//  저장 확인 안내와 [저장 다시 시도]가 스크롤 위치와 상관없이 보이고, 자동 저장으로 복구되면 열린 창이 갱신된다.
// 실행: node tools/test.cjs grow-notice
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;

(async () => {
  const browser = await chromium.launch();
  const errors = [];
  for (const [w, h] of [[844, 390], [390, 844]]) {
    const p = await browser.newPage({ viewport: { width: w, height: h } });
    p.on('pageerror', e => errors.push(e.message));
    await p.goto(PAGE); await p.evaluate(() => localStorage.clear()); await p.reload(); await p.waitForTimeout(400);
    await p.click('#goBtn'); await p.waitForTimeout(400);
    await p.evaluate(() => { const g = __game, R = g.R.guanyu; g.heroTx(() => { R.lv = 30; R.free = 87; g.STATS.rerollTix = 2; return true; }); });
    await p.evaluate(() => [...document.querySelectorAll('button')].find(x => /장수/.test(x.textContent) && x.offsetParent).click());
    await p.waitForTimeout(150); await p.click('[data-grow="guanyu"]'); await p.waitForTimeout(100);
    // 화면 안, 창 안에 온전히 보이는가
    const seen = sel => p.evaluate(sel => { const e = document.querySelector(sel); if (!e) return false; const r = e.getBoundingClientRect(), m = document.querySelector('#mbox').getBoundingClientRect(); return r.height > 0 && r.top >= m.top - 1 && r.bottom <= Math.min(m.bottom, innerHeight) + 1 && r.top >= 0; }, sel);
    await p.evaluate(() => { const real = Storage.prototype.setItem; window.__real = real; let n = 0; Storage.prototype.setItem = function (k, v) { if (++n >= 2) throw new Error('quota'); return real.call(this, k, v); }; });
    // 다시 뽑기 버튼은 창 아래쪽에 있다. 거기까지 내려가서 누른다
    const scrolled = await p.evaluate(() => { const x = document.querySelector('#gReroll'); x.scrollIntoView(); const t = document.querySelector('#mbox').scrollTop; x.click(); return t; });
    await p.waitForTimeout(150);
    assert.ok(scrolled > 0, `${w}x${h}: 버튼이 스크롤 아래에 있었다`);
    assert.ok(await seen('.gmsg'), `${w}x${h}: 저장 안내가 보인다`); assert.ok(await seen('#gRetry'), `${w}x${h}: [저장 다시 시도]가 보인다`);
    await p.evaluate(() => { document.querySelector('#mbox').scrollTop = 9999; }); await p.waitForTimeout(50);
    assert.ok(await seen('.gmsg') && await seen('#gRetry'), `${w}x${h}: 아래로 내려도 안내와 버튼이 고정되어 보인다`);
    // 저장 실패(되돌림 성공) 안내도 같은 자리에 보인다는 것은 같은 틀(.gmsg)을 쓰므로 여기서 함께 확인된다
    // 자동 저장으로 복구되면 열린 창의 잠금이 풀리고 안내가 바뀐다
    await p.evaluate(() => { Storage.prototype.setItem = window.__real; __game.resolveHeroHold(); }); await p.waitForTimeout(100);
    const r = await p.evaluate(() => ({ hold: __game.heroHold, open: !document.querySelector('#gReroll').disabled, retry: !!document.querySelector('#gRetry'), msg: document.querySelector('.gmsg').textContent, tix: __game.STATS.rerollTix }));
    assert.deepEqual([r.hold, r.open, r.retry, r.tix], [false, true, false, 1], `${w}x${h}: 자동 복구 뒤 창이 갱신된다`); assert.match(r.msg, /저장되었습니다/);
    await p.close();
  }
  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('grow-notice test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
