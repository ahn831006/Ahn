// rev1: 전투 화면 2차 개선 검증.
//  1 떠오르는 글자가 서로 겹치지 않고, 대장이 쓰러지면 '퇴각' 대신 '대장 격파!' 하나만 뜬다
//  2 붙어 선 부대는 대열을 모으고, 병사는 자기 칸 안에 선다
//  3 방향별(4방향) 그림을 등록하면 바라보는 쪽에 맞는 그림과 동작 칸을 쓴다
//  4 격자선은 평소에 옅고 부대를 고르면 또렷해진다   5 화면 밖의 칸은 그리지 않는다
//  6 효과음: 종류별 켜기/끄기, 설정 저장, 숨은 적이 맞아도 타격음이 나지 않는다
// 실행: node tools/test.cjs battle-stage2
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');
const URL_ = pathToFileURL(path.resolve(__dirname, '../index.html')).href;

async function start(p) {
  await p.evaluate(() => {
    const g = __game; g.SIM.seed = 4242; g.simSeed(4242);
    const eUnits = [['수비장', '수'], ['부장', '부'], ['궁병장', '궁']].map((n, i) => g.enemyGen(n, 3000 + i * 200, 1, false));
    void g.runBattle({ kind: 'siege', title: '시험 공성', pUnits: ['guanyu', 'zhangfei', 'zhaoyun', 'zhuge', 'huatuo'].map(k => ({ key: k, troops: 1500 })), eUnits, wall: 1, wallDmg: 0, maxRound: 20, size: 'm', forts: { tower: 0, bastion: 0 } });
    const B = g.B, put = (u, x, y) => { u.x = u.fx = x; u.y = u.fy = y; };
    const P = k => B.units.find(u => u.key === k), E = B.units.filter(u => u.side === 'e');
    for (let y = 9; y < 21; y++) for (let x = 9; x < 21; x++) if (['forest', 'hill'].includes(B.m[y][x].t)) Object.assign(B.m[y][x], { t: 'plain', h: 0 });
    put(P('guanyu'), 16, 17); put(P('zhangfei'), 17, 17); put(P('zhaoyun'), 19, 19); put(P('zhuge'), 17, 19); put(P('huatuo'), 16, 19);
    put(E[0], 17, 16); put(E[1], 16, 16); put(E[2], 12, 10); E.forEach(e => { e.guard = false; e.fdx = 0; e.fdy = 1; });
    B.units.filter(u => u.side === 'p').forEach(u => { u.mp = 100; u.fdx = 0; u.fdy = -1; });
    B.phase = 'p'; g.computeVision(); g.markHidden('p'); g.centerOn(17, 16);
  });
  await p.waitForFunction(() => __game.visibleLabels.length > 0);
}
const frames = (p, n = 4) => p.evaluate(n => new Promise(r => { const f = () => --n ? requestAnimationFrame(f) : r(); requestAnimationFrame(f); }), n);

(async () => {
  const browser = await chromium.launch();
  try {
    const p = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true });
    p.setDefaultTimeout(9000);
    const errors = []; p.on('pageerror', e => errors.push(e.message));
    await p.goto(URL_); await p.evaluate(() => localStorage.removeItem('cheonha.sound.v1')); await p.reload(); await p.click('#goBtn');

    // 1 글자 겹침
    await start(p);
    const txt = await p.evaluate(async () => {
      const g = __game, B = g.B, a = B.units.find(u => u.key === 'zhangfei'), d = B.units.filter(u => u.side === 'e')[0]; d.troops = 1;
      let worst = 0, both = false; const seen = new Set();
      const watch = setInterval(() => { const T = g.stage.textBoxes; T.forEach(t => seen.add(t.txt.replace(/[-+\d,]+/g, '#')));
        both = both || (T.some(t => t.txt === '퇴각') && T.some(t => t.txt === '대장 격파!'));
        for (let i = 0; i < T.length; i++) for (let j = i + 1; j < T.length; j++) { const A = T[i], C = T[j], ox = Math.min(A.x + A.w, C.x + C.w) - Math.max(A.x, C.x), oy = Math.min(A.y + A.h, C.y + C.h) - Math.max(A.y, C.y); if (ox > 0 && oy > 0) worst = Math.max(worst, Math.min(ox, oy)); } }, 8);
      await g.doAttack(a, { u: d, x: d.x, y: d.y }); await new Promise(r => setTimeout(r, 500)); clearInterval(watch);
      return { worst, both, seen: [...seen], dead: d.dead };
    });
    assert.ok(txt.dead && txt.seen.includes('대장 격파!') && txt.seen.includes('사기 #'), '대장 격파와 사기 글자가 떴다: ' + txt.seen.join(' / '));
    assert.equal(txt.both, false, "'퇴각'과 '대장 격파!'가 함께 떴다");
    assert.ok(txt.worst <= 2.5, `글자 상자가 ${txt.worst.toFixed(1)}px 겹쳤다`);
    console.log('passed 1 texts do not overlap', txt.seen.length + ' kinds');

    // 2 붙어 선 부대의 대열
    await start(p); await p.waitForTimeout(700);
    const rig = await p.evaluate(() => { const g = __game, P = k => g.rigInfo(g.B.units.find(u => u.key === k)); return { mid: P('guanyu'), solo: P('zhaoyun'), far: g.rigInfo(g.B.units.filter(u => u.side === 'e')[0]) }; });
    assert.ok(rig.mid.crowd >= 2 && rig.mid.sq < .86, `붙어 선 부대는 대열을 모은다: ${JSON.stringify(rig.mid)}`);
    assert.ok(rig.solo.crowd === 0 && rig.solo.sq > .97, '떨어져 선 부대는 그대로');
    for (const r of [rig.mid, rig.solo, rig.far]) assert.ok(r.spread <= .9, `병사가 자기 칸 안에 선다 (${r.spread.toFixed(2)})`);
    console.log('passed 2 crowded formations', rig.mid.sq.toFixed(2), rig.mid.spread.toFixed(2));

    // 3 방향별 그림 연결
    const dirs = await p.evaluate(async () => {
      const g = __game, u = g.B.units.find(u => u.key === 'guanyu'), raf = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
      const mk = col => { const c = document.createElement('canvas'); c.width = 6 * 64; c.height = 2 * 64; const x = c.getContext('2d'); for (let i = 0; i < 12; i++) { x.fillStyle = col; x.fillRect(i % 6 * 64 + 20, Math.floor(i / 6) * 64 + 8, 24, 50); } return c; };
      // 실제 시트와 두 방향을 먼저 확인한다. 앞모습이 없는 방향과 다른 장수는 기존 그림을 유지한다.
      const check = async (fx,fy) => { u.fdx=fx; u.fdy=fy; await raf(); return g.rigInfo(u).art; };
      const before = [await check(0,-1),await check(-1,0),await check(1,0),await check(0,1)];
      const other = g.rigInfo(g.B.units.find(o=>o.key==='zhangfei')).art.dir;
      g.setDirSheet('hero', 'guanyu', 'se', mk('#f00')); g.setDirSheet('hero', 'guanyu', 'ne', mk('#00f')); g.setDirSheet('sol', 'cav', 'se', mk('#3fa34d'));
      const out = [];
      for (const [fx, fy] of [[0, -1], [-1, 0], [1, 0], [0, 1]]) { u.fdx = fx; u.fdy = fy; await raf(); const a = g.rigInfo(u).art; out.push([a.dir, a.flip, a.anim, a.cell <= 1]); }
      u.fdx = 0; u.fdy = -1; const d = g.B.units.filter(o => o.side === 'e')[1]; const anims = new Set(), cells = new Set();
      const watch = setInterval(() => { const a = g.rigInfo(u).art; if (a) { anims.add(a.anim); cells.add(a.cell); } }, 8);
      await g.doAttack(u, { u: d, x: d.x, y: d.y }); clearInterval(watch);
      return { before: before.map(a=>[a.dir,a.flip]), other, out, anims: [...anims], atkCells: [...cells].filter(c => c >= 6 && c <= 8).length, dirOf: [g.dirOf(0, -1), g.dirOf(0, 1)] };
    });
    assert.deepEqual(dirs.before, [['ne',false],['ne',true],['side',true],['side',false]], '관우의 위쪽 두 방향과 앞모습 대체 그림');
    assert.equal(dirs.other,'side','전용 시트가 없는 장수는 임시 그림');
    assert.deepEqual(dirs.out, [['ne', false, 'idle', true], ['ne', true, 'idle', true], ['se', false, 'idle', true], ['se', true, 'idle', true]], '바라보는 쪽 → 그림 방향과 뒤집기');
    assert.ok(dirs.anims.includes('attack') && dirs.atkCells >= 1 && dirs.anims.includes('idle'), '공격할 때 공격 칸을 쓴다: ' + dirs.anims.join(','));
    assert.deepEqual(dirs.dirOf, [{ d: 'ne', flip: false }, { d: 'se', flip: true }]);
    console.log('passed 3 four-direction sheets');

    // 4 격자선, 5 화면 밖 칸
    await start(p); await p.waitForTimeout(900);
    const g0 = await p.evaluate(() => ({ grid: __game.stage.grid, drawn: __game.stage.drawn, q: __game.stage.q }));
    await p.evaluate(() => { const g = __game; g.selectUnit(g.B.units.find(u => u.key === 'zhaoyun')); }); await p.waitForTimeout(900);
    const g1 = await p.evaluate(() => __game.stage.grid);
    assert.ok(g0.grid < .06 && g1 > .2, `격자선 세기: 평소 ${g0.grid.toFixed(3)} → 선택 ${g1.toFixed(3)}`);
    assert.ok(g0.drawn.tiles + g0.drawn.fog < g0.drawn.all * .8 && g0.drawn.tiles > 20, `기본 배율에서는 일부만 그린다: ${JSON.stringify(g0.drawn)}`);
    await p.evaluate(() => { const g = __game; Object.assign(g.camB, { x: 0, y: 340, z: .45 }); }); await frames(p);
    const all = await p.evaluate(() => __game.stage.drawn);
    assert.ok(all.tiles + all.fog >= all.all * .8 && all.tiles + all.fog > g0.drawn.tiles + g0.drawn.fog, `화면을 물리면 보이는 만큼 더 그린다: ${JSON.stringify(all)}`);
    assert.equal(g0.q, 0, '처음에는 품질을 낮추지 않는다');
    console.log('passed 4-5 grid and culling', JSON.stringify(g0.drawn));

    // 6 효과음
    await start(p);
    assert.deepEqual(await p.evaluate(() => { const s = __game.sound; return [s.on, s.move, s.hit, s.skill]; }), [true, true, true, true], '기본은 모두 켬');
    const tapTile = (x, y) => p.evaluate(([x, y]) => { const g = __game, c = g.camB, [wx, wy] = g.iso(x, y, g.B.m[y][x].h); g.battleTap((wx - c.x) * c.z + innerWidth / 2, (wy - c.y) * c.z + innerHeight / 2); }, [x, y]);
    const ride = async (x, y) => { await p.evaluate(() => { const g = __game, u = g.B.units.find(u => u.key === 'zhaoyun'); u.acted = false; u.moved = false; g.soundLog(true); g.selectUnit(u); }); await tapTile(x, y); await p.waitForFunction(() => __game.B.state === 'act'); const log = await p.evaluate(() => __game.soundPlayed); await p.click('#aC'); return log; };
    const s1 = await ride(19, 16);
    assert.ok(s1.filter(n => n === 'hoof').length >= 2, '기병이 달리면 말발굽 소리: ' + s1.join(','));
    const s2 = await p.evaluate(async () => { const g = __game, B = g.B, a = B.units.find(u => u.key === 'zhangfei'), d = B.units.filter(u => u.side === 'e')[0]; g.soundLog(true); await g.doAttack(a, { u: d, x: d.x, y: d.y }); return g.soundPlayed; });
    assert.ok(s2.includes('slash') && s2.includes('hit'), '공격하면 베는 소리와 타격음: ' + s2.join(','));
    await p.evaluate(() => __game.setSound({ move: false }));
    assert.equal((await ride(19, 16)).filter(n => n === 'hoof').length, 0, '이동 소리를 끄면 말발굽이 나지 않는다');
    // 숨은 적(숲)이 화공에 맞아도 타격음은 나지 않는다
    await p.evaluate(() => { const g = __game, B = g.B, E = B.units.filter(u => u.side === 'e'); E[1].x = E[1].fx = 16; E[1].y = E[1].fy = 14; Object.assign(B.m[14][16], { t: 'forest', h: 0 }); E[0].x = E[0].fx = 9; g.computeVision(); });
    await frames(p);
    const s3 = await p.evaluate(async () => { const g = __game, B = g.B, e = B.units.filter(u => u.side === 'e')[1], seen = g.visibleLabels.some(l => l.id === e.id), t0 = e.troops; g.soundLog(true); await g.doSkill(B.units.find(u => u.key === 'zhuge'), 16, 14); return { seen, hit: t0 - e.troops, log: g.soundPlayed }; });
    assert.ok(!s3.seen && s3.hit > 0 && s3.log.includes('fire'), '화공은 들린다: ' + s3.log.join(','));
    assert.ok(!s3.log.includes('hit') && !s3.log.includes('fall'), '숨은 적의 타격음이 났다: ' + s3.log.join(','));
    // 설정 창과 저장
    await p.click('#bSnd'); assert.equal(await p.locator('#sndBox input').count(), 4, '전체 + 종류 3개');
    await p.locator('#sndBox input[data-snd="on"]').uncheck(); await p.locator('#mbox .mbtns button').click();
    assert.deepEqual(await p.evaluate(() => [__game.sound.on, __game.sound.move, document.querySelector('#bSnd').classList.contains('off')]), [false, false, true]);
    const s4 = await p.evaluate(async () => { const g = __game, B = g.B, a = B.units.find(u => u.key === 'guanyu'), d = B.units.filter(u => u.side === 'e')[1]; d.x = d.fx = 16; d.y = d.fy = 16; g.soundLog(true); await g.doAttack(a, { u: d, x: 16, y: 16 }); return g.soundPlayed.length; });
    assert.equal(s4, 0, '전체를 끄면 아무 소리도 나지 않는다');
    await p.reload(); assert.deepEqual(await p.evaluate(() => [__game.sound.on, __game.sound.move, __game.sound.hit]), [false, false, true], '설정이 기기에 남는다');
    await p.evaluate(() => localStorage.removeItem('cheonha.sound.v1'));
    console.log('passed 6 sound switches');
    assert.deepEqual(errors, [], '페이지 오류');
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exitCode = 1; });
