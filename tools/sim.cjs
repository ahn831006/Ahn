#!/usr/bin/env node
// rev5: 본편 일기토 비교 묶음(duel) 추가. 다른 묶음은 일기토를 끄고 잰다
// rev4: 특성 비교 묶음(traits) 추가
// rev3: 성장 비교 묶음(growth) 추가, 규칙 설정을 판마다 다시 적용, 장수 레벨을 판마다 되돌림
//       (rev2 까지는 시뮬레이션 전투의 경험치로 장수 레벨이 계속 올라, 뒤에 돌린 묶음일수록 아군이 강했다)
// rev2: 밸런스 시뮬레이션. (rev2: 비교 묶음 선택, 어려운 방어전, 붕괴·대장 격파 열 추가)
// rev1: 밸런스 시뮬레이션. 양쪽을 모두 AI 로 돌려 전투를 여러 번 끝까지 진행하고 결과를 표로 낸다.
// 사용: node tools/sim.cjs [판 수=20] [시나리오 이름 일부 또는 -] [비교 묶음=morale | chain | growth | traits | duel]
//  - 같은 판 번호는 같은 난수 씨앗으로 시작한다. 규칙을 켜고 끈 두 묶음을 같은 씨앗으로 비교한다.
//  - 결과는 표준 출력에 마크다운 표로 나온다. 실제 플레이어가 아니라 AI 끼리의 결과라는 한계가 있다.
const { chromium } = require('playwright');
const path = require('path');
const { pathToFileURL } = require('url');
const { spawnSync } = require('child_process');
const root = path.resolve(__dirname, '..');
const N = +process.argv[2] || 20;
const only = process.argv[3] === '-' ? '' : process.argv[3];
const setName = process.argv[4] || 'morale';

// 시나리오: 아군 장수(키, 병력)와 적 부대 수·병력, 전투 종류
const SCENARIOS = [
  { name: '공성 5장수 3000 vs 수비 2700 성벽1', kind: 'siege', heroes: ['guanyu', 'zhangfei', 'zhaoyun', 'zhuge', 'huatuo'], per: 600, enemy: [900, 900, 900], wall: 1 },
  { name: '공성 5장수 4000 vs 수비 4000 성벽2', kind: 'siege', heroes: ['guanyu', 'zhangfei', 'zhaoyun', 'zhuge', 'huatuo'], per: 800, enemy: [1000, 1000, 1000, 1000], wall: 2 },
  { name: '방어 3장수 3000 vs 공격 4400', kind: 'defense', heroes: ['guanyu', 'zhangfei', 'zhaoyun'], per: 1000, enemy: [1100, 1100, 1100, 1100], wall: 1 },
  { name: '방어 3장수 2400 vs 공격 7500', kind: 'defense', heroes: ['guanyu', 'zhangfei', 'zhaoyun'], per: 800, enemy: [1500, 1500, 1500, 1500, 1500], wall: 1 },
];
// 비교할 규칙 설정. 각 항목의 apply 가 페이지 안에서 실행된다.
const SETS = {
  chain: [
    { name: '연쇄 끔', apply: 'g.CHAIN.on=false' },
    { name: '연쇄 켬', apply: 'g.CHAIN.on=true' },
  ],
  morale: [
    { name: '사기 끔', apply: 'g.MORALE.on=false' },
    { name: '사기 켬', apply: 'g.MORALE.on=true' },
  ],
};
// 성장: 아군 장수 전원의 레벨을 맞추고 능력치를 자동 배분한 상태로 비교한다 (판마다 다시 맞춘다)
const lvSet = (lv, auto) => `for(const k in g.R){const r=g.R[k];r.lv=${lv};r.exp=0;for(const s of g.STAT_KEYS)r.pts[s]=0;r.free=(${lv}-1)*g.GROW.perLv;${auto ? 'g.autoAlloc(k);' : ''}}`;
SETS.growth = [
  { name: 'Lv1', apply: lvSet(1, true) },
  { name: 'Lv5 미배분', apply: lvSet(5, false) },
  { name: 'Lv5 자동 배분', apply: lvSet(5, true) },
  { name: 'Lv30 자동 배분', apply: lvSet(30, true) },
  { name: 'Lv60 자동 배분', apply: lvSet(60, true) },
  { name: 'Lv100 자동 배분', apply: lvSet(100, true) },
];
// 특성: 능력치는 Lv30 자동 배분으로 고정하고 특성 10개의 구성만 바꾼다 (특성만의 효과를 보려는 인위적 설정)
const trSet = list => lvSet(30, true) + `for(const k in g.R)g.R[k].traits=${JSON.stringify(list)}.filter(t=>!g.TRAITS[t].ok||g.TRAITS[t].ok(k));`;
SETS.traits = [
  { name: '특성 없음', apply: trSet([]) },
  { name: '넓게 10개', apply: trSet(['van', 'chase', 'sur', 'flank', 'combo', 'wall', 'last', 'guard', 'disc', 'medit']) },
  { name: '공격 3개 깊게', apply: trSet(['van', 'van', 'van', 'chase', 'chase', 'chase', 'flank', 'flank', 'flank', 'sur']) },
  { name: '방어 3개 깊게', apply: trSet(['wall', 'wall', 'wall', 'last', 'last', 'last', 'disc', 'disc', 'disc', 'terrain']) },
];
// 본편 일기토(rev5): 발생 확률·횟수 상한·사기 상승량을 바꿔 비교한다. 일기토는 양쪽 모두 규칙이 대신 수를 고른다
const duelSet = (on, chance, per, self, all) => `Object.assign(g.DUEL_CFG,{on:${on},chance:${chance},perBattle:${per},morSelf:${self},morAll:${all}})`;
SETS.duel = [
  { name: '일기토 끔', apply: duelSet(false, .35, 1, 12, 10) },
  { name: '초안: 35% · 1회 · +12/+10', apply: duelSet(true, .35, 1, 12, 10) },
  { name: '100% · 1회 · +12/+10', apply: duelSet(true, 1, 1, 12, 10) },
  { name: '100% · 3회 · +12/+10', apply: duelSet(true, 1, 3, 12, 10) },
  { name: '100% · 1회 · +6/+6 (고양 구간에 못 미침)', apply: duelSet(true, 1, 1, 6, 6) },
];
const VARIANTS = SETS[setName];
if (!VARIANTS) { console.error('비교 묶음은 ' + Object.keys(SETS).join(', ') + ' 중 하나'); process.exit(1); }

(async () => {
  const b = spawnSync(process.execPath, [path.join(root, 'tools', 'build.cjs')], { encoding: 'utf8' });
  if (b.status !== 0) { process.stderr.write(b.stdout + b.stderr); process.exit(1); }
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: 844, height: 390 }, reducedMotion: 'reduce' });
  const page = await ctx.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto(pathToFileURL(path.join(root, 'game', 'index.html')).href);
  await page.evaluate(() => localStorage.clear());
  await page.reload();
  await page.waitForTimeout(400);
  await page.click('#goBtn');
  await page.waitForTimeout(300);

  const rows = [];
  const t0 = Date.now();
  for (const sc of SCENARIOS.filter(s => !only || s.name.includes(only))) {
    for (const v of VARIANTS) {
      const res = await page.evaluate(async ({ sc, v, N }) => {
        const g = __game; const out = [];
        const keep = localStorage.getItem('cheonha.v1');
        const R0 = JSON.stringify(g.R);
        const restore = () => { const r0 = JSON.parse(R0); for (const k in r0) Object.assign(g.R[k], r0[k]); };
        for (let i = 0; i < N; i++) {
          restore(); // rev3: 전투 경험치로 오른 레벨을 판마다 되돌린다
          g.DUEL_CFG.on = false; // rev5: 일기토 비교 묶음이 아니면 일기토를 끄고 잰다(예전 표와 같은 조건)
          new Function('g', v.apply)(g); // rev3: 판마다 다시 맞춘다 (전투 경험치로 레벨이 변하지 않게)
          g.SIM.seed = 1000 + i * 7919;
          g.simSeed(g.SIM.seed); // rev2: 적 부대 생성도 같은 씨앗에서 시작
          const eUnits = sc.enemy.map((t, j) => g.enemyGen([['수비장', '수'], ['부장', '부'], ['궁병장', '궁']][j % 3], t, -1, false));
          out.push(await g.autoBattle({ kind: sc.kind, title: 'sim', pUnits: sc.heroes.map(k => ({ key: k, troops: sc.per })), eUnits, wall: sc.wall, wallDmg: 0, maxRound: sc.kind === 'defense' ? 15 : 20, size: 'm', forts: { tower: 0, bastion: 0 } }));
        }
        g.SIM.seed = 0;
        restore();
        if (keep) localStorage.setItem('cheonha.v1', keep);
        return out;
      }, { sc, v, N });
      const avg = f => res.reduce((a, r) => a + f(r), 0) / res.length;
      rows.push({ duN: avg(r => r.duel.n), duW: avg(r => r.duel.win), duL: avg(r => r.duel.lose), sc: sc.name, v: v.name, win: avg(r => (r.win ? 1 : 0)), rounds: avg(r => r.rounds), pLeft: avg(r => r.pLeft), eLeft: avg(r => r.eLeft), chainP: avg(r => r.chain.p), chainE: avg(r => r.chain.e), surP: avg(r => r.surprise.p), surE: avg(r => r.surprise.e), routP: avg(r => r.rout.p), routE: avg(r => r.rout.e), ldP: avg(r => r.leader.p), ldE: avg(r => r.leader.e) });
    }
  }
  await browser.close();
  const pct = x => (x * 100).toFixed(0) + '%';
  console.log(`판 수 ${N} · 소요 ${((Date.now() - t0) / 1000).toFixed(0)}초 · 페이지 오류 ${errors.length}건`);
  console.log('| 시나리오 | 규칙 | 아군 승률 | 평균 라운드 | 아군 잔여 병력 | 적 잔여 병력 | 연쇄(아군/적) | 기습(아군/적) | 붕괴(아군/적) | 대장 격파(아군/적) | 일기토(판당 횟수 · 승/패) |');
  console.log('|---|---|---|---|---|---|---|---|---|---|---|');
  for (const r of rows) console.log(`| ${r.sc} | ${r.v} | ${pct(r.win)} | ${r.rounds.toFixed(1)} | ${pct(r.pLeft)} | ${pct(r.eLeft)} | ${r.chainP.toFixed(1)} / ${r.chainE.toFixed(1)} | ${r.surP.toFixed(1)} / ${r.surE.toFixed(1)} | ${r.routP.toFixed(1)} / ${r.routE.toFixed(1)} | ${r.ldP.toFixed(1)} / ${r.ldE.toFixed(1)} | ${r.duN.toFixed(2)} · ${r.duW.toFixed(2)} / ${r.duL.toFixed(2)} |`);
  if (errors.length) { console.log(errors.slice(0, 5).join('\n')); process.exit(1); }
})().catch(e => { console.error(e); process.exit(1); });
