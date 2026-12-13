#!/usr/bin/env node
// rev1: 장수 모집(뽑기) 확률 시뮬레이션. 설계 검토용이며 게임 코드와 연결되어 있지 않다.
// 사용: node tools/gacha-sim.cjs [표본 수=1000000] [씨앗=20261214]
// 가정(모두 GPT 추천안 또는 Claude 제안. 저장소 주인 확정 전):
//  - 능력치 4칸을 따로 추첨. 한 칸이 +10%(S)일 확률 pS = 10%
//  - 나머지 90%의 분포: U(균등, -10~+9 각 4.5%) / T(0 근처가 잦은 삼각형)
//  - 무료 재설정: 칸마다 1회. 최고값이 아닌 칸은 모두 굴리고, 더 높으면 적용
//  - 재설정권: 원하는 S 개수가 될 때까지 최고값이 아닌 칸을 굴린다
const N = +process.argv[2] || 1000000;
let seed = (+process.argv[3] || 20261214) >>> 0;
const rnd = () => { seed ^= seed << 13; seed >>>= 0; seed ^= seed >>> 17; seed ^= seed << 5; seed >>>= 0; return seed / 4294967296; };
const pS = 0.10;
const TRI = (() => { const w = []; let s = 0; for (let v = -10; v <= 9; v++) { const x = 10.5 - Math.abs(v + 0.5); w.push(x); s += x; } return w.map(x => x / s); })(); // -10..+9, 0 근처가 잦다
const rollU = () => (rnd() < pS ? 10 : -10 + Math.floor(rnd() * 20));
const rollT = () => { if (rnd() < pS) return 10; let r = rnd(), i = 0; while (r > TRI[i] && i < 19) { r -= TRI[i]; i++; } return -10 + i; };
const grade = c => { const n = c.filter(v => v === 10).length; return n ? 'S'.repeat(n) : (c.reduce((a, b) => a + b, 0) >= 0 ? 'A' : 'B'); };
const pct = (x, d = 2) => (x * 100).toFixed(d) + '%';
const ORDER = ['B', 'A', 'S', 'SS', 'SSS', 'SSSS'];

function run(name, roll) {
  const first = {}, afterFree = {}; let sumFirst = 0, sumFree = 0, negFirst = 0;
  const tick = { 1: [], 2: [], 3: [], 4: [] };
  for (let i = 0; i < N; i++) {
    const c = [roll(), roll(), roll(), roll()];
    first[grade(c)] = (first[grade(c)] || 0) + 1; sumFirst += (c[0] + c[1] + c[2] + c[3]) / 4; if (c.some(v => v < 0)) negFirst++;
    for (let k = 0; k < 4; k++) if (c[k] !== 10) { const v = roll(); if (v > c[k]) c[k] = v; }
    afterFree[grade(c)] = (afterFree[grade(c)] || 0) + 1; sumFree += (c[0] + c[1] + c[2] + c[3]) / 4;
    if (i < 200000) { // 재설정권 수: 무료를 다 쓴 카드에서 S 를 k 개로 만들 때까지
      let s = c.filter(v => v === 10).length, t = 0; const need = [0, 0, 0, 0, 0];
      for (let k = s + 1; k <= 4; k++) { do { t++; } while (rnd() >= pS); need[k] = t; }
      for (let k = 1; k <= 4; k++) tick[k].push(k <= s ? 0 : need[k]);
    }
  }
  console.log(`\n### ${name}`);
  console.log('| 등급 | 최초 뽑기 | 무료 재설정 4회 뒤 |'); console.log('|---|---:|---:|');
  for (const g of ORDER) console.log(`| ${g} | ${pct((first[g] || 0) / N, g === 'SSSS' ? 3 : 2)} | ${pct((afterFree[g] || 0) / N, g === 'SSSS' ? 3 : 2)} |`);
  console.log(`\n- 능력치 편차 평균: 최초 ${(sumFirst / N).toFixed(2)}% → 무료 재설정 뒤 ${(sumFree / N).toFixed(2)}%`);
  console.log(`- 음수 칸이 하나라도 있는 카드: ${pct(negFirst / N, 1)}`);
  console.log('\n| 목표 | 재설정권 평균 | 중앙값 | 90% 가 이 안에 | 99% 가 이 안에 |'); console.log('|---|---:|---:|---:|---:|');
  for (let k = 1; k <= 4; k++) { const a = tick[k].sort((x, y) => x - y), q = p => a[Math.floor(a.length * p)]; console.log(`| ${'S'.repeat(k)} 이상 | ${(a.reduce((x, y) => x + y, 0) / a.length).toFixed(1)} | ${q(.5)} | ${q(.9)} | ${q(.99)} |`); }
}
console.log(`표본 ${N.toLocaleString()} · S 확률 ${pct(pS, 0)} (칸마다 독립)`);
console.log('\n이론값(최초 뽑기 S 개수): ' + [0, 1, 2, 3, 4].map(k => { const C = [1, 4, 6, 4, 1][k]; return `${k}개 ${pct(C * pS ** k * (1 - pS) ** (4 - k), k === 4 ? 3 : 2)}`; }).join(' · '));
run('분포 U: 나머지 20개 값이 같은 확률 (GPT 체험판 방식)', rollU);
run('분포 T: 0 근처가 잦은 삼각형 (Claude 제안)', rollT);
const mage = 0.05;
console.log(`\n### 변종\n- 여포 획득 시 마법사 변종 ${pct(mage, 0)}: 여포 20명 중 1명`);
console.log(`- 마법사 여포이면서 최초 SSSS: ${pct(mage * pS ** 4, 5)} (여포 ${Math.round(1 / (mage * pS ** 4)).toLocaleString()}명 중 1명)`);
