#!/usr/bin/env node
// rev1: 빌드한 뒤 game/tests 의 테스트를 모두 실행한다. 사용: node tools/test.cjs [이름 일부]
const { spawnSync } = require('child_process');
const fs = require('fs');
const path = require('path');
const root = path.resolve(__dirname, '..');
const run = (args) => spawnSync(process.execPath, args, { cwd: root, encoding: 'utf8' });
const b = run([path.join('tools', 'build.cjs')]);
process.stdout.write(b.stdout + b.stderr);
if (b.status !== 0) process.exit(1);
const only = process.argv[2];
const tests = fs.readdirSync(path.join(root, 'game', 'tests')).filter(f => f.endsWith('.test.cjs') && (!only || f.includes(only))).sort();
let fail = 0;
for (const t of tests) {
  const r = run([path.join('game', 'tests', t)]);
  const ok = r.status === 0;
  if (!ok) fail++;
  console.log(`${ok ? '통과' : '실패'}  ${t}`);
  if (!ok) console.log((r.stdout + r.stderr).split('\n').filter(l => !/agent-proxy|fonts\.|^\s*$/.test(l)).slice(0, 25).join('\n'));
}
console.log(`\n${tests.length - fail}/${tests.length} 통과`);
process.exit(fail ? 1 : 0);
