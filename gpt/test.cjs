const fs=require('fs'), assert=require('assert'),localStorage={},app={},modal={showModal(){}},document={querySelector:()=>({}),body:{append(){}},createElement:()=>({remove(){}})}
eval(fs.readFileSync(__dirname+'/game.js','utf8')+`
fresh();C.forEach(c=>c.o=0);for(let j of [1,7,8,9])C[j].o=1
distribute(net(1),1203);assert.equal(food(9),1203);C[8].o=2;assert.equal(net(9).length,1);C[3].o=1;assert(net(9).includes(1))
C.forEach(c=>c.o=0);C[0].o=1;C[0].m=8;render(0);build(6);build(7);turn();assert(own().length);C[0].m=0;turn();assert.equal(own().length,0)
ally(2);ally(3);assert.equal(s.a,2);ally(2);assert.equal(s.a,0)
render(1);battle(250,false);assert(!visible(42));B.units.slice(4).forEach(u=>u.h=0);B.units[0].p=66;tap(54);endRound();tap(66);tap(54);assert.equal(B.gate,0);assert.equal(C[1].o,0);endRound();tap(66);tap(30);assert.equal(B.units[0].p,30);assert.equal(C[1].o,0);endRound();assert.equal(C[1].o,1)
battle(350,true);B.units.slice(4).forEach(u=>u.h=1);B.units[2].p=65;B.u=2;skill();assert(!B)
for(let n=0;n<30;n++){fresh();while(s.h<48&&own(rank()[0]).length<16)pass();assert(app.innerHTML.includes('시즌 종료'))}
console.log('passed',s.h)`)
