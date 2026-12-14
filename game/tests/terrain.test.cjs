// 지형 팩 1. 실제 전장에 모든 그림이 그려지는지, 길이 안개 속 지형을 드러내지 않는지 검증.
const assert=require('node:assert/strict');
const {readFileSync}=require('node:fs');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
const sources=['ground','trees'].map(k=>'data:image/webp;base64,'+
 readFileSync(__dirname+'/../assets/terrain-'+k+'.webp').toString('base64'));

async function check(browser,missing){
 const p=await browser.newPage({viewport:{width:390,height:844},hasTouch:true,reducedMotion:'reduce'});
 p.setDefaultTimeout(7000);
 const errors=[];
 p.on('pageerror',e=>errors.push(e.message));
 await p.addInitScript(({sources,missing})=>{
  const src=Object.getOwnPropertyDescriptor(HTMLImageElement.prototype,'src');
  const images=new Map();
  window.cells=[new Set(),new Set()];
  Object.defineProperty(HTMLImageElement.prototype,'src',{...src,set(v){
   const id=sources.indexOf(v);
   if(id>=0)images.set(this,id);
   src.set.call(this,missing&&id>=0?'data:image/webp;base64,AAAA':v);
  }});
  const draw=CanvasRenderingContext2D.prototype.drawImage;
  CanvasRenderingContext2D.prototype.drawImage=function(img,...args){
   if(images.has(img)){
    const [x,y,w,h]=args;
    cells[images.get(img)].add(x/w+3*y/h);
   }
   return draw.call(this,img,...args);
  };
 },{sources,missing});
 await p.goto(pathToFileURL(__dirname+'/../index.html').href);
 await p.tap('#goBtn');
 await p.locator('[data-atk]').first().tap();
 await p.getByText('직접 지휘',{exact:true}).tap();
 await p.waitForSelector('#nx');
 const masks=await p.evaluate(()=>{
  const {B,roadMask}=__game;
  const cell=(x,y)=>B.m[y][x];
  const vis=(x,y,v)=>B.vis[y*B.N+x]=v;
  for(const [x,y] of [[9,10],[11,10],[10,11],[10,9]]){
   Object.assign(cell(x,y),{t:'road',ex:0});
   vis(x,y,0);
  }
  const values=[roadMask(10,10)];
  vis(11,10,1);cell(10,11).ex=1;
  values.push(roadMask(10,10));
  cell(10,9).t='gate';cell(9,10).t='bridge';
  values.push(roadMask(10,10));
  vis(10,9,1);vis(9,10,1);values.push(roadMask(10,10));
  // 실제 공성전의 성내 교차로와 외곽 모퉁이를 포함한다.
  for(let y=0;y<B.N;y++)for(let x=0;x<B.N;x++)vis(x,y,1);
  for(let i=0;i<5;i++)Object.assign(cell(10+i,8),{t:'forest',h:0,v:(i+.5)/5});
  for(let i=0;i<3;i++)Object.assign(cell(10+i,7),{t:'plain',h:0,v:(i+.5)/6});
  // 전투 화면 rev3 부터 화면 밖의 칸은 그리지 않는다. 모든 지형 그림을 한 화면에 넣으려고 전장 전체가 보이게 물린다 (Claude · 2026-12-14)
  Object.assign(__game.camB,{x:0,y:352,z:.4});
  return values;
 });
 assert.deepEqual(masks,[0,6,6,15]);
 if(!missing)await p.waitForFunction(()=>cells[0].size===6&&cells[1].size===5);
 await p.tap('#nx');
 await p.waitForSelector('#advance');
 await p.tap('#advance');
 await p.waitForFunction(()=>__game.B.state==='act');
 if(missing)assert.deepEqual(await p.evaluate(()=>cells.map(c=>c.size)),[0,0]);
 assert.deepEqual(errors,[]);
 await p.close();
}
(async()=>{
 const browser=await chromium.launch();
 try{await check(browser,false);await check(browser,true)}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
