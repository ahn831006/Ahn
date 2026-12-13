let seed=(Date.now()%2147483646)+1;
const rnd=()=>(seed=seed*16807%2147483647)/2147483647;
const ri=(a,b)=>a+Math.floor(rnd()*(b-a+1));
const pick=a=>a[Math.floor(rnd()*a.length)];
const SIM={fast:false,seed:0}; // 시뮬레이션용: fast 면 기다림을 없애고, seed 가 있으면 전투 난수를 그 값으로 시작한다
const sleep=ms=>new Promise(r=>setTimeout(r,SIM.fast?0:ms));
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const fmt=n=>Math.round(n).toLocaleString('ko-KR');
const man=(a,b,c,d)=>Math.abs(a-c)+Math.abs(b-d);
const josa=(w,a,b)=>{const c=w.charCodeAt(w.length-1)-44032;return w+((c>=0&&c<11172&&c%28)?a:b)};

