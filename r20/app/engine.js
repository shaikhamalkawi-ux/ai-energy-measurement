/* Project-authored deterministic arithmetic; no network calls or source data. */
'use strict';
const Engine=(()=>{
 const gcd=(a,b)=>{a=a<0n?-a:a;b=b<0n?-b:b;while(b){let t=a%b;a=b;b=t}return a||1n};
 class Q {
  constructor(n,d=1n){if(d===0n)throw Error('Division by zero');if(d<0n){n=-n;d=-d}const g=gcd(n,d);this.n=n/g;this.d=d/g}
  add(b){return new Q(this.n*b.d+b.n*this.d,this.d*b.d)} sub(b){return new Q(this.n*b.d-b.n*this.d,this.d*b.d)} mul(b){return new Q(this.n*b.n,this.d*b.d)} div(b){return new Q(this.n*b.d,this.d*b.n)} neg(){return new Q(-this.n,this.d)} abs(){return this.n<0n?this.neg():this} cmp(b){let v=this.n*b.d-b.n*this.d;return v<0n?-1:v>0n?1:0} str(){return this.d===1n?String(this.n):`${this.n}/${this.d}`}
 }
 const Z=new Q(0n),O=new Q(1n),T=new Q(2n),max=(...x)=>x.reduce((a,b)=>a.cmp(b)>=0?a:b),min=(...x)=>x.reduce((a,b)=>a.cmp(b)<=0?a:b);
 const parse=(s,name='value')=>{if(typeof s!=='string'||!/^[-+]?\d{1,20}(?:\.\d{1,12})?$/.test(s.trim()))throw Error(`${name}: enter a decimal string (up to 20 integer and 12 fractional digits).`);s=s.trim();let sign=s.startsWith('-')?-1n:1n;s=s.replace(/^[-+]/,'');let [i,f='']=s.split('.');return new Q(sign*BigInt(i+f),10n**BigInt(f.length))};
 const nn=(q,name)=>{if(q.cmp(Z)<0)throw Error(`${name} must be nonnegative.`);return q};
 const positive=(q,name)=>{if(q.cmp(Z)<=0)throw Error(`${name} must be positive.`);return q};
 const serial=(v)=>v instanceof Q?v.str():Array.isArray(v)?v.map(serial):v&&typeof v==='object'?Object.fromEntries(Object.entries(v).map(([k,x])=>[k,serial(x)])):v;
 function classify(lo,hi,m){return lo.cmp(m)>0?'CERTIFIED_B_GT_A':hi.cmp(m.neg())<0?'CERTIFIED_A_GT_B':'UNRESOLVED'}
 function sharp(c){
  const h=positive(parse(c.h,'Window duration'),'Window duration'),d=nn(parse(c.delta,'Shift half-width'),'Shift half-width'),M=nn(parse(c.M,'Power cap'),'Power cap'),gl=positive(parse(c.gl,'Lower gain'),'Lower gain'),gu=positive(parse(c.gu,'Upper gain'),'Upper gain'),m=nn(parse(c.margin,'Required margin'),'Required margin');
  if(d.cmp(h)>0||gl.cmp(gu)>0)throw Error('Require delta <= h and lower gain <= upper gain.');
  if(!Array.isArray(c.r)||!Array.isArray(c.b)||c.r.length!==3||c.b.length!==3)throw Error('Exactly three original readings and their three error bounds are required.');
  const r=c.r.map((x,i)=>parse(x,`Read ${i}`)),b=c.b.map((x,i)=>nn(parse(x,`Error ${i}`),`Error ${i}`));
  const yA=r[1].sub(r[0]),yB=r[2].sub(r[1]),z=yB.sub(yA),Y=yA.add(yB),eA=b[0].add(b[1]),eB=b[1].add(b[2]),E=eA.add(eB),B0=b[0].add(b[2]),R=gu.mul(M).mul(h);
  const lA=max(Z,yA.sub(eA)),uA=min(R,yA.add(eA)),lB=max(Z,yB.sub(eB)),uB=min(R,yB.add(eB)),sumLo=max(lA.add(lB),Y.sub(B0)),sumHi=min(uA.add(uB),Y.add(B0));
  const core={mode:'sharp',units:{raw:'counter J',physical:'J',time:'s'},observed_raw_contrast:z,shared_error_contrast_bound:E,threshold_raw:E.add(gu.mul(T.mul(M).mul(d).add(m))),admission:{A:[lA,uA],B:[lB,uB],sum:[sumLo,sumHi]}};
  if(lA.cmp(uA)>0||lB.cmp(uB)>0||sumLo.cmp(sumHi)>0)return serial({...core,status:'CONTRACT_INCONSISTENT',reason:'Increment rectangle and correlated sum strip have empty intersection.'});
  const rho=max(Z,z.abs().sub(E).div(gu).sub(T.mul(M).mul(d))),direction=rho.cmp(Z)>0?(z.cmp(Z)>0?'CERTIFIED_B_GT_A':'CERTIFIED_A_GT_B'):'UNRESOLVED',status=rho.cmp(m)>0?direction:'UNRESOLVED';
  const num=z.abs().sub(E).sub(gu.mul(m));const critical=M.cmp(Z)>0&&num.cmp(Z)>0?num.div(T.mul(gu).mul(M)):null;
  return serial({...core,status,strict_sign_without_requested_margin:direction,min_abs_physical_contrast:rho,tie_is_compatible:rho.cmp(Z)===0,critical_shift_half_width_s:critical,global_margin_impossible:m.add(T.mul(M).mul(d)).cmp(M.mul(h))>=0});
 }
 function csvRows(s){if(typeof s!=='string'||s.length>2000000)throw Error('CSV exceeds size limit.');let lines=s.replace(/^\uFEFF/,'').trim().split(/\r?\n/);if(lines.shift().trim()!=='time_s,counter_J,error_J')throw Error('CSV header must be time_s,counter_J,error_J');if(lines.length<3||lines.length>10000)throw Error('Use 3–10,000 data rows.');return lines.map((line,i)=>{let v=line.split(',').map(x=>x.trim());if(v.length!==3)throw Error(`Row ${i+2}: expected 3 unquoted decimal columns.`);return v})}
 function envelopes(K,r,b){let L=r.map((x,i)=>x.sub(b[i])),U=r.map((x,i)=>x.add(b[i]));for(let i=1;i<K.length;i++){L[i]=max(L[i],L[i-1]);U[i]=min(U[i],U[i-1].add(K[i].sub(K[i-1])))}for(let i=K.length-2;i>=0;i--){L[i]=max(L[i],L[i+1].sub(K[i+1].sub(K[i])));U[i]=min(U[i],U[i+1])}return {L,U,ok:L.every((x,i)=>x.cmp(U[i])<=0)}}
 function floor(K,r){let p=r[0],q=r[0].sub(K[0]),v=Z;for(let i=0;i<K.length;i++){v=max(v,p.sub(r[i]),r[i].sub(K[i]).sub(q));p=max(p,r[i]);q=min(q,r[i].sub(K[i]))}return v.div(T)}
 function ext(K,e,idx,a,c){let {L,U}=e;let [i,j,k]=idx;let A=K[j].sub(K[i]),B=K[k].sub(K[j]);let low=[max(L[i],U[j].sub(A)),U[j],max(L[k],U[j])],high=[min(U[i],L[j]),L[j],min(U[k],L[j].add(B))];const fun=x=>a.mul(x[0].sub(x[1])).add(c.mul(x[2].sub(x[1])));return [fun(low),fun(high)]}
 function chain(c){
  const rows=csvRows(c.csv);const t=rows.map((x,i)=>parse(x[0],`Time row ${i+2}`)),r=rows.map((x,i)=>parse(x[1],`Read row ${i+2}`)),b=rows.map((x,i)=>nn(parse(x[2],`Error row ${i+2}`),`Error row ${i+2}`));if(t.some((x,i)=>i&&x.cmp(t[i-1])<=0))throw Error('Times must be strictly increasing; no sorting or duplicate removal is performed.');
  const M=nn(parse(c.M,'Power cap'),'Power cap'),gl=positive(parse(c.gl,'Lower gain'),'Lower gain'),gu=positive(parse(c.gu,'Upper gain'),'Upper gain'),m=nn(parse(c.margin,'Required margin'),'Required margin');if(gl.cmp(gu)>0)throw Error('Lower gain cannot exceed upper gain.');if(!['energy','mean_power'].includes(c.target))throw Error('Select energy or mean power.');
  if(!Array.isArray(c.knots)||c.knots.length!==3)throw Error('Supply exactly three target times.');let knots=c.knots.map(x=>parse(x,'Target time'));let idx=knots.map(x=>t.findIndex(z=>x.cmp(z)===0));if(!(idx[0]>=0&&idx[0]<idx[1]&&idx[1]<idx[2]))throw Error('All target times must match three distinct observed times in increasing order.');
  let K=t.map(x=>gu.mul(M).mul(x.sub(t[0]))),e=envelopes(K,r,b),a=c.target==='energy'?O:O.div(knots[1].sub(knots[0])),w=c.target==='energy'?O:O.div(knots[2].sub(knots[1]));
  const K3=idx.map(i=>K[i]),r3=idx.map(i=>r[i]),b3=idx.map(i=>b[i]);let e3=envelopes(K3,r3,b3);let base=e3.ok?ext(K3,e3,[0,1,2],a,w):null;
  const unit=c.target==='energy'?'J':'W';const nominal=r.every((x,i)=>!i||(x.sub(r[i-1]).cmp(Z)>=0&&x.sub(r[i-1]).cmp(K[i].sub(K[i-1]))<=0));const uniform=b.every(x=>x.cmp(b[0])===0);
  const core={mode:'chain',target:c.target,raw_unit:`counter ${unit}`,physical_unit:unit,n_reads:r.length,minimum_common_raw_read_error_J:floor(K,r),nominal_chain_within_cap:nominal,uniform_errors:uniform,three_read_status:e3.ok?'FEASIBLE':'CONTRACT_INCONSISTENT',three_read_raw_interval_at_upper_gain:base,zero_shift_same_or_worse_precision_limit:'When every target knot is already observed, extra reads with error radius >= max original radius cannot guarantee a narrower worst-case contrast.'};
  if(!e.ok)return serial({...core,status:'CONTRACT_INCONSISTENT',first_conflicting_row:e.L.findIndex((x,i)=>x.cmp(e.U[i])>0)+2});
  let [lo,hi]=ext(K,e,idx,a,w),rho=max(Z,lo.div(gu),hi.neg().div(gu));let status=classify(lo,hi,gu.mul(m));
  return serial({...core,status,strict_sign_without_requested_margin:classify(lo,hi,Z),raw_interval_at_upper_gain:[lo,hi],physical_interval:gl.cmp(gu)===0?[lo.div(gu),hi.div(gu)]:null,min_abs_physical_contrast:rho,tie_is_compatible:rho.cmp(Z)===0,all_read_raw_width:hi.sub(lo),three_read_raw_width:base?base[1].sub(base[0]):null,realized_width_reduction:base?base[1].sub(base[0]).sub(hi.sub(lo)):null,nominal_equal_error_redundancy_applies:nominal&&uniform});
 }
 const run=c=>{if(!c||typeof c!=='object')throw Error('Invalid input object.');return c.mode==='sharp'?sharp(c):c.mode==='chain'?chain(c):(()=>{throw Error('Unsupported mode');})();};
 return {run,csvRows};
})();
if(typeof module!=='undefined'&&module.exports)module.exports=Engine;
