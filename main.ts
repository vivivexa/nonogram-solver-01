// Nonogram solver v3: exact line-DP propagation + cavity BP decimation + probing + CDCL 1UIP nogoods (VSIDS, phase saving). Deterministic work budgets; clock never read.
import {mkdirSync,readdirSync,readFileSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const SG=new Float64Array(6001),AT=new Float64Array(3999),F64=n=>new Float64Array(n),I32=n=>new Int32Array(n),U8=n=>new Uint8Array(n);
for(let i=0;i<=6000;i++)SG[i]=1/(1+Math.exp(-(i/100-30)));
for(let i=0;i<3999;i++)AT[i]=Math.atanh(i/2000-.999);
const cl=l=>l.trim()==='0'?[]:l.trim().split(' ').map(Number);
function P(t){const L=t.trim().split('\n'),[w,h]=L[0].split(' ').map(Number);return{w,h,rows:L.slice(1,1+h).map(cl),cols:L.slice(1+h,1+h+w).map(cl)};}
function A(q){const k=q.length,off=[];let s=0;for(let b=0;b<k;b++){off.push(s);s+=q[b]+1;}
const S=s+1,t0=I32(S).fill(-1),t1=I32(S).fill(-1),ac=U8(S);
for(let b=0;b<k;b++)for(let r=0;r<=q[b];r++){const id=off[b]+r;if(r===0)t0[id]=id;else if(r===q[b])t0[id]=b+1<k?off[b+1]:s;if(r<q[b])t1[id]=id+1;}
t0[s]=s;ac[s]=1;ac[k?off[k-1]+q[k-1]:0]=1;return{S,t0,t1,ac};}
class S{
constructor(p){const T=this;T.W=p.w;T.H=p.h;T.N=p.w*p.h;T.w=0;T.a=[];T.c=[];
for(let y=0;y<p.h;y++){T.a.push(A(p.rows[y]));const c=I32(p.w);for(let x=0;x<p.w;x++)c[x]=y*p.w+x;T.c.push(c);}
for(let x=0;x<p.w;x++){T.a.push(A(p.cols[x]));const c=I32(p.h);for(let y=0;y<p.h;y++)c[y]=y*p.w+x;T.c.push(c);}
const mN=Math.max(p.w,p.h),mS=Math.max(...T.a.map(q=>q.S)),z=(mN+1)*mS,N=T.N,NL=p.h+p.w;
T.F=F64(z);T.B=F64(z);T.s=I32(z);T.sn=I32(mN+1);T.f=U8(z);T.u1=F64(mN);T.u0=F64(mN);T.li=F64(mN);T.lo=F64(mN);
T.c1=U8(mN);T.c0=U8(mN);T.lg=0;T.g=new Int8Array(N);T.lv=I32(N).fill(-1);T.tr=I32(N);T.tn=0;T.tp=I32(N).fill(-1);
T.rl=I32(N).fill(-1);T.rc=I32(N).fill(-1);T.rs=new Array(N).fill(null);T.ph=new Int8Array(N).fill(1);T.ac=F64(N);T.ic=1;
T.cl=[];T.wa=Array.from({length:N},()=>[]);T.se=I32(N);T.st=0;T.pe=[];T.iq=U8(NL);T.qu=[];
T.R=F64(N);T.C=F64(N);T.re=F64(NL);T.bm=0;T.ve=I32(NL);T.cv=I32(NL).fill(-1);T.vl=F64(NL);
T.be={t:-1,g:null,R:null,C:null};T.ab=F64(N);}
r(c){return(c/this.W)|0;}k(c){return c%this.W;}
as(c,v,lv){const T=this;T.g[c]=v;T.lv[c]=lv;T.tp[c]=T.tn;T.tr[T.tn++]=c;T.rl[c]=-1;T.rc[c]=-1;T.rs[c]=null;T.ph[c]=v;T.pe.push(c);T.ve[T.r(c)]++;T.ve[T.H+T.k(c)]++;}
U(m){const T=this;while(T.tn>m){const c=T.tr[--T.tn];T.ph[c]=T.g[c];T.g[c]=0;T.lv[c]=-1;T.tp[c]=-1;T.ve[T.r(c)]++;T.ve[T.H+T.k(c)]++;}}
cf(n,S){const T=this;for(let i=0;i<=n;i++){const b=i*S;for(let a=0;a<T.sn[i];a++)T.f[b+T.s[b+a]]=0;}}
D(li,mode){const T=this,A2=T.a[li],cells=T.c[li],n=cells.length,{S,t0,t1,ac}=A2,F=T.F,B=T.B,s=T.s,sn=T.sn,seen=T.f,g=T.g;
T.w+=(n*S)>>6;
for(let i=0;i<n;i++){const v=g[cells[i]];
if(v===1){T.u1[i]=1;T.u0[i]=0;}else if(v===2){T.u1[i]=0;T.u0[i]=1;}
else if(mode===1){const x=T.li[i],q=SG[x<=-30?0:x>=30?6000:((x+30)*100)|0];T.u1[i]=q;T.u0[i]=1-q;}
else{T.u1[i]=1;T.u0[i]=1;}}
s[0]=0;sn[0]=1;F[0]=1;seen[0]=1;let ls=0;
for(let i=0;i<n;i++){const b=i*S,nb=(i+1)*S;let cnt=0,sum=0;
for(let a=0;a<sn[i];a++){const q=s[b+a],f=F[b+q];if(!f)continue;
if(T.u0[i]>0&&t0[q]>=0){const ns=t0[q];if(!seen[nb+ns]){seen[nb+ns]=1;s[nb+cnt++]=ns;F[nb+ns]=0;}F[nb+ns]+=f*T.u0[i];}
if(T.u1[i]>0&&t1[q]>=0){const ns=t1[q];if(!seen[nb+ns]){seen[nb+ns]=1;s[nb+cnt++]=ns;F[nb+ns]=0;}F[nb+ns]+=f*T.u1[i];}}
sn[i+1]=cnt;if(!cnt){T.cf(n,S);return false;}
if(mode){for(let a=0;a<cnt;a++)sum+=F[nb+s[nb+a]];if(mode===2)ls+=Math.log(sum);const iv=1/sum;for(let a=0;a<cnt;a++)F[nb+s[nb+a]]*=iv;}}
const nb=n*S;let any=false,tot=0;
for(let a=0;a<sn[n];a++){const q=s[nb+a];B[nb+q]=ac[q]?1:0;if(ac[q]){any=true;tot+=F[nb+q];}}
if(!any){T.cf(n,S);return false;}
if(mode===2)T.lg=ls+Math.log(tot);
for(let i=n-1;i>=0;i--){const b=i*S,nx=(i+1)*S;let sum=0;
for(let a=0;a<sn[i];a++){const q=s[b+a];let val=0;
if(T.u0[i]>0&&t0[q]>=0)val+=T.u0[i]*B[nx+t0[q]];
if(T.u1[i]>0&&t1[q]>=0)val+=T.u1[i]*B[nx+t1[q]];
B[b+q]=val;sum+=val;}
if(mode&&sum>0){const iv=1/sum;for(let a=0;a<sn[i];a++)B[b+s[b+a]]*=iv;}}
for(let i=0;i<n;i++){const b=i*S,nx=(i+1)*S;let p1=0,p0=0;
for(let a=0;a<sn[i];a++){const q=s[b+a],f=F[b+q];if(!f)continue;
if(t1[q]>=0)p1+=f*T.u1[i]*B[nx+t1[q]];
if(t0[q]>=0)p0+=f*T.u0[i]*B[nx+t0[q]];}
if(mode===1){let lo;if(p1<=0)lo=-30;else if(p0<=0)lo=30;
else{const zz=(p1-p0)/(p1+p0);lo=2*AT[zz<=-.999?0:zz>=.999?3998:((zz+.999)*2000)|0]-T.li[i];}
T.lo[i]=lo>30?30:lo<-30?-30:lo;}
else{const v=g[cells[i]];T.c1[i]=v===2?0:(p1>0?1:0);T.c0[i]=v===1?0:(p0>0?1:0);T.lo[i]=(p1+p0)>0?p1/(p1+p0):.5;}}
T.cf(n,S);return true;}
wo(c,push){const T=this,g=T.g,v=g[c],wl=T.wa[c];if(!wl.length)return-1;T.w+=wl.length;
const keep=[];let conflict=-1;
for(let wi=0;wi<wl.length;wi++){const ci=wl[wi];
if(conflict>=0){keep.push(ci);continue;}
const cl=T.cl[ci];
if(cl.length===1){keep.push(ci);if((cl[0]&1)+1===v)conflict=ci;continue;}
if((cl[0]>>1)!==c){const t=cl[0];cl[0]=cl[1];cl[1]=t;}
if((cl[0]&1)+1!==v){keep.push(ci);continue;}
let replaced=false;
for(let k=2;k<cl.length;k++){const lc=cl[k]>>1,lv=(cl[k]&1)+1;
if(g[lc]===0||g[lc]!==lv){const t=cl[0];cl[0]=cl[k];cl[k]=t;T.wa[lc].push(ci);replaced=true;break;}}
if(replaced)continue;
keep.push(ci);const oc=cl[1]>>1,ov=(cl[1]&1)+1;
if(g[oc]===0){let lv2=0;
for(let k=0;k<cl.length;k++){const cc=cl[k]>>1;if(cc!==oc&&T.lv[cc]>lv2)lv2=T.lv[cc];}
T.as(oc,3-ov,lv2);T.rc[oc]=ci;push(T.r(oc));push(T.H+T.k(oc));}
else if(g[oc]===ov)conflict=ci;}
T.wa[c]=keep;return conflict;}
pr(dirty){const T=this,{H,g,lv,iq,qu}=T;qu.length=0;let qh=0;
const push=id=>{if(!iq[id]){iq[id]=1;qu.push(id);}};
if(dirty)for(const d of dirty)push(d);else for(let i=0;i<H+T.W;i++)push(i);
const ci=()=>{for(let i=qh;i<qu.length;i++)iq[qu[i]]=0;};
while(true){
while(T.pe.length){T.w+=4;const c=T.pe.pop();if(g[c]===0)continue;
const cj=T.wo(c,push);if(cj>=0){ci();return{st:'contra',confClause:cj};}}
if(qh>=qu.length)break;
const id=qu[qh++];iq[id]=0;
if(!T.D(id,0)){ci();return{st:'contra',confLine:id};}
const cells=T.c[id];let ll=0;
for(let i=0;i<cells.length;i++){const c=cells[i];if(g[c]!==0&&lv[c]>ll)ll=lv[c];}
for(let i=0;i<cells.length;i++){const c=cells[i];if(g[c]!==0)continue;
if(!T.c1[i]&&!T.c0[i]){ci();return{st:'contra',confLine:id};}
if(!T.c1[i]){T.as(c,2,ll);T.rl[c]=id;push(id<H?H+T.k(c):T.r(c));}
else if(!T.c0[i]){T.as(c,1,ll);T.rl[c]=id;push(id<H?H+T.k(c):T.r(c));}}}
return{st:T.tn===g.length?'solved':'stuck'};}
bl(li,damp){const T=this,cells=T.c[li],isRow=li<T.H,src=isRow?T.C:T.R,dst=isRow?T.R:T.C;
for(let i=0;i<cells.length;i++)T.li[i]=src[cells[i]];
if(!T.D(li,1))return-1;let delta=0;
for(let i=0;i<cells.length;i++){const c=cells[i];if(T.g[c]!==0)continue;
const nv=dst[c]*damp+T.lo[i]*(1-damp),d=Math.abs(nv-dst[c]);if(d>delta)delta=d;dst[c]=nv;
const pl=isRow?T.H+T.k(c):T.r(c);if(d>T.re[pl])T.re[pl]=d;}
return delta;}
bf(sweeps,damp){const T=this;
for(let sw=0;sw<sweeps;sw++){let delta=0;
for(let li=0;li<T.H+T.W;li++){const d=T.bl(li,damp);if(d<0)return false;if(d>delta)delta=d;}
if(delta<.03)break;}
T.re.fill(0);T.bm=T.tn;return true;}
br(damp,maxU){const T=this;
for(let t=T.bm;t<T.tn;t++){const c=T.tr[t];T.re[T.r(c)]=10;T.re[T.H+T.k(c)]=10;}
T.bm=T.tn;let u=0;
while(u<maxU){T.w+=(T.H+T.W)>>4;let bi=-1,bv=.02;
for(let li=0;li<T.H+T.W;li++)if(T.re[li]>bv){bv=T.re[li];bi=li;}
if(bi<0)break;T.re[bi]=0;u++;if(T.bl(bi,damp)<0)return false;}
return true;}
re2(c){const T=this;
if(T.rc[c]>=0){const cl=T.cl[T.rc[c]],out=[];for(let k=0;k<cl.length;k++){const cc=cl[k]>>1;if(cc!==c)out.push(cc);}return out;}
if(T.rs[c])return T.rs[c];
if(T.rl[c]>=0){const tp=T.tp[c],out=[];for(const cc of T.c[T.rl[c]])if(cc!==c&&T.g[cc]!==0&&T.tp[cc]<tp)out.push(cc);return out;}
return[];}
bu(c){const T=this;T.ac[c]+=T.ic;if(T.ac[c]>1e90){for(let i=0;i<T.N;i++)T.ac[i]*=1e-90;T.ic*=1e-90;}}
an(conf,depth){const T=this;T.w+=300+(T.tn>>2);if(depth===0)return null;
const{g,lv,tr}=T,stamp=++T.st,se=T.se,learnt=[];let pathC=0;
let confl=conf.confCells?conf.confCells.slice():conf.confClause!==undefined?Array.from(T.cl[conf.confClause],l=>l>>1):Array.from(T.c[conf.confLine]).filter(c=>g[c]!==0);
let idx=T.tn-1,p=-1;
while(true){
for(const c of confl){if(se[c]===stamp||lv[c]===0||g[c]===0)continue;se[c]=stamp;T.bu(c);
if(lv[c]>=depth)pathC++;else learnt.push(c);}
while(idx>=0&&se[tr[idx]]!==stamp)idx--;
if(idx<0)return null;
p=tr[idx];idx--;se[p]=0;pathC--;
if(pathC<=0)break;
confl=T.re2(p);}
T.ic*=1.05;let bj=0,bjCell=-1;
for(const c of learnt)if(lv[c]>bj){bj=lv[c];bjCell=c;}
const lits=I32(learnt.length+1);lits[0]=p*2+(g[p]-1);let w=1;
if(bjCell>=0)lits[w++]=bjCell*2+(g[bjCell]-1);
for(const c of learnt)if(c!==bjCell)lits[w++]=c*2+(g[c]-1);
return{lits,uip:p,bj};}
ad(lits){const T=this,ci=T.cl.length;T.cl.push(lits);T.wa[lits[0]>>1].push(ci);if(lits.length>1)T.wa[lits[1]>>1].push(ci);return ci;}
de(c,mark,memo){const T=this;T.w+=40;if(memo.has(c))return memo.get(c);
const out=new Set();memo.set(c,out);
for(const rc of T.re2(c)){if(T.tp[rc]>=mark){for(const d of T.de(rc,mark,memo))out.add(d);}
else if(T.g[rc]!==0)out.add(rc);}
return out;}
pb(maxCells,depth){const T=this,{H,g}=T,Bv=c=>T.R[c]+T.C[c],cands=[],ab=T.ab;
for(let i=0;i<g.length;i++)if(g[i]===0){cands.push(i);ab[i]=Math.abs(Bv(i));}
T.w+=cands.length>>2;cands.sort((a,b)=>ab[b]-ab[a]);
let progress=false;const virt=depth+1;
for(const c of cands.slice(0,maxCells)){if(g[c]!==0)continue;
const pref=Bv(c)>=0?1:2,alt=3-pref,trials=[];
for(const v of[pref,alt]){const mark=T.tn;T.as(c,v,virt);
const r=T.pr([T.r(c),H+T.k(c)]),assigned=[],vals=[];
for(let t=mark;t<T.tn;t++){assigned.push(T.tr[t]);vals.push(g[T.tr[t]]);}
let snap=null,confDep=null;
if(r.st==='contra'){const confCells=r.confClause!==undefined?Array.from(T.cl[r.confClause],l=>l>>1):Array.from(T.c[r.confLine]).filter(cc=>g[cc]!==0);
const memo=new Map();confDep=new Set();
for(const cc of confCells){if(cc===c)continue;
if(T.tp[cc]>=mark){for(const d of T.de(cc,mark,memo))if(d!==c)confDep.add(d);}
else if(g[cc]!==0)confDep.add(cc);}}
else{snap=new Map();for(const cc of assigned)snap.set(cc,[T.rl[cc],T.rc[cc],T.rs[cc],T.tp[cc]]);}
trials.push({v,st:r.st,assigned,vals,snap,confDep,mark});T.U(mark);
if(r.st==='solved'){T.as(c,v,depth);T.pr([T.r(c),H+T.k(c)]);return{st:'solved'};}}
const[r1,r2]=trials;
if(r1.st==='contra'&&r2.st==='contra')return{st:'contraCells',confCells:[...new Set([...r1.confDep,...r2.confDep])]};
if(r1.st==='contra'||r2.st==='contra'){const bad=r1.st==='contra'?r1:r2,deps=[...bad.confDep];
let lv=0;for(const d of deps)if(T.lv[d]>lv)lv=T.lv[d];
T.as(c,r1.st==='contra'?alt:pref,lv);T.rs[c]=deps;
const r=T.pr([T.r(c),H+T.k(c)]);if(r.st!=='stuck')return r;progress=true;continue;}
const map2=new Map();r2.assigned.forEach((cc,i)=>map2.set(cc,r2.vals[i]));
const depFrom=(trial,cc)=>{const tset=new Set(trial.assigned),memo=new Map();
const reasons=x=>{const sn=trial.snap.get(x);if(!sn)return[];
if(sn[1]>=0){const cl=T.cl[sn[1]],out=[];for(let k=0;k<cl.length;k++){const q=cl[k]>>1;if(q!==x)out.push(q);}return out;}
if(sn[2])return sn[2];
if(sn[0]>=0){const out=[];for(const q of T.c[sn[0]])if(q!==x&&(tset.has(q)?trial.snap.get(q)[3]<sn[3]:q!==c&&T.tp[q]>=0&&T.tp[q]<trial.mark))out.push(q);return out;}
return[];};
const walk=x=>{T.w+=10;if(memo.has(x))return memo.get(x);
const out=new Set();memo.set(x,out);
for(const rc of reasons(x)){if(rc===c)continue;
if(tset.has(rc)){for(const d of walk(rc))out.add(d);}else out.add(rc);}
return out;};
return walk(cc);};
let agreed=false;const dl=[];
r1.assigned.forEach((cc,i)=>{if(g[cc]===0&&map2.get(cc)===r1.vals[i]){
const deps=[...new Set([...depFrom(r1,cc),...depFrom(r2,cc)])].filter(d=>d!==cc);
let lv=0;for(const d of deps)if(T.lv[d]>lv)lv=T.lv[d];
T.as(cc,r1.vals[i],lv);T.rs[cc]=deps;dl.push(T.r(cc),H+T.k(cc));agreed=true;}});
if(agreed){progress=true;const r=T.pr(dl);if(r.st!=='stuck')return r;}}
return{st:progress?'progress':'stuck'};}
ml(){const T=this;let best=-1,bl=Infinity;
for(let li=0;li<T.H+T.W;li++){const cells=T.c[li];let has=false;
for(let i=0;i<cells.length;i++)if(T.g[cells[i]]===0){has=true;break;}
if(!has)continue;
if(T.cv[li]!==T.ve[li]){if(!T.D(li,2))return-2;T.vl[li]=T.lg;T.cv[li]=T.ve[li];}
if(T.vl[li]<bl){bl=T.vl[li];best=li;}}
return best;}
so(budget){const luby=i=>{let k=1;while((1<<k)-1<i)k++;return i===(1<<k)-1?1<<(k-1):luby(i-(1<<(k-1))+1);};
for(let ai=1;ai<=40;ai++){const Q={tend:[220,160,300,180][ai%4],damp:[.5,.4,.55,.35][ai%4],thresh:[12,16,9,20][ai%4],batch:[8,5,12,4][ai%4],jitter:ai===1?0:[.7,1.2,.5,1.8][ai%4],seed:ai*131+this.N,workCap:ai===1?11e6:3e6*luby(ai)};
if(this.at(Q,budget))return true;if(this.w>budget)break;}
return false;}
at(Q,budget){const T=this,{H,N}=T,cap=Math.min(budget,T.w+Q.workCap);
T.U(0);T.pe.length=0;
for(let ci=0;ci<T.cl.length;ci++){const cl=T.cl[ci];let un=-1,unV=0,allF=true;
for(let k=0;k<cl.length;k++){const cc=cl[k]>>1,vv=(cl[k]&1)+1;
if(T.g[cc]===0){if(un>=0){allF=false;break;}un=cc;unV=vv;}
else if(T.g[cc]!==vv){allF=false;break;}}
if(allF&&un>=0){T.as(un,3-unV,0);T.rc[un]=ci;}}
T.R.fill(0);T.C.fill(0);
if(Q.jitter>0){let seed=Q.seed*2654435761>>>0;
const rnd=()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296;};
for(let i=0;i<N;i++){T.R[i]=(rnd()-.5)*2*Q.jitter;T.C[i]=(rnd()-.5)*2*Q.jitter;}}
let r=T.pr(null);
if(r.st==='solved')return true;
if(r.st==='contra')return false;
const frames=[];let firstBp=true,dirty=[];
const decide=(cell,pref,snap)=>{frames.push({mark:T.tn,R:snap?T.R.slice():null,C:snap?T.C.slice():null});T.as(cell,pref,frames.length);dirty=[T.r(cell),H+T.k(cell)];};
const handleConflict=conf=>{const depth=frames.length;if(depth===0)return false;
const an=T.an(conf,depth);if(!an)return false;
const ci=T.cl.length<9e3?T.ad(an.lits):-1;
while(frames.length>an.bj)T.U(frames.pop().mark);
T.as(an.uip,3-((an.lits[0]&1)+1),an.bj);
if(ci>=0)T.rc[an.uip]=ci;else T.rs[an.uip]=Array.from(an.lits.slice(1),l=>l>>1);
dirty=[T.r(an.uip),H+T.k(an.uip)];
const bf=frames[an.bj-1];if(bf&&bf.R){T.R.set(bf.R);T.C.set(bf.C);}
T.re.fill(1);T.bm=T.tn;return true;};
const conflictOf=res=>res.st==='contraCells'?{confCells:res.confCells}:res;
let iter=0;
while(true){if(T.w>cap||++iter>4e5)return false;
r=T.pr(dirty);dirty=[];
if(r.st==='solved')return true;
if(r.st==='contra'){if(!handleConflict(r))return false;continue;}
if(T.tn>T.be.t)T.be={t:T.tn,g:T.g.slice(),R:T.R.slice(),C:T.C.slice()};
const unk=N-T.tn;
if(unk>Q.tend){
if(firstBp){if(!T.bf(40,Q.damp))return false;firstBp=false;}
else if(!T.br(Q.damp,600))return false;
let bc=-1,bb=-1;const conf=[];
for(let i=0;i<N;i++){if(T.g[i]!==0)continue;const b=Math.abs(T.R[i]+T.C[i]);
if(b>bb){bb=b;bc=i;}if(b>=Q.thresh)conf.push(i);}
if(bc<0)return false;
if(bb<8){const pr=T.pb(8,frames.length);
if(pr.st==='solved')return true;
if(pr.st==='contra'||pr.st==='contraCells'){if(!handleConflict(conflictOf(pr)))return false;continue;}
if(pr.st==='progress'){dirty=[];continue;}}
conf.sort((a,b)=>Math.abs(T.R[b]+T.C[b])-Math.abs(T.R[a]+T.C[a]));
const batch=conf.length?conf.slice(0,Q.batch):[bc];
let first=true,dead=false;
for(const c of batch){if(T.g[c]!==0)continue;
decide(c,(T.R[c]+T.C[c])>=0?1:2,first);first=false;
r=T.pr(dirty);dirty=[];
if(r.st==='solved')return true;
if(r.st==='contra'){if(!handleConflict(r))return false;dead=true;break;}
if(T.w>cap)return false;}
if(dead)continue;
}else{
const pr=T.pb(unk<=130?1e5:48,frames.length);
if(pr.st==='solved')return true;
if(pr.st==='contra'||pr.st==='contraCells'){if(!handleConflict(conflictOf(pr)))return false;continue;}
if(pr.st==='progress'){dirty=[];continue;}
const ml=T.ml();
if(ml===-2){if(!handleConflict({confLine:0}))return false;continue;}
if(ml<0)return false;
let bc=-1,bs=-1;
for(const c of T.c[ml]){if(T.g[c]!==0)continue;
const s=(T.ac[c]+1)/(1+Math.abs(T.R[c]+T.C[c]));if(s>bs){bs=s;bc=c;}}
if(bc<0)return false;
const Bv=T.R[bc]+T.C[bc];
decide(bc,Math.abs(Bv)>=1?(Bv>=0?1:2):T.ph[bc],false);}}}
og(){const T=this;if(T.tn===T.N)return T.g;
const g=T.be.g?T.be.g.slice():new Int8Array(T.N),{R,C}=T.be;
for(let i=0;i<g.length;i++)if(g[i]===0)g[i]=R&&(R[i]+C[i])>=0?1:2;
return g;}}
const I=process.env.MAKEFUN_INPUT_DIR??'/input',O=process.env.MAKEFUN_OUTPUT_DIR??'/output';
const ids=readdirSync(I).sort(),puzzles=ids.map(id=>P(readFileSync(join(I,id,'puzzle.txt'),'utf8')));
const GLOBAL_CAP=17e6;let used=0;
const results=new Array(ids.length).fill(null),solvers=puzzles.map(p=>new S(p));
const order=ids.map((_,k)=>k).sort((a,b)=>puzzles[a].w*puzzles[a].h-puzzles[b].w*puzzles[b].h);
for(const k of order){const N=puzzles[k].w*puzzles[k].h,tier=N<=900?5e5:N<=2600?18e5:6e6;
const capK=Math.max(15e4,Math.min(tier,GLOBAL_CAP-used)),before=solvers[k].w;
results[k]=solvers[k].so(before+capK);used+=solvers[k].w-before;}
for(let round=0;round<5;round++){const unsolved=order.filter(k=>!results[k]).reverse();
if(!unsolved.length)break;let progressed=false;
for(let ui=0;ui<unsolved.length;ui++){const k=unsolved[ui],left=GLOBAL_CAP-used;
if(left<=1e5)break;
const share=Math.min(9e6,left-2e5*(unsolved.length-ui-1));if(share<=5e4)continue;
const before=solvers[k].w;results[k]=solvers[k].so(before+share);used+=solvers[k].w-before;progressed=true;}
if(!progressed)break;}
for(let k=0;k<ids.length;k++){const p=puzzles[k],g=solvers[k].og(),rows=[];
for(let y=0;y<p.h;y++){let s='';for(let x=0;x<p.w;x++)s+=g[y*p.w+x]===1?'#':'.';rows.push(s);}
mkdirSync(join(O,ids[k]),{recursive:true});writeFileSync(join(O,ids[k],'solution.txt'),rows.join('\n')+'\n');}
