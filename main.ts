// Nonogram solver: exact line-DP propagation + belief-propagation decimation
// (full first pass, residual refresh after) + probing with reason tracking +
// CDCL-style nogood learning. Deterministic cost budgets (no clock reads).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const SIGT = new Float64Array(6001);
for (let i = 0; i <= 6000; i++) SIGT[i] = 1 / (1 + Math.exp(-(i / 100 - 30)));
const ATHT = new Float64Array(3999);
for (let i = 0; i < 3999; i++) ATHT[i] = Math.atanh(i / 2000 - 0.999);

function parsePuzzle(text) {
  const L = text.trim().split('\n');
  const [w, h] = L[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { w, h, rows: L.slice(1, 1 + h).map(clue), cols: L.slice(1 + h, 1 + h + w).map(clue) };
}
function buildLine(clue) {
  const k = clue.length, off = [];
  let s = 0;
  for (let b = 0; b < k; b++) { off.push(s); s += clue[b] + 1; }
  const S = s + 1, t0 = new Int32Array(S).fill(-1), t1 = new Int32Array(S).fill(-1), ac = new Uint8Array(S);
  for (let b = 0; b < k; b++) for (let r = 0; r <= clue[b]; r++) {
    const id = off[b] + r;
    if (r === 0) t0[id] = id; else if (r === clue[b]) t0[id] = b + 1 < k ? off[b + 1] : s;
    if (r < clue[b]) t1[id] = id + 1;
  }
  t0[s] = s; ac[s] = 1;
  if (k > 0) ac[off[k - 1] + clue[k - 1]] = 1; else ac[0] = 1;
  return { S, t0, t1, ac };
}

class Solver {
  constructor(p) {
    this.p = p; this.W = p.w; this.H = p.h;
    this.rL = p.rows.map(buildLine); this.cL = p.cols.map(buildLine);
    this.work = 0;
    const mN = Math.max(p.w, p.h), mS = Math.max(...this.rL.map(l => l.S), ...this.cL.map(l => l.S));
    const z = (mN + 1) * mS;
    this.fb = new Uint8Array(z); this.bb = new Uint8Array(z);
    this.fw = new Float64Array(z); this.bw = new Float64Array(z);
    this.act = new Int32Array(z); this.actN = new Int32Array(mN + 1);
    this.cells = new Int32Array(mN);
    this.can1 = new Uint8Array(mN); this.can0 = new Uint8Array(mN);
    this.lout = new Float64Array(mN); this.lin = new Float64Array(mN);
    this.w1 = new Float64Array(mN); this.w0 = new Float64Array(mN);
    const N = p.w * p.h;
    this.grid = new Int8Array(N); this.lvl = new Int32Array(N).fill(-1);
    this.trail = new Int32Array(N); this.tlen = 0; this.tpos = new Int32Array(N).fill(-1);
    this.rLine = new Int32Array(N).fill(-1); this.rCl = new Int32Array(N).fill(-1);
    this.rList = new Array(N).fill(null);
    this.inq = new Uint8Array(p.h + p.w); this.queue = []; this.pending = [];
    this.clauses = []; this.watches = Array.from({ length: N }, () => []);
    this.seen = new Int32Array(N); this.stamp = 0;
    this.rRes = new Float64Array(p.h); this.cRes = new Float64Array(p.w); this.bpMark = 0;
    this.cRow = new Int32Array(N); this.cCol = new Int32Array(N);
    for (let i = 0; i < N; i++) { this.cRow[i] = (i / p.w) | 0; this.cCol[i] = i % p.w; }
    this.lineVer = new Int32Array(p.h + p.w);
    this.lcCache = new Float64Array(p.h + p.w); this.lcVer = new Int32Array(p.h + p.w).fill(-1);
    this.best = { t: -1, g: null, Lr: null, Lc: null };
  }
  assign(c, v, lv) {
    this.grid[c] = v; this.lvl[c] = lv; this.tpos[c] = this.tlen; this.trail[this.tlen++] = c;
    this.rLine[c] = -1; this.rCl[c] = -1; this.rList[c] = null; this.pending.push(c);
    this.lineVer[this.cRow[c]]++; this.lineVer[this.H + this.cCol[c]]++;
  }
  undoTo(m) { while (this.tlen > m) { const c = this.trail[--this.tlen]; this.grid[c] = 0; this.lvl[c] = -1; this.tpos[c] = -1; this.lineVer[this.cRow[c]]++; this.lineVer[this.H + this.cCol[c]]++; } }
  clrFb(n, S) { for (let i = 0; i <= n; i++) { const b = i * S; for (let a = 0; a < this.actN[i]; a++) this.fb[b + this.act[b + a]] = 0; } }

  lineBool(L, cells, n) {
    const g = this.grid, { S, t0, t1, ac } = L, fb = this.fb, bb = this.bb, act = this.act, actN = this.actN;
    this.work += (n * S) >> 6;
    act[0] = 0; actN[0] = 1; fb[0] = 1;
    for (let i = 0; i < n; i++) {
      const v = g[cells[i]], b = i * S, nb = (i + 1) * S;
      let cnt = 0;
      for (let a = 0; a < actN[i]; a++) {
        const s = act[b + a];
        if (v !== 1 && t0[s] >= 0 && !fb[nb + t0[s]]) { fb[nb + t0[s]] = 1; act[nb + cnt++] = t0[s]; }
        if (v !== 2 && t1[s] >= 0 && !fb[nb + t1[s]]) { fb[nb + t1[s]] = 1; act[nb + cnt++] = t1[s]; }
      }
      actN[i + 1] = cnt;
      if (!cnt) { this.clrFb(n, S); return false; }
    }
    const nb = n * S;
    let any = false;
    for (let a = 0; a < actN[n]; a++) { const s = act[nb + a]; if (ac[s]) { bb[nb + s] = 1; any = true; } }
    if (!any) { this.clrFb(n, S); return false; }
    for (let i = n - 1; i >= 0; i--) {
      const v = g[cells[i]], b = i * S, nx = (i + 1) * S;
      for (let a = 0; a < actN[i]; a++) {
        const s = act[b + a];
        bb[b + s] = (v !== 1 && t0[s] >= 0 && bb[nx + t0[s]]) || (v !== 2 && t1[s] >= 0 && bb[nx + t1[s]]) ? 1 : 0;
      }
    }
    for (let i = 0; i < n; i++) {
      const v = g[cells[i]], b = i * S, nx = (i + 1) * S;
      let c1 = 0, c0 = 0;
      for (let a = 0; a < actN[i]; a++) {
        const s = act[b + a];
        if (!bb[b + s]) continue;
        if (t1[s] >= 0 && bb[nx + t1[s]]) c1 = 1;
        if (t0[s] >= 0 && bb[nx + t0[s]]) c0 = 1;
        if (c1 && c0) break;
      }
      this.can1[i] = v === 2 ? 0 : c1; this.can0[i] = v === 1 ? 0 : c0;
    }
    for (let i = 0; i <= n; i++) { const b = i * S; for (let a = 0; a < actN[i]; a++) { fb[b + act[b + a]] = 0; bb[b + act[b + a]] = 0; } }
    return true;
  }

  lineBP(L, cells, n) {
    const g = this.grid, { S, t0, t1, ac } = L, fw = this.fw, bw = this.bw, act = this.act, actN = this.actN, seen = this.fb;
    this.work += (n * S) >> 6;
    const lin = this.lin, w1a = this.w1, w0a = this.w0;
    for (let i = 0; i < n; i++) {
      const v = g[cells[i]];
      if (v === 1) { w1a[i] = 1; w0a[i] = 0; }
      else if (v === 2) { w1a[i] = 0; w0a[i] = 1; }
      else { const x = lin[i]; const s = SIGT[x <= -30 ? 0 : x >= 30 ? 6000 : ((x + 30) * 100) | 0]; w1a[i] = s; w0a[i] = 1 - s; }
    }
    act[0] = 0; actN[0] = 1; fw[0] = 1; seen[0] = 1;
    for (let i = 0; i < n; i++) {
      const b = i * S, nb = (i + 1) * S;
      let cnt = 0, sum = 0;
      for (let a = 0; a < actN[i]; a++) {
        const s = act[b + a], f = fw[b + s];
        if (!f) continue;
        if (w0a[i] > 0 && t0[s] >= 0) { const ns = t0[s]; if (!seen[nb + ns]) { seen[nb + ns] = 1; act[nb + cnt++] = ns; fw[nb + ns] = 0; } fw[nb + ns] += f * w0a[i]; }
        if (w1a[i] > 0 && t1[s] >= 0) { const ns = t1[s]; if (!seen[nb + ns]) { seen[nb + ns] = 1; act[nb + cnt++] = ns; fw[nb + ns] = 0; } fw[nb + ns] += f * w1a[i]; }
      }
      actN[i + 1] = cnt;
      if (!cnt) { this.clrFb(n, S); return false; }
      for (let a = 0; a < cnt; a++) sum += fw[nb + act[nb + a]];
      if (sum > 0) { const iv = 1 / sum; for (let a = 0; a < cnt; a++) fw[nb + act[nb + a]] *= iv; }
    }
    const nb = n * S;
    let any = false;
    for (let a = 0; a < actN[n]; a++) { const s = act[nb + a]; bw[nb + s] = ac[s] ? 1 : 0; if (ac[s]) any = true; }
    if (!any) { this.clrFb(n, S); return false; }
    for (let i = n - 1; i >= 0; i--) {
      const b = i * S, nx = (i + 1) * S;
      let sum = 0;
      for (let a = 0; a < actN[i]; a++) {
        const s = act[b + a];
        let val = 0;
        if (w0a[i] > 0 && t0[s] >= 0) val += w0a[i] * bw[nx + t0[s]];
        if (w1a[i] > 0 && t1[s] >= 0) val += w1a[i] * bw[nx + t1[s]];
        bw[b + s] = val; sum += val;
      }
      if (sum > 0) { const iv = 1 / sum; for (let a = 0; a < actN[i]; a++) bw[b + act[b + a]] *= iv; }
    }
    for (let i = 0; i < n; i++) {
      const b = i * S, nx = (i + 1) * S;
      let p1 = 0, p0 = 0;
      for (let a = 0; a < actN[i]; a++) {
        const s = act[b + a], f = fw[b + s];
        if (!f) continue;
        if (t1[s] >= 0) p1 += f * w1a[i] * bw[nx + t1[s]];
        if (t0[s] >= 0) p0 += f * w0a[i] * bw[nx + t0[s]];
      }
      let lo;
      if (p1 <= 0) lo = -30; else if (p0 <= 0) lo = 30;
      else { const z = (p1 - p0) / (p1 + p0); lo = 2 * ATHT[z <= -0.999 ? 0 : z >= 0.999 ? 3998 : ((z + 0.999) * 2000) | 0] - lin[i]; }
      this.lout[i] = lo > 30 ? 30 : lo < -30 ? -30 : lo;
    }
    this.clrFb(n, S);
    return true;
  }

  lineCount(L, cells, n) {
    this.work += (n * L.S) >> 6;
    const g = this.grid, { S, t0, t1, ac } = L, fw = this.fw, act = this.act, actN = this.actN, seen = this.fb;
    act[0] = 0; actN[0] = 1; fw[0] = 1; seen[0] = 1;
    let ls = 0;
    for (let i = 0; i < n; i++) {
      const v = g[cells[i]], b = i * S, nb = (i + 1) * S;
      let cnt = 0, sum = 0;
      for (let a = 0; a < actN[i]; a++) {
        const s = act[b + a], f = fw[b + s];
        if (v !== 1 && t0[s] >= 0) { const ns = t0[s]; if (!seen[nb + ns]) { seen[nb + ns] = 1; act[nb + cnt++] = ns; fw[nb + ns] = 0; } fw[nb + ns] += f; }
        if (v !== 2 && t1[s] >= 0) { const ns = t1[s]; if (!seen[nb + ns]) { seen[nb + ns] = 1; act[nb + cnt++] = ns; fw[nb + ns] = 0; } fw[nb + ns] += f; }
      }
      actN[i + 1] = cnt;
      if (!cnt) { this.clrFb(n, S); return -Infinity; }
      for (let a = 0; a < cnt; a++) sum += fw[nb + act[nb + a]];
      ls += Math.log(sum);
      const iv = 1 / sum;
      for (let a = 0; a < cnt; a++) fw[nb + act[nb + a]] *= iv;
    }
    let tot = 0;
    for (let a = 0; a < actN[n]; a++) { const s = act[n * S + a]; if (ac[s]) tot += fw[n * S + s]; }
    this.clrFb(n, S);
    return tot > 0 ? ls + Math.log(tot) : -Infinity;
  }

  placements(L, cells, n, cap) {
    this.work += (n * L.S) >> 5;
    const g = this.grid, { S, t0, t1, ac } = L, fb = this.fb, bb = this.bb;
    fb.fill(0, 0, (n + 1) * S); bb.fill(0, 0, (n + 1) * S);
    fb[0] = 1;
    for (let i = 0; i < n; i++) {
      const v = g[cells[i]], b = i * S, nb = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        if (!fb[b + s]) continue;
        if (v !== 1 && t0[s] >= 0) fb[nb + t0[s]] = 1;
        if (v !== 2 && t1[s] >= 0) fb[nb + t1[s]] = 1;
      }
    }
    for (let s = 0; s < S; s++) if (ac[s]) bb[n * S + s] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const v = g[cells[i]], b = i * S, nx = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        if (v !== 1 && t0[s] >= 0 && bb[nx + t0[s]]) bb[b + s] = 1;
        else if (v !== 2 && t1[s] >= 0 && bb[nx + t1[s]]) bb[b + s] = 1;
      }
    }
    const out = [], cur = new Int8Array(n);
    const rec = (i, s) => {
      if (out.length >= cap) return;
      if (i === n) { if (ac[s]) out.push(cur.slice()); return; }
      const v = g[cells[i]], nx = (i + 1) * S;
      if (v !== 2 && t1[s] >= 0 && bb[nx + t1[s]]) { cur[i] = 1; rec(i + 1, t1[s]); }
      if (v !== 1 && t0[s] >= 0 && bb[nx + t0[s]]) { cur[i] = 2; rec(i + 1, t0[s]); }
    };
    rec(0, 0);
    this.work += (out.length * n) >> 2;
    fb.fill(0, 0, (n + 1) * S); bb.fill(0, 0, (n + 1) * S);
    return out;
  }

  rowCells(y) { const W = this.W, c = this.cells; for (let x = 0; x < W; x++) c[x] = y * W + x; return W; }
  colCells(x) { const W = this.W, c = this.cells; for (let y = 0; y < this.H; y++) c[y] = y * W + x; return this.H; }
  lineCellsOf(id) {
    const n = id < this.H ? this.rowCells(id) : this.colCells(id - this.H);
    return Array.from(this.cells.slice(0, n));
  }

  processWatches(c, push) {
    const g = this.grid, v = g[c], wl = this.watches[c];
    if (!wl.length) return -1;
    const keep = [];
    let conflict = -1;
    for (let wi = 0; wi < wl.length; wi++) {
      const ci = wl[wi];
      if (conflict >= 0) { keep.push(ci); continue; }
      const cl = this.clauses[ci];
      if (cl.length === 1) { keep.push(ci); if ((cl[0] & 1) + 1 === v) conflict = ci; continue; }
      if ((cl[0] >> 1) !== c) { const t = cl[0]; cl[0] = cl[1]; cl[1] = t; }
      if ((cl[0] & 1) + 1 !== v) { keep.push(ci); continue; }
      let replaced = false;
      for (let k = 2; k < cl.length; k++) {
        const lc = cl[k] >> 1, lv = (cl[k] & 1) + 1;
        if (g[lc] === 0 || g[lc] !== lv) { const t = cl[0]; cl[0] = cl[k]; cl[k] = t; this.watches[lc].push(ci); replaced = true; break; }
      }
      if (replaced) continue;
      keep.push(ci);
      const oc = cl[1] >> 1, ov = (cl[1] & 1) + 1;
      if (g[oc] === 0) {
        let lv2 = 0;
        for (let k = 0; k < cl.length; k++) { const cc = cl[k] >> 1; if (cc !== oc && this.lvl[cc] > lv2) lv2 = this.lvl[cc]; }
        this.assign(oc, 3 - ov, lv2); this.rCl[oc] = ci;
        push(this.cRow[oc]); push(this.H + this.cCol[oc]);
      } else if (g[oc] === ov) conflict = ci;
    }
    this.watches[c] = keep;
    return conflict;
  }

  propagate(dirty) {
    const { W, H, grid, lvl, inq, queue } = this;
    queue.length = 0;
    let qh = 0;
    const push = (id) => { if (!inq[id]) { inq[id] = 1; queue.push(id); } };
    if (dirty) for (const d of dirty) push(d); else for (let i = 0; i < H + W; i++) push(i);
    const cells = this.cells;
    const clearInq = () => { for (let i = qh; i < queue.length; i++) inq[queue[i]] = 0; };
    while (true) {
      while (this.pending.length) {
        this.work += 4;
        const c = this.pending.pop();
        if (grid[c] === 0) continue;
        const ci = this.processWatches(c, push);
        if (ci >= 0) { clearInq(); return { st: 'contra', confClause: ci }; }
      }
      if (qh >= queue.length) break;
      const id = queue[qh++]; inq[id] = 0;
      let n, L;
      if (id < H) { n = this.rowCells(id); L = this.rL[id]; } else { n = this.colCells(id - H); L = this.cL[id - H]; }
      if (!this.lineBool(L, cells, n)) { clearInq(); return { st: 'contra', confLine: id }; }
      let ll = 0;
      for (let i = 0; i < n; i++) { const c = cells[i]; if (grid[c] !== 0 && lvl[c] > ll) ll = lvl[c]; }
      for (let i = 0; i < n; i++) {
        const c = cells[i];
        if (grid[c] !== 0) continue;
        if (!this.can1[i] && !this.can0[i]) { clearInq(); return { st: 'contra', confLine: id }; }
        if (!this.can1[i]) { this.assign(c, 2, ll); this.rLine[c] = id; push(H + this.cCol[c]); if (id >= H) push(this.cRow[c]); }
        else if (!this.can0[i]) { this.assign(c, 1, ll); this.rLine[c] = id; push(H + this.cCol[c]); if (id >= H) push(this.cRow[c]); }
      }
    }
    return { st: this.tlen === grid.length ? 'solved' : 'stuck' };
  }

  bp(Lr, Lc, maxSweeps, damp, eps) {
    const { W, H, grid } = this, cells = this.cells;
    for (let sw = 0; sw < maxSweeps; sw++) {
      let delta = 0;
      for (let y = 0; y < H; y++) {
        const n = this.rowCells(y);
        for (let i = 0; i < n; i++) this.lin[i] = Lc[cells[i]];
        if (!this.lineBP(this.rL[y], cells, n)) return false;
        for (let i = 0; i < n; i++) {
          const c = cells[i];
          if (grid[c] !== 0) continue;
          const nv = Lr[c] * damp + this.lout[i] * (1 - damp);
          const d = Math.abs(nv - Lr[c]); if (d > delta) delta = d;
          Lr[c] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        const n = this.colCells(x);
        for (let i = 0; i < n; i++) this.lin[i] = Lr[cells[i]];
        if (!this.lineBP(this.cL[x], cells, n)) return false;
        for (let i = 0; i < n; i++) {
          const c = cells[i];
          if (grid[c] !== 0) continue;
          const nv = Lc[c] * damp + this.lout[i] * (1 - damp);
          const d = Math.abs(nv - Lc[c]); if (d > delta) delta = d;
          Lc[c] = nv;
        }
      }
      if (delta < eps) break;
    }
    this.rRes.fill(0); this.cRes.fill(0); this.bpMark = this.tlen;
    return true;
  }

  bpRefresh(Lr, Lc, damp, maxUpdates) {
    const { W, H, grid } = this, cells = this.cells;
    for (let t = this.bpMark; t < this.tlen; t++) {
      const c = this.trail[t];
      this.rRes[this.cRow[c]] = 10; this.cRes[this.cCol[c]] = 10;
    }
    this.bpMark = this.tlen;
    let updates = 0;
    while (updates < maxUpdates) {
      let bi = -1, bv = 0.02, isRow = true;
      for (let y = 0; y < H; y++) if (this.rRes[y] > bv) { bv = this.rRes[y]; bi = y; isRow = true; }
      for (let x = 0; x < W; x++) if (this.cRes[x] > bv) { bv = this.cRes[x]; bi = x; isRow = false; }
      if (bi < 0) break;
      updates++;
      if (isRow) {
        this.rRes[bi] = 0;
        const n = this.rowCells(bi);
        for (let i = 0; i < n; i++) this.lin[i] = Lc[cells[i]];
        if (!this.lineBP(this.rL[bi], cells, n)) return false;
        for (let i = 0; i < n; i++) {
          const c = cells[i];
          if (grid[c] !== 0) continue;
          const nv = Lr[c] * damp + this.lout[i] * (1 - damp);
          const d = Math.abs(nv - Lr[c]);
          Lr[c] = nv;
          if (d > this.cRes[this.cCol[c]]) this.cRes[this.cCol[c]] = d;
        }
      } else {
        this.cRes[bi] = 0;
        const n = this.colCells(bi);
        for (let i = 0; i < n; i++) this.lin[i] = Lr[cells[i]];
        if (!this.lineBP(this.cL[bi], cells, n)) return false;
        for (let i = 0; i < n; i++) {
          const c = cells[i];
          if (grid[c] !== 0) continue;
          const nv = Lc[c] * damp + this.lout[i] * (1 - damp);
          const d = Math.abs(nv - Lc[c]);
          Lc[c] = nv;
          if (d > this.rRes[this.cRow[c]]) this.rRes[this.cRow[c]] = d;
        }
      }
    }
    return true;
  }

  reasonCellsOf(c) {
    if (this.rCl[c] >= 0) {
      const cl = this.clauses[this.rCl[c]], out = [];
      for (let k = 0; k < cl.length; k++) { const cc = cl[k] >> 1; if (cc !== c) out.push(cc); }
      return out;
    }
    if (this.rList[c]) return this.rList[c];
    if (this.rLine[c] >= 0) {
      const tp = this.tpos[c];
      return this.lineCellsOf(this.rLine[c]).filter(cc => cc !== c && this.grid[cc] !== 0 && this.tpos[cc] < tp);
    }
    return [];
  }

  analyze(conf, depth) {
    this.work += 300 + (this.tlen >> 2);
    if (depth === 0) return null;
    const { grid, lvl, trail } = this, stamp = ++this.stamp, seen = this.seen;
    const learnt = [];
    let pathC = 0;
    let confl = conf.confCells ? conf.confCells.slice()
      : conf.confClause !== undefined ? Array.from(this.clauses[conf.confClause], l => l >> 1)
      : this.lineCellsOf(conf.confLine).filter(c => grid[c] !== 0);
    let idx = this.tlen - 1, p = -1;
    while (true) {
      for (const c of confl) {
        if (seen[c] === stamp || lvl[c] === 0 || grid[c] === 0) continue;
        seen[c] = stamp;
        if (lvl[c] >= depth) pathC++; else learnt.push(c);
      }
      while (idx >= 0 && seen[trail[idx]] !== stamp) idx--;
      if (idx < 0) return null;
      p = trail[idx]; idx--;
      seen[p] = 0; pathC--;
      if (pathC <= 0) break;
      confl = this.reasonCellsOf(p);
    }
    let bj = 0, bjCell = -1;
    for (const c of learnt) if (lvl[c] > bj) { bj = lvl[c]; bjCell = c; }
    const lits = new Int32Array(learnt.length + 1);
    lits[0] = p * 2 + (grid[p] - 1);
    let w = 1;
    if (bjCell >= 0) lits[w++] = bjCell * 2 + (grid[bjCell] - 1);
    for (const c of learnt) if (c !== bjCell) lits[w++] = c * 2 + (grid[c] - 1);
    return { lits, uip: p, bj };
  }

  addClause(lits) {
    const ci = this.clauses.length;
    this.clauses.push(lits);
    this.watches[lits[0] >> 1].push(ci);
    if (lits.length > 1) this.watches[lits[1] >> 1].push(ci);
    return ci;
  }

  depOf(c, mark, memo) {
    this.work += 40;
    if (memo.has(c)) return memo.get(c);
    const out = new Set();
    memo.set(c, out);
    for (const rc of this.reasonCellsOf(c)) {
      if (this.tpos[rc] >= mark) { for (const d of this.depOf(rc, mark, memo)) out.add(d); }
      else if (this.grid[rc] !== 0) out.add(rc);
    }
    return out;
  }

  probe(Lr, Lc, maxCells, depth) {
    const { W, H, grid } = this;
    const cands = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === 0) cands.push(i);
    cands.sort((a, b) => Math.abs(Lr[b] + Lc[b]) - Math.abs(Lr[a] + Lc[a]));
    let progress = false;
    const virt = depth + 1;
    for (const c of cands.slice(0, maxCells)) {
      if (grid[c] !== 0) continue;
      const pref = (Lr[c] + Lc[c]) >= 0 ? 1 : 2, alt = pref === 1 ? 2 : 1;
      const trials = [];
      for (const v of [pref, alt]) {
        const mark = this.tlen;
        this.assign(c, v, virt);
        const r = this.propagate([this.cRow[c], H + this.cCol[c]]);
        const assigned = [];
        for (let t = mark; t < this.tlen; t++) assigned.push(this.trail[t]);
        const vals = assigned.map(cc => grid[cc]);
        let dep = null, confDep = null;
        if (r.st === 'contra') {
          const confCells = r.confClause !== undefined
            ? Array.from(this.clauses[r.confClause], l => l >> 1)
            : this.lineCellsOf(r.confLine).filter(cc => grid[cc] !== 0);
          const memo = new Map();
          confDep = new Set();
          for (const cc of confCells) {
            if (cc === c) continue;
            if (this.tpos[cc] >= mark) { for (const d of this.depOf(cc, mark, memo)) if (d !== c) confDep.add(d); }
            else if (grid[cc] !== 0) confDep.add(cc);
          }
        } else {
          dep = new Map();
          for (const cc of assigned) if (cc !== c) { this.work += 20; dep.set(cc, this.reasonCellsOf(cc)); }
        }
        trials.push({ v, st: r.st, assigned, vals, dep, confDep });
        this.undoTo(mark);
        if (r.st === 'solved') {
          this.assign(c, v, depth);
          this.propagate([this.cRow[c], H + this.cCol[c]]);
          return { st: 'solved' };
        }
      }
      const [r1, r2] = trials;
      if (r1.st === 'contra' && r2.st === 'contra') {
        return { st: 'contraCells', confCells: [...new Set([...r1.confDep, ...r2.confDep])] };
      }
      if (r1.st === 'contra' || r2.st === 'contra') {
        const bad = r1.st === 'contra' ? r1 : r2;
        const deps = [...bad.confDep];
        let lv = 0;
        for (const d of deps) if (this.lvl[d] > lv) lv = this.lvl[d];
        this.assign(c, r1.st === 'contra' ? alt : pref, lv);
        this.rList[c] = deps;
        const r = this.propagate([this.cRow[c], H + this.cCol[c]]);
        if (r.st !== 'stuck') return r;
        progress = true;
        continue;
      }
      const map2 = new Map();
      r2.assigned.forEach((cc, i) => map2.set(cc, r2.vals[i]));
      const depFrom = (trial, cc) => {
        const tset = new Set(trial.assigned);
        const memo = new Map();
        const walk = (x) => {
          this.work += 10;
          if (memo.has(x)) return memo.get(x);
          const out = new Set();
          memo.set(x, out);
          for (const rc of trial.dep.get(x) || []) {
            if (rc === c) continue;
            if (tset.has(rc)) { for (const d of walk(rc)) out.add(d); }
            else out.add(rc);
          }
          return out;
        };
        return walk(cc);
      };
      let agreed = false;
      const dl = [];
      r1.assigned.forEach((cc, i) => {
        if (grid[cc] === 0 && map2.get(cc) === r1.vals[i]) {
          const deps = [...new Set([...depFrom(r1, cc), ...depFrom(r2, cc)])].filter(d => d !== cc);
          let lv = 0;
          for (const d of deps) if (this.lvl[d] > lv) lv = this.lvl[d];
          this.assign(cc, r1.vals[i], lv);
          this.rList[cc] = deps;
          dl.push(this.cRow[cc], H + this.cCol[cc]);
          agreed = true;
        }
      });
      if (agreed) {
        progress = true;
        const r = this.propagate(dl);
        if (r.st !== 'stuck') return r;
      }
    }
    return { st: progress ? 'progress' : 'stuck' };
  }

  minLine() {
    const { W, H, grid } = this, cells = this.cells;
    let best = null;
    for (let y = 0; y < H; y++) {
      let has = false;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === 0) { has = true; break; }
      if (!has) continue;
      if (this.lcVer[y] !== this.lineVer[y]) { this.lcCache[y] = this.lineCount(this.rL[y], cells, this.rowCells(y)); this.lcVer[y] = this.lineVer[y]; }
      const lc = this.lcCache[y];
      if (!best || lc < best.lc) best = { lc, id: y, isRow: true };
    }
    for (let x = 0; x < W; x++) {
      let has = false;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === 0) { has = true; break; }
      if (!has) continue;
      const id = H + x;
      if (this.lcVer[id] !== this.lineVer[id]) { this.lcCache[id] = this.lineCount(this.cL[x], cells, this.colCells(x)); this.lcVer[id] = this.lineVer[id]; }
      const lc = this.lcCache[id];
      if (!best || lc < best.lc) best = { lc, id: x, isRow: false };
    }
    return best;
  }

  solve(budget) {
    const luby = (i) => { let k = 1; while ((1 << k) - 1 < i) k++; return i === (1 << k) - 1 ? 1 << (k - 1) : luby(i - (1 << (k - 1)) + 1); };
    for (let ai = 1; ai <= 40; ai++) {
      const P = {
        tend: [220, 160, 300, 180][ai % 4],
        damp: [0.5, 0.4, 0.55, 0.35][ai % 4],
        thresh: [12, 16, 9, 20][ai % 4],
        batch: [8, 5, 12, 4][ai % 4],
        jitter: ai === 1 ? 0 : [0.7, 1.2, 0.5, 1.8][ai % 4],
        seed: ai * 31 + 7,
        workCap: ai === 1 ? 11000000 : 3000000 * luby(ai),
      };
      if (this.attempt(P, budget)) return true;
      if (this.work > budget) break;
    }
    return false;
  }

  attempt(P, budget) {
    const { W, H } = this, N = W * H;
    const cap = Math.min(budget, this.work + P.workCap);
    this.undoTo(0);
    this.pending.length = 0;
    for (let ci = 0; ci < this.clauses.length; ci++) {
      const cl = this.clauses[ci];
      let un = -1, unV = 0, allF = true;
      for (let k = 0; k < cl.length; k++) {
        const cc = cl[k] >> 1, vv = (cl[k] & 1) + 1;
        if (this.grid[cc] === 0) { if (un >= 0) { allF = false; break; } un = cc; unV = vv; }
        else if (this.grid[cc] !== vv) { allF = false; break; }
      }
      if (allF && un >= 0) { this.assign(un, 3 - unV, 0); this.rCl[un] = ci; }
    }
    let Lr = new Float64Array(N), Lc = new Float64Array(N);
    if (P.jitter > 0) {
      let seed = P.seed * 2654435761 >>> 0;
      const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
      for (let i = 0; i < N; i++) { Lr[i] = (rnd() - 0.5) * 2 * P.jitter; Lc[i] = (rnd() - 0.5) * 2 * P.jitter; }
    }
    let r = this.propagate(null);
    if (r.st === 'solved') return true;
    if (r.st === 'contra') return false;
    const frames = [];
    let firstBp = true, dirty = [];
    const decide = (cell, pref, extra) => {
      frames.push({ cell, mark: this.tlen, ...extra });
      this.assign(cell, pref, frames.length);
      dirty = [this.cRow[cell], H + this.cCol[cell]];
    };
    const handleConflict = (conf) => {
      const depth = frames.length;
      if (depth === 0) return false;
      const an = this.analyze(conf, depth);
      if (!an) return false;
      let ci = -1;
      if (this.clauses.length < 8000) ci = this.addClause(an.lits);
      while (frames.length > an.bj) { const f = frames.pop(); this.undoTo(f.mark); }
      this.assign(an.uip, 3 - ((an.lits[0] & 1) + 1), an.bj);
      if (ci >= 0) this.rCl[an.uip] = ci; else this.rList[an.uip] = Array.from(an.lits.slice(1), l => l >> 1);
      dirty = [this.cRow[an.uip], H + this.cCol[an.uip]];
      const bf = frames[an.bj - 1];
      if (bf && bf.Lr) { Lr = bf.Lr.slice(); Lc = bf.Lc.slice(); }
      this.rRes.fill(1); this.cRes.fill(1); this.bpMark = this.tlen;
      return true;
    };
    const conflictOf = (res) => res.st === 'contraCells' ? { confCells: res.confCells } : res;
    let iter = 0;
    while (true) {
      if (this.work > cap || ++iter > 400000) return false;
      r = this.propagate(dirty);
      dirty = [];
      if (r.st === 'solved') return true;
      if (r.st === 'contra') { if (!handleConflict(r)) return false; continue; }
      if (this.tlen > this.best.t) this.best = { t: this.tlen, g: this.grid.slice(), Lr: Lr.slice(), Lc: Lc.slice() };
      const unk = N - this.tlen;
      if (unk > P.tend) {
        if (firstBp) {
          if (!this.bp(Lr, Lc, 40, P.damp, 0.03)) return false;
          firstBp = false;
        } else if (!this.bpRefresh(Lr, Lc, P.damp, 600)) return false;
        let bc = -1, bb = -1;
        const conf = [];
        for (let i = 0; i < N; i++) {
          if (this.grid[i] !== 0) continue;
          const b = Lr[i] + Lc[i];
          if (Math.abs(b) > bb) { bb = Math.abs(b); bc = i; }
          if (Math.abs(b) >= P.thresh) conf.push(i);
        }
        if (bc < 0) return false;
        if (bb < 8) {
          const pr = this.probe(Lr, Lc, 8, frames.length);
          if (pr.st === 'solved') return true;
          if (pr.st === 'contra' || pr.st === 'contraCells') { if (!handleConflict(conflictOf(pr))) return false; continue; }
          if (pr.st === 'progress') { dirty = []; continue; }
        }
        conf.sort((a, b) => Math.abs(Lr[b] + Lc[b]) - Math.abs(Lr[a] + Lc[a]));
        const batch = conf.length ? conf.slice(0, P.batch) : [bc];
        let first = true, dead = false;
        for (const c of batch) {
          if (this.grid[c] !== 0) continue;
          decide(c, (Lr[c] + Lc[c]) >= 0 ? 1 : 2, first ? { Lr: Lr.slice(), Lc: Lc.slice() } : {});
          first = false;
          r = this.propagate(dirty);
          dirty = [];
          if (r.st === 'solved') return true;
          if (r.st === 'contra') { if (!handleConflict(r)) return false; dead = true; break; }
          if (this.work > cap) return false;
        }
        if (dead) continue;
      } else {
        const pr = this.probe(Lr, Lc, unk <= 130 ? 100000 : 48, frames.length);
        if (pr.st === 'solved') return true;
        if (pr.st === 'contra' || pr.st === 'contraCells') { if (!handleConflict(conflictOf(pr))) return false; continue; }
        if (pr.st === 'progress') { dirty = []; continue; }
        const ml = this.minLine();
        if (!ml) return false;
        const n = ml.isRow ? this.rowCells(ml.id) : this.colCells(ml.id);
        const L = ml.isRow ? this.rL[ml.id] : this.cL[ml.id];
        const pls = this.placements(L, this.cells, n, 64);
        let bc = -1;
        if (pls.length > 1 && pls.length < 64) {
          let bestScore = Infinity;
          for (let i = 0; i < n; i++) {
            const c = this.cells[i];
            if (this.grid[c] !== 0) continue;
            let ones = 0;
            for (const pl of pls) if (pl[i] === 1) ones++;
            const score = Math.abs(ones / pls.length - 0.5);
            if (score < bestScore) { bestScore = score; bc = c; }
          }
        }
        if (bc < 0) {
          let bb = Infinity;
          for (let i = 0; i < n; i++) {
            const c = this.cells[i];
            if (this.grid[c] !== 0) continue;
            const b = Math.abs(Lr[c] + Lc[c]);
            if (b < bb) { bb = b; bc = c; }
          }
        }
        if (bc < 0) return false;
        decide(bc, (Lr[bc] + Lc[bc]) >= 0 ? 1 : 2, {});
      }
    }
  }

  outputGrid() {
    if (this.tlen === this.grid.length) return this.grid;
    const g = this.best.g ? this.best.g.slice() : new Int8Array(this.grid.length);
    const { Lr, Lc } = this.best;
    for (let i = 0; i < g.length; i++) if (g[i] === 0) g[i] = Lr && (Lr[i] + Lc[i]) >= 0 ? 1 : 2;
    return g;
  }
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map(id => parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
const GLOBAL_CAP = 15000000;
let used = 0;
const results = new Array(ids.length).fill(null);
const solvers = puzzles.map(p => new Solver(p));
const order = ids.map((_, k) => k).sort((a, b) => puzzles[a].w * puzzles[a].h - puzzles[b].w * puzzles[b].h);
for (const k of order) {
  const N = puzzles[k].w * puzzles[k].h;
  const tier = N <= 900 ? 500000 : N <= 2600 ? 1800000 : 6000000;
  const capK = Math.max(150000, Math.min(tier, GLOBAL_CAP - used));
  const before = solvers[k].work;
  results[k] = solvers[k].solve(before + capK);
  used += solvers[k].work - before;
}
for (let round = 0; round < 3; round++) {
  const unsolved = order.filter(k => !results[k]).reverse();
  if (!unsolved.length) break;
  let progressed = false;
  for (let ui = 0; ui < unsolved.length; ui++) {
    const k = unsolved[ui];
    const left = GLOBAL_CAP - used;
    if (left <= 100000) break;
    const share = Math.min(7000000, left - 300000 * (unsolved.length - ui - 1));
    if (share <= 50000) continue;
    const before = solvers[k].work;
    results[k] = solvers[k].solve(before + share);
    used += solvers[k].work - before;
    progressed = true;
  }
  if (!progressed) break;
}
for (let k = 0; k < ids.length; k++) {
  const p = puzzles[k], g = solvers[k].outputGrid();
  const rows = [];
  for (let y = 0; y < p.h; y++) {
    let s = '';
    for (let x = 0; x < p.w; x++) s += g[y * p.w + x] === 1 ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, ids[k]), { recursive: true });
  writeFileSync(join(O, ids[k], 'solution.txt'), rows.join('\n') + '\n');
}
