import * as fs from "node:fs";
import * as path from "node:path";

// Nonogram solver: exact DP line solving + propagation + probing + DFS.
// Deterministic: no clock, no randomness. Work budgets are counted in
// propagation steps and search nodes, never in wall time.
// Grid cells: -1 unknown, 0 empty, 1 filled.

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || "/output";

// Work budgets (per puzzle). Tuned so 10 practice puzzles finish well
// under the 60s wall budget on 1 CPU.
const MAX_PROPAGATIONS = 80000;
const MAX_PROBE_ROUNDS = 12;
const MAX_PROBE_STEPS = 10000;
const MAX_DFS_NODES = 500;
const MAX_PLACEMENTS = 256;
const MAX_PROBE_CELLS_PER_ROUND = 100000;

type Clues = number[][];

interface Puzzle {
  id: string;
  w: number;
  h: number;
  rows: Clues;
  cols: Clues;
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.split(/\r?\n/).filter((l) => l.length > 0);
  const dims = lines[0].trim().split(/\s+/).map(Number);
  const w = dims[0];
  const h = dims[1];
  const rows: Clues = [];
  const cols: Clues = [];
  for (let r = 0; r < h; r++) {
    const parts = lines[1 + r].trim().split(/\s+/).map(Number);
    rows.push(parts.length === 1 && parts[0] === 0 ? [] : parts);
  }
  for (let c = 0; c < w; c++) {
    const parts = lines[1 + h + c].trim().split(/\s+/).map(Number);
    cols.push(parts.length === 1 && parts[0] === 0 ? [] : parts);
  }
  return { id, w, h, rows, cols };
}

class Solver {
  w: number;
  h: number;
  rows: Clues;
  cols: Clues;
  grid: Int8Array;
  propagations = 0;
  lineSolves = 0;
  probeSteps = 0;
  dfsNodes = 0;
  budgetHit = false;
  // Reusable scratch buffers for the line DP.
  lineBuf: Int8Array;
  lineA: Uint8Array;
  lineB: Uint8Array;
  cntBuf: Int32Array;
  diffBuf: Int32Array;
  forcedBuf: Int8Array;
  filledPref: Int32Array;
  emptyPref: Int32Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  rdBuf: Uint8Array;
  cdBuf: Uint8Array;

  constructor(p: Puzzle) {
    this.w = p.w;
    this.h = p.h;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(p.w * p.h);
    this.grid.fill(-1);
    const maxN = Math.max(p.w, p.h);
    let maxM = 0;
    for (const c of p.rows) if (c.length > maxM) maxM = c.length;
    for (const c of p.cols) if (c.length > maxM) maxM = c.length;
    this.lineBuf = new Int8Array(maxN);
    this.lineA = new Uint8Array((maxM + 1) * (maxN + 1));
    this.lineB = new Uint8Array((maxM + 1) * (maxN + 1));
    this.cntBuf = new Int32Array((maxM + 1) * (maxN + 1));
    this.diffBuf = new Int32Array(maxN + 1);
    this.forcedBuf = new Int8Array(maxN);
    this.filledPref = new Int32Array(maxN + 1);
    this.emptyPref = new Int32Array(maxN + 1);
    this.rowDirty = new Uint8Array(p.h);
    this.colDirty = new Uint8Array(p.w);
    this.rdBuf = new Uint8Array(p.h);
    this.cdBuf = new Uint8Array(p.w);
  }

  isSolved(): boolean {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === -1) return false;
    return true;
  }

  // Forward/backward DP over block placements for the line currently in
  // this.lineBuf (length n, clues). Fills this.lineA / this.lineB.
  // A[i][j]: first i blocks fit inside cells [0, j).
  // B[i][j]: blocks i..m-1 fit inside cells [j, n).
  // Returns false when no placement is consistent with the known cells.
  computeDP(n: number, clues: number[]): boolean {
    const cells = this.lineBuf;
    const m = clues.length;
    const W = n + 1;
    const A = this.lineA;
    const B = this.lineB;
    const filledPref = this.filledPref;
    const emptyPref = this.emptyPref;
    filledPref[0] = 0;
    emptyPref[0] = 0;
    for (let i = 0; i < n; i++) {
      filledPref[i + 1] = filledPref[i] + (cells[i] === 1 ? 1 : 0);
      emptyPref[i + 1] = emptyPref[i] + (cells[i] === 0 ? 1 : 0);
    }
    A[0] = 1;
    for (let j = 1; j <= n; j++) {
      A[j] = cells[j - 1] !== 1 && A[j - 1] ? 1 : 0;
    }
    for (let i = 1; i <= m; i++) A[i * W] = 0;
    for (let i = 0; i < m; i++) B[i * W + n] = 0;
    for (let i = 1; i <= m; i++) {
      const b = clues[i - 1];
      const base = i * W;
      const prev = (i - 1) * W;
      for (let j = 1; j <= n; j++) {
        let v = 0;
        if (cells[j - 1] !== 1 && A[base + j - 1]) v = 1;
        if (j >= b && emptyPref[j] - emptyPref[j - b] === 0) {
          if (i === 1) {
            if (A[j - b]) v = 1;
          } else if (j - b - 1 >= 0 && cells[j - b - 1] !== 1 && A[prev + j - b - 1]) {
            v = 1;
          }
        }
        A[base + j] = v;
      }
    }
    if (!A[m * W + n]) return false;
    B[m * W + n] = 1;
    for (let j = n - 1; j >= 0; j--) {
      B[m * W + j] = cells[j] !== 1 && B[m * W + j + 1] ? 1 : 0;
    }
    for (let i = m - 1; i >= 0; i--) {
      const b = clues[i];
      const base = i * W;
      const next = (i + 1) * W;
      for (let j = n - 1; j >= 0; j--) {
        let v = 0;
        if (cells[j] !== 1 && B[base + j + 1]) v = 1;
        if (j + b <= n && emptyPref[j + b] - emptyPref[j] === 0) {
          if (i === m - 1) {
            if (B[m * W + j + b]) v = 1;
          } else if (j + b < n && cells[j + b] !== 1 && B[next + j + b + 1]) {
            v = 1;
          }
        }
        B[base + j] = v;
      }
    }
    return true;
  }

  // Exact line solver. Writes forced values (-1 = not forced) into
  // this.forcedBuf. Returns false on contradiction. A cell is forced
  // when it takes the same value in every placement consistent with
  // the cells already known. No enumeration of placements: feasible
  // block starts are found with the A/B DP and merged with a
  // difference array, so the cost is O(m*n), not O(n*m*block).
  solveLine(n: number, clues: number[]): boolean {
    this.lineSolves++;
    const cells = this.lineBuf;
    const m = clues.length;
    const W = n + 1;
    const A = this.lineA;
    const B = this.lineB;
    const emptyPref = this.emptyPref;
    if (!this.computeDP(n, clues)) return false;
    const forced = this.forcedBuf;
    const diff = this.diffBuf;
    diff.fill(0, 0, n + 1);
    for (let i = 0; i < m; i++) {
      const b = clues[i];
      for (let s = 0; s + b <= n; s++) {
        if (emptyPref[s + b] - emptyPref[s] !== 0) continue;
        let preOk: boolean;
        if (i === 0) {
          preOk = A[s] === 1;
        } else {
          preOk = s >= 1 && cells[s - 1] !== 1 && A[i * W + s - 1] === 1;
        }
        if (!preOk) continue;
        let sufOk: boolean;
        if (i === m - 1) {
          sufOk = B[m * W + s + b] === 1;
        } else {
          sufOk = s + b < n && cells[s + b] !== 1 && B[(i + 1) * W + s + b + 1] === 1;
        }
        if (!sufOk) continue;
        diff[s]++;
        diff[s + b]--;
      }
    }
    let cover = 0;
    for (let c = 0; c < n; c++) {
      cover += diff[c];
      const canFill = cover > 0;
      let canEmpty = false;
      if (cells[c] !== 1) {
        for (let i = 0; i <= m; i++) {
          if (A[i * W + c] && B[i * W + c + 1]) {
            canEmpty = true;
            break;
          }
        }
      }
      if (!canEmpty && !canFill) return false;
      forced[c] = !canEmpty ? 1 : !canFill ? 0 : -1;
    }
    return true;
  }

  // Fast consistency check for a fully assigned line: its blocks must
  // equal the clues exactly. O(n), no DP.
  lineMatches(n: number, clues: number[]): boolean {
    const cells = this.lineBuf;
    let bi = 0;
    let run = 0;
    for (let c = 0; c < n; c++) {
      if (cells[c] === 1) {
        run++;
      } else if (run > 0) {
        if (bi >= clues.length || clues[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
    if (run > 0) {
      if (bi >= clues.length || clues[bi] !== run) return false;
      bi++;
    }
    return bi === clues.length;
  }

  // Count placements of the line in this.lineBuf consistent with its
  // known cells, capped at cap + 1 (returns cap + 1 when over the cap).
  countPlacements(n: number, clues: number[], cap: number): number {
    const cells = this.lineBuf;
    const m = clues.length;
    const W = n + 1;
    const C = this.cntBuf;
    const emptyPref = this.emptyPref;
    emptyPref[0] = 0;
    for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === 0 ? 1 : 0);
    C[0] = 1;
    for (let j = 1; j <= n; j++) {
      C[j] = cells[j - 1] !== 1 && C[j - 1] ? 1 : 0;
    }
    for (let i = 1; i <= m; i++) {
      const b = clues[i - 1];
      const base = i * W;
      const prev = (i - 1) * W;
      C[base] = 0;
      for (let j = 1; j <= n; j++) {
        let v = cells[j - 1] !== 1 ? C[base + j - 1] : 0;
        if (j >= b && emptyPref[j] - emptyPref[j - b] === 0) {
          if (i === 1) {
            v += C[j - b];
          } else if (j - b - 1 >= 0 && cells[j - b - 1] !== 1) {
            v += C[prev + j - b - 1];
          }
        }
        C[base + j] = v > cap ? cap + 1 : v;
      }
    }
    return C[m * W + n];
  }

  // Enumerate all full placements of the line in this.lineBuf that are
  // consistent with its known cells. Each placement is an Int8Array of
  // 0/1 of length n. Returns null when the count exceeds limit (the
  // enumeration is aborted early). Uses the A/B DP for pruning.
  enumeratePlacements(n: number, clues: number[], limit: number): Int8Array[] | null {
    const cells = this.lineBuf;
    const m = clues.length;
    const W = n + 1;
    const A = this.lineA;
    const B = this.lineB;
    const emptyPref = this.emptyPref;
    const filledPref = this.filledPref;
    if (!this.computeDP(n, clues)) return [];
    const out: Int8Array[] = [];
    const cur = new Int8Array(n);
    let aborted = false;
    const rec = (i: number, minStart: number): void => {
      if (aborted) return;
      // The cell just before minStart is the mandatory separator after
      // the previous block (or nothing when i == 0).
      if (i > 0) cur[minStart - 1] = 0;
      if (i === m) {
        for (let j = minStart; j < n; j++) {
          if (cells[j] === 1) return;
          cur[j] = 0;
        }
        out.push(cur.slice());
        if (out.length > limit) aborted = true;
        return;
      }
      const b = clues[i];
      for (let s = minStart; s + b <= n; s++) {
        if (emptyPref[s + b] - emptyPref[s] !== 0) continue;
        // The gap [minStart, s) sits between the previous block and
        // this one: it must hold no filled cell, or that cell would
        // stay uncovered. (The A DP alone cannot certify this against
        // the prefix actually chosen, so check it directly.)
        if (filledPref[s] - filledPref[minStart] !== 0) continue;
        if (i > 0 && cells[s - 1] === 1) continue;
        let sufOk: boolean;
        if (i === m - 1) {
          sufOk = B[m * W + s + b] === 1;
        } else {
          sufOk = s + b < n && cells[s + b] !== 1 && B[(i + 1) * W + s + b + 1] === 1;
        }
        if (!sufOk) continue;
        for (let j = minStart; j < s; j++) cur[j] = 0;
        for (let j = s; j < s + b; j++) cur[j] = 1;
        rec(i + 1, s + b + 1);
        if (aborted) return;
      }
    };
    rec(0, 0);
    if (aborted) return null;
    return out;
  }

  // Propagate line solving to a fixed point. Returns false on
  // contradiction. rowDirty/colDirty mark lines to (re)check; when
  // both are null, all lines are checked.
  propagate(rowDirtyIn: Uint8Array | null, colDirtyIn: Uint8Array | null): boolean {
    const w = this.w;
    const h = this.h;
    const rowDirty = this.rowDirty;
    const colDirty = this.colDirty;
    if (rowDirtyIn === null || colDirtyIn === null) {
      rowDirty.fill(1);
      colDirty.fill(1);
    } else {
      rowDirty.set(rowDirtyIn);
      colDirty.set(colDirtyIn);
    }
    let changed = true;
    while (changed) {
      changed = false;
      if (this.propagations++ > MAX_PROPAGATIONS) {
        this.budgetHit = true;
        return true;
      }
      for (let r = 0; r < h; r++) {
        if (!rowDirty[r]) continue;
        rowDirty[r] = 0;
        let hasUnknown = false;
        for (let c = 0; c < w; c++) {
          this.lineBuf[c] = this.grid[r * w + c];
          if (this.grid[r * w + c] === -1) hasUnknown = true;
        }
        if (!hasUnknown) {
          if (!this.lineMatches(w, this.rows[r])) return false;
          continue;
        }
        if (!this.solveLine(w, this.rows[r])) return false;
        for (let c = 0; c < w; c++) {
          const f = this.forcedBuf[c];
          if (f !== -1 && this.grid[r * w + c] === -1) {
            this.grid[r * w + c] = f;
            colDirty[c] = 1;
            changed = true;
          }
        }
      }
      for (let c = 0; c < w; c++) {
        if (!colDirty[c]) continue;
        colDirty[c] = 0;
        let hasUnknown = false;
        for (let r = 0; r < h; r++) {
          this.lineBuf[r] = this.grid[r * w + c];
          if (this.grid[r * w + c] === -1) hasUnknown = true;
        }
        if (!hasUnknown) {
          if (!this.lineMatches(h, this.cols[c])) return false;
          continue;
        }
        if (!this.solveLine(h, this.cols[c])) return false;
        for (let r = 0; r < h; r++) {
          const f = this.forcedBuf[r];
          if (f !== -1 && this.grid[r * w + c] === -1) {
            this.grid[r * w + c] = f;
            rowDirty[r] = 1;
            changed = true;
          }
        }
      }
    }
    return true;
  }

  // Dirty masks for a single changed cell (r, c), in reusable buffers.
  singleDirty(r: number, c: number): [Uint8Array, Uint8Array] {
    this.rdBuf.fill(0);
    this.cdBuf.fill(0);
    this.rdBuf[r] = 1;
    this.cdBuf[c] = 1;
    return [this.rdBuf, this.cdBuf];
  }

  // Try assigning cell idx to value v on a scratch copy; propagate.
  // Returns 1 on contradiction, 0 if it propagates cleanly,
  // -1 if the probe work budget ran out.
  tryAssign(idx: number, v: number): number {
    if (this.probeSteps >= MAX_PROBE_STEPS) return -1;
    this.probeSteps++;
    const saved = this.grid.slice();
    this.grid[idx] = v;
    const r = Math.floor(idx / this.w);
    const c = idx % this.w;
    const [rd, cd] = this.singleDirty(r, c);
    const ok = this.propagate(rd, cd);
    this.grid.set(saved);
    if (this.budgetHit) return -1;
    return ok ? 0 : 1;
  }

  // Probing: for unknown cells, test both values; a contradiction fixes
  // the opposite value. Cells are visited in deterministic order:
  // lines with the fewest unknown cells first, then row-major order.
  probe(): boolean {
    const w = this.w;
    const h = this.h;
    for (let round = 0; round < MAX_PROBE_ROUNDS; round++) {
      if (!this.propagate(null, null)) return false;
      if (this.budgetHit) return true;
      if (this.isSolved()) return true;
      if (this.probeSteps >= MAX_PROBE_STEPS || this.budgetHit) return true;
      const rowUnknown = new Int32Array(h);
      const colUnknown = new Int32Array(w);
      for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) {
          if (this.grid[r * w + c] === -1) {
            rowUnknown[r]++;
            colUnknown[c]++;
          }
        }
      }
      const cells: number[] = [];
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] === -1) cells.push(i);
      }
      cells.sort((a, b) => {
        const ra = Math.floor(a / w);
        const ca = a % w;
        const rb = Math.floor(b / w);
        const cb = b % w;
        const sa = rowUnknown[ra] + colUnknown[ca];
        const sb = rowUnknown[rb] + colUnknown[cb];
        if (sa !== sb) return sa - sb;
        return a - b;
      });
      let progress = false;
      let probedThisRound = 0;
      for (const idx of cells) {
        if (this.grid[idx] !== -1) continue;
        if (probedThisRound >= MAX_PROBE_CELLS_PER_ROUND) break;
        probedThisRound++;
        if (this.probeSteps >= MAX_PROBE_STEPS) break;
        const rFill = this.tryAssign(idx, 1);
        if (rFill === 1) {
          this.grid[idx] = 0;
          progress = true;
          const [rd, cd] = this.singleDirty(Math.floor(idx / w), idx % w);
          if (!this.propagate(rd, cd)) return false;
          if (this.budgetHit) return true;
          continue;
        }
        if (rFill === -1) break;
        const rEmpty = this.tryAssign(idx, 0);
        if (rEmpty === 1) {
          this.grid[idx] = 1;
          progress = true;
          const [rd, cd] = this.singleDirty(Math.floor(idx / w), idx % w);
          if (!this.propagate(rd, cd)) return false;
          if (this.budgetHit) return true;
          continue;
        }
        if (rEmpty === -1) break;
      }
      if (!progress) break;
      if (this.isSolved()) return true;
    }
    return true;
  }

  // Count unknown cells per row/col in one pass.
  unknownCounts(): [Int32Array, Int32Array] {
    const w = this.w;
    const h = this.h;
    const ru = new Int32Array(h);
    const cu = new Int32Array(w);
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        if (this.grid[r * w + c] === -1) {
          ru[r]++;
          cu[c]++;
        }
      }
    }
    return [ru, cu];
  }

  // DFS backtracking: branch on whole-line placements. Picks the line
  // (row or column) with the fewest consistent placements (among the
  // most constrained candidates), enumerates its placements, and
  // recurses with propagation at every node. Falls back to single-cell
  // branching when no line enumerates within the placement limit.
  dfs(): boolean {
    if (this.budgetHit) return false;
    if (this.dfsNodes++ > MAX_DFS_NODES) {
      this.budgetHit = true;
      return false;
    }
    if (this.isSolved()) return true;
    const w = this.w;
    const h = this.h;
    const [ru, cu] = this.unknownCounts();
    // Candidate lines ordered by unknown count (ascending), then index.
    type Cand = { isRow: boolean; idx: number; unk: number };
    const cands: Cand[] = [];
    for (let r = 0; r < h; r++) if (ru[r] > 0) cands.push({ isRow: true, idx: r, unk: ru[r] });
    for (let c = 0; c < w; c++) if (cu[c] > 0) cands.push({ isRow: false, idx: c, unk: cu[c] });
    cands.sort((a, b) => (a.unk - b.unk) || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    // Count placements for every line and pick the global minimum:
    // when almost nothing is known, the unknown count does not
    // discriminate lines at all, but the placement count does.
    let bestCand: Cand | null = null;
    let bestCount = Infinity;
    for (const cand of cands) {
      let count: number;
      if (cand.isRow) {
        for (let c = 0; c < w; c++) this.lineBuf[c] = this.grid[cand.idx * w + c];
        count = this.countPlacements(w, this.rows[cand.idx], MAX_PLACEMENTS);
      } else {
        for (let r = 0; r < h; r++) this.lineBuf[r] = this.grid[r * w + cand.idx];
        count = this.countPlacements(h, this.cols[cand.idx], MAX_PLACEMENTS);
      }
      if (count > 1 && count < bestCount) {
        bestCount = count;
        bestCand = cand;
        if (count <= 2) break;
      }
    }
    let best: { isRow: boolean; idx: number; placements: Int8Array[] } | null = null;
    // Branch on whole-line placements only when the branching factor
    // is small; with many placements, single-cell branching (2
    // children) prunes far better per unit of work.
    if (bestCand !== null && bestCount <= 32) {
      if (bestCand.isRow) {
        for (let c = 0; c < w; c++) this.lineBuf[c] = this.grid[bestCand.idx * w + c];
        const pl = this.enumeratePlacements(w, this.rows[bestCand.idx], MAX_PLACEMENTS);
        if (pl !== null && pl.length > 1) best = { isRow: true, idx: bestCand.idx, placements: pl };
      } else {
        for (let r = 0; r < h; r++) this.lineBuf[r] = this.grid[r * w + bestCand.idx];
        const pl = this.enumeratePlacements(h, this.cols[bestCand.idx], MAX_PLACEMENTS);
        if (pl !== null && pl.length > 1) best = { isRow: false, idx: bestCand.idx, placements: pl };
      }
    }
    if (best !== null) {
      const saved = this.grid.slice();
      for (const pl of best.placements) {
        this.grid.set(saved);
        if (best.isRow) {
          this.rdBuf.fill(0);
          this.cdBuf.fill(0);
          this.rdBuf[best.idx] = 1;
          for (let c = 0; c < w; c++) {
            if (this.grid[best.idx * w + c] !== pl[c]) {
              this.grid[best.idx * w + c] = pl[c];
              this.cdBuf[c] = 1;
            }
          }
          if (!this.propagate(this.rdBuf, this.cdBuf)) continue;
        } else {
          this.rdBuf.fill(0);
          this.cdBuf.fill(0);
          this.cdBuf[best.idx] = 1;
          for (let r = 0; r < h; r++) {
            if (this.grid[r * w + best.idx] !== pl[r]) {
              this.grid[r * w + best.idx] = pl[r];
              this.rdBuf[r] = 1;
            }
          }
          if (!this.propagate(this.rdBuf, this.cdBuf)) continue;
        }
        if (this.dfs()) return true;
        if (this.budgetHit) {
          this.grid.set(saved);
          return false;
        }
      }
      this.grid.set(saved);
      return false;
    }
    // Fallback: single-cell branching on the first unknown cell of
    // the line with the fewest placements (or the most constrained
    // line when no count was found).
    const first = bestCand !== null ? bestCand : cands[0];
    let cellIdx = -1;
    if (first.isRow) {
      for (let c = 0; c < w; c++) {
        if (this.grid[first.idx * w + c] === -1) {
          cellIdx = first.idx * w + c;
          break;
        }
      }
    } else {
      for (let r = 0; r < h; r++) {
        if (this.grid[r * w + first.idx] === -1) {
          cellIdx = r * w + first.idx;
          break;
        }
      }
    }
    if (cellIdx === -1) return true;
    const saved = this.grid.slice();
    const br = Math.floor(cellIdx / w);
    const bc = cellIdx % w;
    for (const v of [1, 0]) {
      this.grid.set(saved);
      this.grid[cellIdx] = v;
      const [rd, cd] = this.singleDirty(br, bc);
      if (!this.propagate(rd, cd)) continue;
      if (this.dfs()) return true;
      if (this.budgetHit) {
        this.grid.set(saved);
        return false;
      }
    }
    this.grid.set(saved);
    return false;
  }

  solve(): void {
    if (!this.propagate(null, null)) return;
    // Never trust a fully assigned grid when propagation stopped
    // early on its work budget: some lines may never have been
    // checked, so a "solved" grid then would be unverified.
    if (this.budgetHit) return;
    if (process.env.MAKEFUN_DEBUG) {
      let unk = 0;
      for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === -1) unk++;
      console.error("  after-propagate unknowns=" + unk + " lineSolves=" + this.lineSolves);
    }
    if (this.isSolved()) return;
    this.probe();
    if (this.budgetHit) return;
    if (this.isSolved()) return;
    this.dfs();
  }

  toText(): string {
    const out: string[] = [];
    for (let r = 0; r < this.h; r++) {
      let line = "";
      for (let c = 0; c < this.w; c++) {
        const v = this.grid[r * this.w + c];
        line += v === 1 ? "#" : ".";
      }
      out.push(line);
    }
    return out.join("\n") + "\n";
  }
}

function main(): void {
  const ids = fs
    .readdirSync(INPUT_DIR)
    .filter((d) => fs.statSync(path.join(INPUT_DIR, d)).isDirectory())
    .sort();
  for (const id of ids) {
    const puzzlePath = path.join(INPUT_DIR, id, "puzzle.txt");
    if (!fs.existsSync(puzzlePath)) continue;
    const puzzle = parsePuzzle(id, fs.readFileSync(puzzlePath, "utf8"));
    const solver = new Solver(puzzle);
    solver.solve();
    if (process.env.MAKEFUN_DEBUG) {
      console.error(
        id + " solved=" + solver.isSolved() + " prop=" + solver.propagations +
        " lineSolves=" + solver.lineSolves +
        " probe=" + solver.probeSteps + " dfs=" + solver.dfsNodes +
        " budget=" + solver.budgetHit
      );
    }
    const outDir = path.join(OUTPUT_DIR, id);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, "solution.txt"), solver.toText(), "utf8");
  }
}

main();
