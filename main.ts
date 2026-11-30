// Rubik's Cube solver — an original two-phase (Kociemba) implementation.
//
// Approach: the cube is held in cubie form (corner/edge permutation and
// orientation). Phase 1 drives the cube into the subgroup G1 (all corners and
// edges oriented, the four middle-slice edges inside the slice) using the
// twist (2187), flip (2048) and slice (495) coordinates with BFS pruning
// tables generated at runtime. Phase 2 finishes inside G1 with the corner
// permutation (40320), UD-edge permutation (40320) and slice permutation (24)
// coordinates, again with runtime BFS pruning tables. The search is an
// iterative-deepening depth-first search over the total move count, so the
// first solution found at a given depth bound is the shortest the search
// reaches; the bound is raised until a solution is found. Everything is
// budgeted by counted search nodes, never by the wall clock, so two runs
// write byte-identical output. Node built-ins only; no network, no clock.
//
// After the first pass (phase-1 depth up to 11) two improvement passes run
// for the longest solutions, worst first, under shared node pools: a
// depth-12 pass, then a depth-13 pass. Depth 13 reaches G1 states the
// depth-12 pass cannot, which is where the remaining one-move improvements
// live (a 16- to 18-move optimal solution typically first enters G1 at
// depth 13). The depth-13 pass stops a cube as soon as it improves, so the
// shared pool reaches the next cube instead of being spent chasing a second
// improvement on the same one.
//
// Move numbering: move m = face * 3 + power, face U=0 R=1 F=2 D=3 L=4 B=5,
// power 0 = quarter turn, 1 = half turn, 2 = counter-quarter turn.
// A move is applied to a cubie state as: new[to] = old[move[to]] (with the
// orientation delta of the destination), matching the competition checker's
// convention, so a move string that solves here solves under the checker.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';
const OPP = [3, 4, 5, 0, 1, 2]; // opposite face of each face

// The six clockwise face turns as cubie permutations / orientation deltas.
// Corners URF UFL ULB UBR DFR DLF DBL DRB; edges UR UF UL UB DR DF DL DB FR FL BL BR.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

// Compose two cubie transforms: apply a, then b.
function composeMove(a, b) {
  const cp = new Array(8); const co = new Array(8);
  const ep = new Array(12); const eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[i] = a.cp[b.cp[i]]; co[i] = (a.co[b.cp[i]] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[i] = a.ep[b.ep[i]]; eo[i] = (a.eo[b.ep[i]] + b.eo[i]) % 2; }
  return { cp, co, ep, eo };
}

const IDENTITY = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };

// All 18 moves: face * 3 + power.
const MOVES = [];
for (let f = 0; f < 6; f++) {
  let acc = IDENTITY;
  for (let p = 0; p < 3; p++) { acc = composeMove(acc, BASIC[f]); MOVES.push(acc); }
}

// Facelet tables (Kociemba order U,R,F,D,L,B; facelet indices 0..53).
const CORNER_FACELET = [[8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11], [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51]];
const EDGE_FACELET = [[5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25], [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14]];
const CORNER_COLOR = [[0, 1, 2], [0, 2, 4], [0, 4, 5], [0, 5, 1], [3, 2, 1], [3, 4, 2], [3, 5, 4], [3, 1, 5]];
const EDGE_COLOR = [[0, 1], [0, 2], [0, 4], [0, 5], [3, 1], [3, 2], [3, 4], [3, 5], [2, 1], [2, 4], [5, 4], [5, 1]];

function faceOf(ch) { return FACES.indexOf(ch); }

// Parse a 54-letter facelet string into cubie form; null when it names no cube.
function parseFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const cp = new Array(8); const co = new Array(8);
  const ep = new Array(12); const eo = new Array(12);
  const seenC = new Set(); const seenE = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const c0 = faceOf(s[CORNER_FACELET[i][ori]]);
    const c1 = faceOf(s[CORNER_FACELET[i][(ori + 1) % 3]]);
    const c2 = faceOf(s[CORNER_FACELET[i][(ori + 2) % 3]]);
    let j = -1;
    for (let k = 0; k < 8; k++) if (CORNER_COLOR[k][0] === c0 && CORNER_COLOR[k][1] === c1 && CORNER_COLOR[k][2] === c2) { j = k; break; }
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j); cp[i] = j; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = faceOf(s[EDGE_FACELET[i][0]]); const b = faceOf(s[EDGE_FACELET[i][1]]);
    let j = -1; let o = 0;
    for (let k = 0; k < 12; k++) if (EDGE_COLOR[k][0] === a && EDGE_COLOR[k][1] === b) { j = k; break; }
    if (j < 0) { for (let k = 0; k < 12; k++) if (EDGE_COLOR[k][0] === b && EDGE_COLOR[k][1] === a) { j = k; break; } o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j); ep[i] = j; eo[i] = o;
  }
  const cube = { cp, co, ep, eo };
  if (toFacelets(cube) !== s) return null;
  return cube;
}

function toFacelets(c) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = FACES[CORNER_COLOR[c.cp[i]][n]];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = FACES[EDGE_COLOR[c.ep[i]][n]];
  return out.join('');
}

// Apply one move (by number) to a cubie state, returning a fresh state.
function applyMove(c, m) {
  const mv = MOVES[m];
  const cp = new Array(8); const co = new Array(8);
  const ep = new Array(12); const eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[i] = c.cp[mv.cp[i]]; co[i] = (c.co[mv.cp[i]] + mv.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[i] = c.ep[mv.ep[i]]; eo[i] = (c.eo[mv.ep[i]] + mv.eo[i]) % 2; }
  return { cp, co, ep, eo };
}

function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// ---------- coordinates ----------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const POW3 = [1, 3, 9, 27, 81, 243, 729];
const BINOM = [];
for (let n = 0; n <= 12; n++) {
  BINOM[n] = [];
  for (let k = 0; k <= 12; k++) BINOM[n][k] = (k === 0 || k === n) ? 1 : (k > n ? 0 : BINOM[n - 1][k - 1] + BINOM[n - 1][k]);
}

function twistOf(co) { let t = 0; for (let i = 0; i < 7; i++) t += co[i] * POW3[6 - i]; return t; }
function twistToCo(t) {
  const co = new Array(8).fill(0); let s = 0;
  for (let i = 0; i < 7; i++) { co[i] = ((t / POW3[6 - i]) | 0) % 3; s += co[i]; }
  co[7] = (3 - (s % 3)) % 3;
  return co;
}
function flipOf(eo) { let f = 0; for (let i = 0; i < 11; i++) f += eo[i] * (1 << (10 - i)); return f; }
function flipToEo(f) {
  const eo = new Array(12).fill(0); let s = 0;
  for (let i = 0; i < 11; i++) { eo[i] = (f >> (10 - i)) & 1; s += eo[i]; }
  eo[11] = s % 2;
  return eo;
}
// Slice coordinate: colex rank of the four positions holding slice edges (8..11),
// complemented so the solved cube — slice edges at positions 8,9,10,11 —
// has coordinate 0, like twist and flip.
function sliceRank(ep) {
  let s = 0; let k = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) { s += BINOM[i][k + 1]; k++; }
  return s;
}
function sliceOf(ep) { return 494 - sliceRank(ep); }
function sliceToEpRank(s) {
  const pos = new Array(4); let rem = s;
  for (let j = 3; j >= 0; j--) { let p = j; while (BINOM[p + 1][j + 1] <= rem) p++; pos[j] = p; rem -= BINOM[p][j + 1]; }
  const ep = new Array(12); let e = 0; let k = 0;
  for (let i = 0; i < 12; i++) {
    if (k < 4 && pos[k] === i) { ep[i] = 8 + k; k++; } else { ep[i] = e++; }
  }
  return ep;
}
function sliceToEp(s) { return sliceToEpRank(494 - s); }
// Lehmer code of a permutation (length n).
function permOf(arr, n) {
  let code = 0;
  for (let i = 0; i < n; i++) { let c = 0; for (let j = i + 1; j < n; j++) if (arr[j] < arr[i]) c++; code += c * FACT[n - 1 - i]; }
  return code;
}
function permTo(p, n) {
  const pool = []; for (let i = 0; i < n; i++) pool.push(i);
  const arr = new Array(n); let x = p;
  for (let i = 0; i < n; i++) { const f = FACT[n - 1 - i]; const idx = (x / f) | 0; x %= f; arr[i] = pool.splice(idx, 1)[0]; }
  return arr;
}

// Phase-2 coordinates of a cube already inside G1.
function phase2Coords(c) {
  const cpP = permOf(c.cp, 8);
  const epP = permOf(c.ep.slice(0, 8), 8);
  const spP = permOf(c.ep.slice(8, 12).map((x) => x - 8), 4);
  return [cpP, epP, spP];
}

// ---------- coordinate move tables (built at runtime) ----------
// Phase-1 moves (all 18): twist, flip, slice.
const TW_MOVE = new Uint16Array(2187 * 18);
const FL_MOVE = new Uint16Array(2048 * 18);
const SL_MOVE = new Uint16Array(495 * 18);
// Phase-2 moves (10: U U2 U' D D2 D' R2 L2 F2 B2): corner perm, UD-edge perm, slice perm.
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const CP_MOVE2 = new Uint16Array(40320 * 10);
const EP_MOVE2 = new Uint16Array(40320 * 10);
const SP_MOVE2 = new Uint8Array(24 * 10);

function buildMoveTables() {
  for (let t = 0; t < 2187; t++) {
    const base = { cp: IDENTITY.cp.slice(), co: twistToCo(t), ep: IDENTITY.ep.slice(), eo: IDENTITY.eo.slice() };
    for (let m = 0; m < 18; m++) TW_MOVE[t * 18 + m] = twistOf(applyMove(base, m).co);
  }
  for (let f = 0; f < 2048; f++) {
    const base = { cp: IDENTITY.cp.slice(), co: IDENTITY.co.slice(), ep: IDENTITY.ep.slice(), eo: flipToEo(f) };
    for (let m = 0; m < 18; m++) FL_MOVE[f * 18 + m] = flipOf(applyMove(base, m).eo);
  }
  for (let s = 0; s < 495; s++) {
    const base = { cp: IDENTITY.cp.slice(), co: IDENTITY.co.slice(), ep: sliceToEp(s), eo: IDENTITY.eo.slice() };
    for (let m = 0; m < 18; m++) SL_MOVE[s * 18 + m] = sliceOf(applyMove(base, m).ep);
  }
  for (let p = 0; p < 40320; p++) {
    const baseC = { cp: permTo(p, 8), co: IDENTITY.co.slice(), ep: IDENTITY.ep.slice(), eo: IDENTITY.eo.slice() };
    const baseE = { cp: IDENTITY.cp.slice(), co: IDENTITY.co.slice(), ep: permTo(p, 8).concat([8, 9, 10, 11]), eo: IDENTITY.eo.slice() };
    for (let i = 0; i < 10; i++) {
      CP_MOVE2[p * 10 + i] = permOf(applyMove(baseC, P2_MOVES[i]).cp, 8);
      EP_MOVE2[p * 10 + i] = permOf(applyMove(baseE, P2_MOVES[i]).ep.slice(0, 8), 8);
    }
  }
  for (let p = 0; p < 24; p++) {
    const base = { cp: IDENTITY.cp.slice(), co: IDENTITY.co.slice(), ep: [0, 1, 2, 3, 4, 5, 6, 7].concat(permTo(p, 4).map((x) => x + 8)), eo: IDENTITY.eo.slice() };
    for (let i = 0; i < 10; i++) SP_MOVE2[p * 10 + i] = permOf(applyMove(base, P2_MOVES[i]).ep.slice(8, 12).map((x) => x - 8), 4);
  }
}

// ---------- pruning tables (BFS, built at runtime) ----------
function bfsPrune(sizeA, sizeB, moveA, moveB, nMoves) {
  const total = sizeA * sizeB;
  const dist = new Int8Array(total).fill(-1);
  const queue = new Int32Array(total);
  dist[0] = 0; queue[0] = 0;
  let head = 0; let tail = 1;
  while (head < tail) {
    const s = queue[head++];
    const a = (s / sizeB) | 0; const b = s % sizeB;
    const d = dist[s] + 1;
    for (let m = 0; m < nMoves; m++) {
      const ns = moveA[a * nMoves + m] * sizeB + moveB[b * nMoves + m];
      if (dist[ns] < 0) { dist[ns] = d; queue[tail++] = ns; }
    }
  }
  return dist;
}

let PR_SL_TW; let PR_SL_FL; let PR_TW_FL; let PR_SL_CP; let PR_SL_EP;
function buildPruneTables() {
  PR_SL_TW = bfsPrune(495, 2187, SL_MOVE, TW_MOVE, 18);
  PR_SL_FL = bfsPrune(495, 2048, SL_MOVE, FL_MOVE, 18);
  PR_TW_FL = bfsPrune(2187, 2048, TW_MOVE, FL_MOVE, 18);
  PR_SL_CP = bfsPrune(24, 40320, SP_MOVE2, CP_MOVE2, 10);
  PR_SL_EP = bfsPrune(24, 40320, SP_MOVE2, EP_MOVE2, 10);
}

// Per-depth scratch for move ordering (depth <= 30, 18 moves / 10 moves).
const ORD_H1 = []; const ORD_M1 = []; const ORD_TW = []; const ORD_FL = []; const ORD_SL = [];
const ORD_H2 = []; const ORD_M2 = []; const ORD_CP = []; const ORD_EP = []; const ORD_SP = [];
for (let d = 0; d < 31; d++) {
  ORD_H1.push(new Int8Array(18)); ORD_M1.push(new Int8Array(18));
  ORD_TW.push(new Uint16Array(18)); ORD_FL.push(new Uint16Array(18)); ORD_SL.push(new Uint16Array(18));
  ORD_H2.push(new Int8Array(10)); ORD_M2.push(new Int8Array(10));
  ORD_CP.push(new Uint16Array(10)); ORD_EP.push(new Uint16Array(10)); ORD_SP.push(new Uint8Array(10));
}
function h1Of(tw, fl, sl) {
  const a = PR_SL_TW[sl * 2187 + tw]; const b = PR_SL_FL[sl * 2048 + fl]; const c = PR_TW_FL[tw * 2048 + fl];
  return a > b ? (a > c ? a : c) : (b > c ? b : c);
}
function h2Of(cp, ep, sp) {
  const a = PR_SL_CP[sp * 40320 + cp]; const b = PR_SL_EP[sp * 40320 + ep];
  return a > b ? a : b;
}

// ---------- search ----------
// Branch-and-bound two-phase search. Phase 1 is enumerated once per depth
// d1 (ascending); every G1 state reached is finished by a phase-2
// iterative-deepening search bounded by the best total found so far, so each
// state contributes its shortest completion and BEST ends up the shortest
// total over all states enumerated. A memo remembers, per G1 state, the
// shortest phase-2 completion found and how far a failed completion search
// got, so a state met again (phase 1 reaches it at several depths) is never
// re-searched. All budgets are counted search nodes, never the clock, so
// two runs write byte-identical output.
const PHASE_A_CAP = 3000000; // nodes for the phase-1-depth <= 11 pass
const CUBE_NODE_CAP = 12000000; // nodes for one cube, all passes
const PHASE_C_POOL = 42000000; // nodes shared by the depth-12 improvement pass
const D1C_CAP = 10000000; // nodes for one cube's depth-12 pass
const PHASE_C2_POOL = 120000000; // nodes shared by the depth-13 improvement pass
// (120M covers the worst-first slices that can still improve — the last
// cube's leftover share buys nothing once the improvers are done)
const D1C2_CAP = 45000000; // nodes for one cube's depth-13 pass

let NODES = 0; // nodes spent on the current cube (passes A+B) or pass (phase C)
let CAP = 0; // absolute node limit of the current pass
let ABORT = false;
let SOLUTION = null;
const STACK = new Array(30); // move numbers of the current path
let START_CUBE = null; // initial cubie state of the current cube
let BEST = 23; // best total length found (23 = none yet: worse than any target)
let BESTSOL = null;
let MEMO_OK = null; // G1 key -> { p2, moves } shortest phase-2 completion found
let MEMO_FAIL = null; // G1 key -> greatest phase-2 depth tried and failed
let PHASE_C_USED = 0; // nodes spent by the depth-12 improvement pass
let PHASE_C2_USED = 0; // nodes spent by the depth-13 improvement pass
let C2_STOP_ARMED = false; // the depth-13 pass stops a cube once it improves
let C2_STOP_BASE = 23; // the best total the depth-13 pass must beat to stop
let STOP_NOW = false; // set when the depth-13 pass has its improvement

function stateAfter(depth) {
  let c = { cp: START_CUBE.cp.slice(), co: START_CUBE.co.slice(), ep: START_CUBE.ep.slice(), eo: START_CUBE.eo.slice() };
  for (let i = 0; i < depth; i++) c = applyMove(c, STACK[i]);
  return c;
}

// Phase 2: depth-first search inside G1, total depth at most D.
// Moves are tried in order of increasing pruning heuristic (ties: move order),
// which finds a solution far sooner than a fixed order; the order is a pure
// function of the state, so the search stays deterministic.
function dfs2(cp, ep, sp, d, D, prev) {
  if (++NODES > CAP) { ABORT = true; return false; }
  if (cp === 0 && ep === 0 && sp === 0) { SOLUTION = STACK.slice(0, d); return true; }
  if (d >= D) return false;
  if (d + h2Of(cp, ep, sp) > D) return false;
  const oh = ORD_H2[d]; const om = ORD_M2[d]; const oc = ORD_CP[d]; const oe = ORD_EP[d]; const os = ORD_SP[d];
  let n = 0;
  for (let i = 0; i < 10; i++) {
    const m = P2_MOVES[i];
    const f = (m / 3) | 0;
    if (f === prev) continue;
    if (prev >= 0 && OPP[f] === prev && f < prev) continue; // opposite faces: one order only
    const ncp = CP_MOVE2[cp * 10 + i]; const nep = EP_MOVE2[ep * 10 + i]; const nsp = SP_MOVE2[sp * 10 + i];
    // Insertion sort by (heuristic, move index) — n <= 10. The new entry's
    // values stay in locals while older entries shift right, then land at j.
    const hh = h2Of(ncp, nep, nsp);
    let j = n++;
    while (j > 0 && (oh[j - 1] > hh || (oh[j - 1] === hh && om[j - 1] > m))) {
      oh[j] = oh[j - 1]; om[j] = om[j - 1]; oc[j] = oc[j - 1]; oe[j] = oe[j - 1]; os[j] = os[j - 1]; j--;
    }
    oh[j] = hh; om[j] = m; oc[j] = ncp; oe[j] = nep; os[j] = nsp;
  }
  for (let i = 0; i < n; i++) {
    STACK[d] = om[i];
    if (dfs2(oc[i], oe[i], os[i], d + 1, D, (om[i] / 3) | 0)) return true;
    if (ABORT) return false;
  }
  return false;
}

// Finish a G1 state reached at phase-1 depth d: iterative-deepening phase 2
// bounded by the best total so far. Updates BEST/BESTSOL on improvement.
function tryPhase2(d, prev) {
  const st = stateAfter(d);
  const pc = phase2Coords(st);
  const key = (pc[0] * 40320 + pc[1]) * 24 + pc[2];
  const h2 = h2Of(pc[0], pc[1], pc[2]);
  if (d + h2 >= BEST) return;
  const ok = MEMO_OK.get(key);
  if (ok !== undefined) {
    if (d + ok.p2 < BEST) {
      BEST = d + ok.p2;
      BESTSOL = STACK.slice(0, d).concat(ok.moves);
      if (C2_STOP_ARMED && BEST < C2_STOP_BASE) STOP_NOW = true;
    }
    return;
  }
  const failedUpTo = MEMO_FAIL.get(key) || 0;
  const limit = BEST - 1 - d;
  if (failedUpTo >= limit) return;
  for (let p2 = failedUpTo + 1 > h2 ? failedUpTo + 1 : h2; p2 <= limit; p2++) {
    SOLUTION = null;
    if (dfs2(pc[0], pc[1], pc[2], d, d + p2, prev)) {
      BEST = SOLUTION.length;
      BESTSOL = SOLUTION.slice();
      if (C2_STOP_ARMED && BEST < C2_STOP_BASE) STOP_NOW = true;
      MEMO_OK.set(key, { p2: SOLUTION.length - d, moves: SOLUTION.slice(d) });
      return;
    }
    if (ABORT) return;
    MEMO_FAIL.set(key, p2);
  }
}

// Phase 1: enumerate sequences to exactly depth d1; every G1 state met on
// the way is finished by tryPhase2. Moves are tried in order of increasing
// phase-1 pruning heuristic (ties: move order).
function dfs1b(tw, fl, sl, d, d1, prev) {
  if (++NODES > CAP) { ABORT = true; return; }
  if (tw === 0 && fl === 0 && sl === 0) {
    tryPhase2(d, prev);
    if (ABORT || STOP_NOW) return;
    if (d >= d1) return;
  } else if (d >= d1) {
    return;
  }
  if (d + h1Of(tw, fl, sl) > d1) return;
  const oh = ORD_H1[d]; const om = ORD_M1[d]; const ot = ORD_TW[d]; const of = ORD_FL[d]; const os = ORD_SL[d];
  let n = 0;
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (f === prev) continue;
    if (prev >= 0 && OPP[f] === prev && f < prev) continue; // opposite faces: one order only
    const ntw = TW_MOVE[tw * 18 + m]; const nfl = FL_MOVE[fl * 18 + m]; const nsl = SL_MOVE[sl * 18 + m];
    // Insertion sort by (heuristic, move number) — n <= 18. The new entry's
    // values stay in locals while older entries shift right, then land at j.
    const hh = h1Of(ntw, nfl, nsl);
    let j = n++;
    while (j > 0 && (oh[j - 1] > hh || (oh[j - 1] === hh && om[j - 1] > m))) {
      oh[j] = oh[j - 1]; om[j] = om[j - 1]; ot[j] = ot[j - 1]; of[j] = of[j - 1]; os[j] = os[j - 1]; j--;
    }
    oh[j] = hh; om[j] = m; ot[j] = ntw; of[j] = nfl; os[j] = nsl;
  }
  for (let i = 0; i < n; i++) {
    STACK[d] = om[i];
    dfs1b(ot[i], of[i], os[i], d + 1, d1, (om[i] / 3) | 0);
    if (ABORT || STOP_NOW) return;
  }
}

// Enumerate phase-1 depths d1From..d1To (each once) under a node cap.
// Returns the first depth not fully enumerated (d1To + 1 when all finished).
function runD1Range(tw0, fl0, sl0, d1From, d1To, nodeCap) {
  CAP = nodeCap; ABORT = false;
  let d1 = d1From;
  for (; d1 <= d1To; d1++) {
    if (d1 >= BEST) return d1To + 1;
    if (NODES >= nodeCap) return d1;
    dfs1b(tw0, fl0, sl0, 0, d1, -1);
    if (ABORT || STOP_NOW) return d1;
  }
  return d1To + 1;
}

function solveCube(cube) {
  if (isSolved(cube)) return { moves: [], ctx: null };
  START_CUBE = cube;
  NODES = 0;
  BEST = 23; BESTSOL = null;
  MEMO_OK = new Map(); MEMO_FAIL = new Map();
  const tw0 = twistOf(cube.co); const fl0 = flipOf(cube.eo); const sl0 = sliceOf(cube.ep);
  const h1 = h1Of(tw0, fl0, sl0);
  const ctx = { cube, tw0, fl0, sl0, h1, best: 23, bestSol: null, memoOk: MEMO_OK, memoFail: MEMO_FAIL };
  // Pass A: phase-1 depth up to 11 under a modest budget.
  let next = runD1Range(tw0, fl0, sl0, h1, 11, PHASE_A_CAP);
  // Pass B: if nothing found yet, allow the full budget and depth 12.
  if (BESTSOL === null && next <= 12 && NODES < CUBE_NODE_CAP) {
    next = runD1Range(tw0, fl0, sl0, next, 12, CUBE_NODE_CAP);
  }
  ctx.best = BEST; ctx.bestSol = BESTSOL;
  return { moves: BESTSOL ?? null, ctx };
}

// Improvement pass: depth-12 enumeration for one already-solved cube, under
// the shared pool cap. Only ever shortens ctx.bestSol, never lengthens it.
function improveCube(ctx) {
  if (PHASE_C_USED >= PHASE_C_POOL) return;
  START_CUBE = ctx.cube; BEST = ctx.best; BESTSOL = ctx.bestSol;
  MEMO_OK = ctx.memoOk; MEMO_FAIL = ctx.memoFail;
  NODES = 0;
  const cap = Math.min(D1C_CAP, PHASE_C_POOL - PHASE_C_USED);
  runD1Range(ctx.tw0, ctx.fl0, ctx.sl0, 12, 12, cap);
  PHASE_C_USED += NODES;
  ctx.best = BEST; ctx.bestSol = BESTSOL;
}

// Depth-13 improvement pass: depth-13 enumeration for one already-solved
// cube, under its own shared pool cap. Stops the cube as soon as it improves,
// so the pool reaches the next cube instead of chasing a second improvement
// on this one. Only ever shortens ctx.bestSol, never lengthens it.
function improveCube13(ctx) {
  if (PHASE_C2_USED >= PHASE_C2_POOL) return;
  START_CUBE = ctx.cube; BEST = ctx.best; BESTSOL = ctx.bestSol;
  MEMO_OK = ctx.memoOk; MEMO_FAIL = ctx.memoFail;
  NODES = 0;
  C2_STOP_ARMED = true; C2_STOP_BASE = ctx.best; STOP_NOW = false;
  const cap = Math.min(D1C2_CAP, PHASE_C2_POOL - PHASE_C2_USED);
  runD1Range(ctx.tw0, ctx.fl0, ctx.sl0, 13, 13, cap);
  C2_STOP_ARMED = false; STOP_NOW = false;
  PHASE_C2_USED += NODES;
  ctx.best = BEST; ctx.bestSol = BESTSOL;
}

function moveName(m) {
  return FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
}

// ---------- driver ----------
const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

buildMoveTables();
buildPruneTables();
const results = [];
for (const id of readdirSync(IN_DIR).sort()) {
  let cube = null;
  try {
    cube = parseFacelets(readFileSync(join(IN_DIR, id, 'cube.txt'), 'utf8').trim());
  } catch { cube = null; }
  if (cube === null) { results.push({ id, moves: [] }); continue; }
  const r = solveCube(cube);
  results.push({ id, moves: r.moves ?? [], ctx: r.ctx });
}
// Improvement pass: depth-12 enumeration for the longest solutions first,
// under the shared pool cap.
const improvable = results
  .filter((r) => r.ctx && r.ctx.bestSol && r.ctx.best >= 19)
  .sort((a, b) => b.ctx.best - a.ctx.best);
for (const r of improvable) {
  improveCube(r.ctx);
  if (r.ctx.bestSol) r.moves = r.ctx.bestSol;
}
// Depth-13 improvement pass: the same cubes, worst first, under its own
// shared pool cap. Depth 13 reaches G1 states the depth-12 pass cannot,
// which is where the remaining one-move improvements live.
const improvable13 = results
  .filter((r) => r.ctx && r.ctx.bestSol && r.ctx.best >= 19)
  .sort((a, b) => b.ctx.best - a.ctx.best);
for (const r of improvable13) {
  improveCube13(r.ctx);
  if (r.ctx.bestSol) r.moves = r.ctx.bestSol;
}
for (const r of results) {
  mkdirSync(join(OUT_DIR, r.id), { recursive: true });
  writeFileSync(join(OUT_DIR, r.id, 'solution.txt'), (r.moves ?? []).map(moveName).join(' ') + '\n');
}
