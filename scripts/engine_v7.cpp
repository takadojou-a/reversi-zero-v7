// ============================================================
// Reversi Zero v7 — Freestanding C++ -> WebAssembly SIMD128 Engine
// Multi-Threaded Lazy SMP (SharedArrayBuffer) + Single-Thread Fallback
// - Up to MAX_STAGES = 60 (10,035,900 Int16 weights ≈ 20.07 MB)
// - WASM SIMD128 (v128_t / i64x2) vectorized Kogge-Stone get_moves & get_flips
// - Lockless XOR-verified 2-Slot 2,097,152-entry Transposition Table (32 MB)
// - Per-thread ThreadCtx gCtx[MAX_THREADS=8] + isolated 64 KB C++ stacks
// - Shared atomic gStopFlag for clean Lazy SMP helper termination
// - 2-Stage Calibrated Midgame MPC (d=5..18) + Endgame WLD-First & ProbCut (E12..E28)
// - 100% Sound Bitboard Stability Cutoff + Zero-get_moves 1/2/3/4-empty leaves
// ============================================================

#include <stdint.h>
#include <stddef.h>
#include <wasm_simd128.h>

#define EXPORT __attribute__((visibility("default")))

extern "C" {
  double now_ms();

  void* memset(void* dst, int val, size_t n) {
    uint8_t* p = (uint8_t*)dst;
    uint8_t v = (uint8_t)val;
    for (size_t i = 0; i < n; i++) p[i] = v;
    return dst;
  }
  void* memcpy(void* dst, const void* src, size_t n) {
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    return dst;
  }
}

static inline int popcnt64(uint64_t x) {
  return __builtin_popcountll(x);
}

static inline int ctz64(uint64_t x) {
  return __builtin_ctzll(x);
}

static inline int official_final_diff(uint64_t p, uint64_t o) {
  int pc = popcnt64(p);
  int oc = popcnt64(o);
  int d = pc - oc;
  int emp = 64 - pc - oc;
  if (d > 0) d += emp;
  else if (d < 0) d -= emp;
  return d;
}

// ============================================================
// WASM SIMD128 Vectorized Kogge-Stone Move & Flip Generation
// ============================================================
static inline v128_t make_vflip_pair(uint64_t x) {
  v128_t v = wasm_i64x2_splat((int64_t)x);
  return wasm_i8x16_shuffle(v, v, 0, 1, 2, 3, 4, 5, 6, 7, 15, 14, 13, 12, 11, 10, 9, 8);
}

static inline uint64_t merge_vflip_pair(v128_t v) {
  v128_t unflipped = wasm_i8x16_shuffle(v, v, 15, 14, 13, 12, 11, 10, 9, 8, 0, 0, 0, 0, 0, 0, 0, 0);
  return (uint64_t)wasm_i64x2_extract_lane(wasm_v128_or(v, unflipped), 0);
}

static inline uint64_t get_moves(uint64_t p, uint64_t o) {
  const uint64_t empty = ~(p | o);

  // Horizontal (+1, -1)
  uint64_t m = o & 0x7e7e7e7e7e7e7e7eULL;
  uint64_t m2 = m & (m << 1);
  uint64_t t = m & (p << 1);
  t |= m & (t << 1);
  t |= m2 & (t << 2);
  t |= m2 & (t << 2);
  uint64_t moves = t << 1;

  m2 = m & (m >> 1);
  t = m & (p >> 1);
  t |= m & (t >> 1);
  t |= m2 & (t >> 2);
  t |= m2 & (t >> 2);
  moves |= t >> 1;

  // Vertical (+8, -8) & Diagonals (+9, -7, +7, -9) via SIMD128 vflip dual-lane
  const v128_t vp = make_vflip_pair(p);
  const v128_t vo = make_vflip_pair(o);

  v128_t vm = wasm_v128_and(vo, wasm_i64x2_const_splat(0x00ffffffffffff00LL));
  v128_t vm2 = wasm_v128_and(vm, wasm_i64x2_shl(vm, 8));
  v128_t vt = wasm_v128_and(vm, wasm_i64x2_shl(vp, 8));
  vt = wasm_v128_or(vt, wasm_v128_and(vm, wasm_i64x2_shl(vt, 8)));
  vt = wasm_v128_or(vt, wasm_v128_and(vm2, wasm_i64x2_shl(vt, 16)));
  vt = wasm_v128_or(vt, wasm_v128_and(vm2, wasm_i64x2_shl(vt, 16)));
  v128_t vmoves = wasm_i64x2_shl(vt, 8);

  vm = wasm_v128_and(vo, wasm_i64x2_const_splat(0x007e7e7e7e7e7e00LL));

  vm2 = wasm_v128_and(vm, wasm_i64x2_shl(vm, 9));
  vt = wasm_v128_and(vm, wasm_i64x2_shl(vp, 9));
  vt = wasm_v128_or(vt, wasm_v128_and(vm, wasm_i64x2_shl(vt, 9)));
  vt = wasm_v128_or(vt, wasm_v128_and(vm2, wasm_i64x2_shl(vt, 18)));
  vt = wasm_v128_or(vt, wasm_v128_and(vm2, wasm_i64x2_shl(vt, 18)));
  vmoves = wasm_v128_or(vmoves, wasm_i64x2_shl(vt, 9));

  vm2 = wasm_v128_and(vm, wasm_i64x2_shl(vm, 7));
  vt = wasm_v128_and(vm, wasm_i64x2_shl(vp, 7));
  vt = wasm_v128_or(vt, wasm_v128_and(vm, wasm_i64x2_shl(vt, 7)));
  vt = wasm_v128_or(vt, wasm_v128_and(vm2, wasm_i64x2_shl(vt, 14)));
  vt = wasm_v128_or(vt, wasm_v128_and(vm2, wasm_i64x2_shl(vt, 14)));
  vmoves = wasm_v128_or(vmoves, wasm_i64x2_shl(vt, 7));

  moves |= merge_vflip_pair(vmoves);
  return moves & empty;
}

static inline uint64_t get_flips(uint64_t p, uint64_t o, int sq) {
  const uint64_t mv = 1ULL << sq;
  uint64_t flips = 0;

  // Horizontal (+1, -1)
  uint64_t m = o & 0x7e7e7e7e7e7e7e7eULL;
  uint64_t m2 = m & (m << 1);
  uint64_t t = m & (mv << 1);
  t |= m & (t << 1);
  t |= m2 & (t << 2);
  t |= m2 & (t << 2);
  if ((t << 1) & p) flips |= t;

  m2 = m & (m >> 1);
  t = m & (mv >> 1);
  t |= m & (t >> 1);
  t |= m2 & (t >> 2);
  t |= m2 & (t >> 2);
  if ((t >> 1) & p) flips |= t;

  // Vertical (+8, -8) & Diagonals (+9, -7, +7, -9) branchless via SIMD128
  const v128_t vp = make_vflip_pair(p);
  const v128_t vo = make_vflip_pair(o);
  const v128_t vmv = make_vflip_pair(mv);
  const v128_t vzero = wasm_i64x2_const_splat(0);

  v128_t vm = wasm_v128_and(vo, wasm_i64x2_const_splat(0x00ffffffffffff00LL));
  v128_t vm2 = wasm_v128_and(vm, wasm_i64x2_shl(vm, 8));
  v128_t vt = wasm_v128_and(vm, wasm_i64x2_shl(vmv, 8));
  vt = wasm_v128_or(vt, wasm_v128_and(vm, wasm_i64x2_shl(vt, 8)));
  vt = wasm_v128_or(vt, wasm_v128_and(vm2, wasm_i64x2_shl(vt, 16)));
  vt = wasm_v128_or(vt, wasm_v128_and(vm2, wasm_i64x2_shl(vt, 16)));
  v128_t vmask = wasm_i64x2_ne(wasm_v128_and(wasm_i64x2_shl(vt, 8), vp), vzero);
  v128_t vflips = wasm_v128_and(vt, vmask);

  vm = wasm_v128_and(vo, wasm_i64x2_const_splat(0x007e7e7e7e7e7e00LL));

  vm2 = wasm_v128_and(vm, wasm_i64x2_shl(vm, 9));
  vt = wasm_v128_and(vm, wasm_i64x2_shl(vmv, 9));
  vt = wasm_v128_or(vt, wasm_v128_and(vm, wasm_i64x2_shl(vt, 9)));
  vt = wasm_v128_or(vt, wasm_v128_and(vm2, wasm_i64x2_shl(vt, 18)));
  vt = wasm_v128_or(vt, wasm_v128_and(vm2, wasm_i64x2_shl(vt, 18)));
  vmask = wasm_i64x2_ne(wasm_v128_and(wasm_i64x2_shl(vt, 9), vp), vzero);
  vflips = wasm_v128_or(vflips, wasm_v128_and(vt, vmask));

  vm2 = wasm_v128_and(vm, wasm_i64x2_shl(vm, 7));
  vt = wasm_v128_and(vm, wasm_i64x2_shl(vmv, 7));
  vt = wasm_v128_or(vt, wasm_v128_and(vm, wasm_i64x2_shl(vt, 7)));
  vt = wasm_v128_or(vt, wasm_v128_and(vm2, wasm_i64x2_shl(vt, 14)));
  vt = wasm_v128_or(vt, wasm_v128_and(vm2, wasm_i64x2_shl(vt, 14)));
  vmask = wasm_i64x2_ne(wasm_v128_and(wasm_i64x2_shl(vt, 7), vp), vzero);
  vflips = wasm_v128_or(vflips, wasm_v128_and(vt, vmask));

  flips |= merge_vflip_pair(vflips);
  return flips;
}

// ============================================================
// 100% Sound Bitboard Stability Cutoff
// ============================================================
static inline int propagate_stable(uint64_t c, uint64_t fh, uint64_t fv, uint64_t fd9, uint64_t fd7) {
  uint64_t stable = c & (
    0x8100000000000081ULL |
    (fh & 0xff000000000000ffULL) |
    (fv & 0x8181818181818181ULL) |
    (fh & fv & fd7 & fd9)
  );
  if (!stable) return 0;

  const uint64_t base_h = fh | 0x8181818181818181ULL;
  const uint64_t base_v = fv | 0xff000000000000ffULL;
  const uint64_t base_9 = fd9 | 0xff818181818181ffULL;
  const uint64_t base_7 = fd7 | 0xff818181818181ffULL;

  for (;;) {
    uint64_t sh = base_h | ((stable << 1) & 0xfefefefefefefefeULL) | ((stable >> 1) & 0x7f7f7f7f7f7f7f7fULL);
    uint64_t sv = base_v | (stable << 8) | (stable >> 8);
    uint64_t s9 = base_9 | ((stable << 9) & 0xfefefefefefefe00ULL) | ((stable >> 9) & 0x007f7f7f7f7f7f7fULL);
    uint64_t s7 = base_7 | ((stable << 7) & 0x7f7f7f7f7f7f7f00ULL) | ((stable >> 7) & 0x00fefefefefefefeULL);
    uint64_t next = stable | (c & sh & sv & s9 & s7);
    if (next == stable) break;
    stable = next;
  }
  return popcnt64(stable);
}

static inline bool stability_cutoff(uint64_t p, uint64_t o, int alpha, int beta, int& outScore) {
  const uint64_t full = p | o;
  if (!(full & 0x8100000000000081ULL)) return false;

  uint64_t fh = full;
  fh = (fh & (fh >> 4)) & 0x0f0f0f0f0f0f0f0fULL;
  fh = (fh & (fh >> 2)) & 0x0303030303030303ULL;
  fh = (fh & (fh >> 1)) & 0x0101010101010101ULL;
  fh *= 0xffULL;

  uint64_t fv = full;
  fv &= fv >> 32;
  fv &= fv >> 16;
  fv &= fv >> 8;
  fv &= 0xffULL;
  fv *= 0x0101010101010101ULL;

  uint64_t l9 = full;
  l9 &= 0x01010101010101ffULL | (l9 << 9);
  l9 &= 0x030303030303ffffULL | (l9 << 18);
  l9 &= 0x0f0f0f0fffffffffULL | (l9 << 36);
  uint64_t r9 = full;
  r9 &= 0xff80808080808080ULL | (r9 >> 9);
  r9 &= 0xffffc0c0c0c0c0c0ULL | (r9 >> 18);
  r9 &= 0xfffffffff0f0f0f0ULL | (r9 >> 36);
  uint64_t fd9 = l9 & r9;

  uint64_t l7 = full;
  l7 &= 0x80808080808080ffULL | (l7 << 7);
  l7 &= 0xc0c0c0c0c0c0ffffULL | (l7 << 14);
  l7 &= 0xf0f0f0f0ffffffffULL | (l7 << 28);
  uint64_t r7 = full;
  r7 &= 0xff01010101010101ULL | (r7 >> 7);
  r7 &= 0xffff030303030303ULL | (r7 >> 14);
  r7 &= 0xffffffff0f0f0f0fULL | (r7 >> 28);
  uint64_t fd7 = l7 & r7;

  if (alpha >= -44) {
    int so = propagate_stable(o, fh, fv, fd9, fd7);
    int upper = 64 - (so << 1);
    if (upper <= alpha) { outScore = upper; return true; }
  }
  if (beta <= 44) {
    int sp = propagate_stable(p, fh, fv, fd9, fd7);
    int lower = (sp << 1) - 64;
    if (lower >= beta) { outScore = lower; return true; }
  }
  return false;
}

// ============================================================
// Flexible Multi-Stage (up to 60 stages) x 46-Instance Evaluator
// ============================================================
static constexpr int MAX_STAGES = 60;
static constexpr int NUM_PTYPES = 11;
static constexpr int STAGE_STRIDE = 167265;
static constexpr int MAX_WEIGHTS = MAX_STAGES * STAGE_STRIDE; // 10,035,900 Int16 (~20.07 MB)

static const int PTYPE_LEN[NUM_PTYPES] = { 9, 10, 8, 8, 8, 8, 7, 6, 5, 10, 4 };
static const int PTYPE_SIZE[NUM_PTYPES] = { 19683, 59049, 6561, 6561, 6561, 6561, 2187, 729, 243, 59049, 81 };
static const int PTYPE_OFFSET[NUM_PTYPES] = {
  0,
  19683,
  19683 + 59049,
  19683 + 59049 + 6561,
  19683 + 59049 + 6561 * 2,
  19683 + 59049 + 6561 * 3,
  19683 + 59049 + 6561 * 4,
  19683 + 59049 + 6561 * 4 + 2187,
  19683 + 59049 + 6561 * 4 + 2187 + 729,
  19683 + 59049 + 6561 * 4 + 2187 + 729 + 243,
  19683 + 59049 + 6561 * 4 + 2187 + 729 + 243 + 59049
};
static const int POW3[10] = { 1, 3, 9, 27, 81, 243, 729, 2187, 6561, 19683 };

static int32_t gNumStages = 30;
static int16_t gWeights[MAX_WEIGHTS];
// Layout: [0..59]=bias, [60..119]=mobW, [120..179]=parityW, [180]=invScale
static float gParams[MAX_STAGES * 3 + 1];
static uint16_t B3_ROW[256];

static inline uint64_t transpose64(uint64_t x) {
  uint64_t t;
  t = (x ^ (x >> 7)) & 0x00aa00aa00aa00aaULL;
  x = x ^ t ^ (t << 7);
  t = (x ^ (x >> 14)) & 0x0000cccc0000ccccULL;
  x = x ^ t ^ (t << 14);
  t = (x ^ (x >> 28)) & 0x00000000f0f0f0f0ULL;
  x = x ^ t ^ (t << 28);
  return x;
}

static void init_pattern_tables() {
  for (int m = 0; m < 256; m++) {
    uint16_t v = 0;
    for (int k = 0; k < 8; k++) if (m & (1 << k)) v += (uint16_t)POW3[k];
    B3_ROW[m] = v;
  }
}

#define T4(c0,c1,c2,c3) ((((b[c3]*3+b[c2])*3+b[c1])*3+b[c0]))
#define T5(c0,c1,c2,c3,c4) (((((b[c4]*3+b[c3])*3+b[c2])*3+b[c1])*3+b[c0]))
#define T6(c0,c1,c2,c3,c4,c5) ((((((b[c5]*3+b[c4])*3+b[c3])*3+b[c2])*3+b[c1])*3+b[c0]))
#define T7(c0,c1,c2,c3,c4,c5,c6) (((((((b[c6]*3+b[c5])*3+b[c4])*3+b[c3])*3+b[c2])*3+b[c1])*3+b[c0]))
#define T8(c0,c1,c2,c3,c4,c5,c6,c7) ((((((((b[c7]*3+b[c6])*3+b[c5])*3+b[c4])*3+b[c3])*3+b[c2])*3+b[c1])*3+b[c0]))
#define T9(c0,c1,c2,c3,c4,c5,c6,c7,c8) (((((((((b[c8]*3+b[c7])*3+b[c6])*3+b[c5])*3+b[c4])*3+b[c3])*3+b[c2])*3+b[c1])*3+b[c0]))
#define T10(c0,c1,c2,c3,c4,c5,c6,c7,c8,c9) ((((((((((b[c9]*3+b[c8])*3+b[c7])*3+b[c6])*3+b[c5])*3+b[c4])*3+b[c3])*3+b[c2])*3+b[c1])*3+b[c0]))

static float evaluate_board(uint64_t p, uint64_t o, int mobDiff, int discs) {
  int stage = ((discs - 4) * gNumStages) / 60;
  if (stage < 0) stage = 0;
  if (stage >= gNumStages) stage = gNumStages - 1;

  const int16_t* W = gWeights + stage * STAGE_STRIDE;

  int32_t b[64];
  {
    uint32_t pLo = (uint32_t)p, pHi = (uint32_t)(p >> 32);
    uint32_t oLo = (uint32_t)o, oHi = (uint32_t)(o >> 32);
    for (int i = 0; i < 32; i++) {
      b[i]      = (int32_t)(((pLo >> i) & 1u) | (((oLo >> i) & 1u) << 1));
      b[i + 32] = (int32_t)(((pHi >> i) & 1u) | (((oHi >> i) & 1u) << 1));
    }
  }

  uint64_t pT = transpose64(p);
  uint64_t oT = transpose64(o);

  int32_t sum = 0;

  // 0) corner3x3
  {
    const int16_t* W0 = W + PTYPE_OFFSET[0];
    sum += W0[T9( 0, 1, 2,  8, 9,10, 16,17,18)];
    sum += W0[T9( 7, 6, 5, 15,14,13, 23,22,21)];
    sum += W0[T9(56,57,58, 48,49,50, 40,41,42)];
    sum += W0[T9(63,62,61, 55,54,53, 47,46,45)];
  }

  // 1) edge2x
  {
    const int16_t* W1 = W + PTYPE_OFFSET[1];
    sum += W1[B3_ROW[p & 255] + (B3_ROW[o & 255] << 1) + b[9] * 6561 + b[14] * 19683];
    sum += W1[B3_ROW[(p >> 56) & 255] + (B3_ROW[(o >> 56) & 255] << 1) + b[49] * 6561 + b[54] * 19683];
    sum += W1[B3_ROW[pT & 255] + (B3_ROW[oT & 255] << 1) + b[9] * 6561 + b[49] * 19683];
    sum += W1[B3_ROW[(pT >> 56) & 255] + (B3_ROW[(oT >> 56) & 255] << 1) + b[14] * 6561 + b[54] * 19683];
  }

  // 2) row2
  {
    const int16_t* W2 = W + PTYPE_OFFSET[2];
    sum += W2[B3_ROW[(p >> 8) & 255] + (B3_ROW[(o >> 8) & 255] << 1)];
    sum += W2[B3_ROW[(p >> 48) & 255] + (B3_ROW[(o >> 48) & 255] << 1)];
    sum += W2[B3_ROW[(pT >> 8) & 255] + (B3_ROW[(oT >> 8) & 255] << 1)];
    sum += W2[B3_ROW[(pT >> 48) & 255] + (B3_ROW[(oT >> 48) & 255] << 1)];
  }

  // 3) row3
  {
    const int16_t* W3 = W + PTYPE_OFFSET[3];
    sum += W3[B3_ROW[(p >> 16) & 255] + (B3_ROW[(o >> 16) & 255] << 1)];
    sum += W3[B3_ROW[(p >> 40) & 255] + (B3_ROW[(o >> 40) & 255] << 1)];
    sum += W3[B3_ROW[(pT >> 16) & 255] + (B3_ROW[(oT >> 16) & 255] << 1)];
    sum += W3[B3_ROW[(pT >> 40) & 255] + (B3_ROW[(oT >> 40) & 255] << 1)];
  }

  // 4) row4
  {
    const int16_t* W4 = W + PTYPE_OFFSET[4];
    sum += W4[B3_ROW[(p >> 24) & 255] + (B3_ROW[(o >> 24) & 255] << 1)];
    sum += W4[B3_ROW[(p >> 32) & 255] + (B3_ROW[(o >> 32) & 255] << 1)];
    sum += W4[B3_ROW[(pT >> 24) & 255] + (B3_ROW[(oT >> 24) & 255] << 1)];
    sum += W4[B3_ROW[(pT >> 32) & 255] + (B3_ROW[(oT >> 32) & 255] << 1)];
  }

  // 5) diag8
  {
    const int16_t* W5 = W + PTYPE_OFFSET[5];
    sum += W5[T8( 0, 9,18,27,36,45,54,63)];
    sum += W5[T8( 7,14,21,28,35,42,49,56)];
  }

  // 6) diag7
  {
    const int16_t* W6 = W + PTYPE_OFFSET[6];
    sum += W6[T7( 1,10,19,28,37,46,55)];
    sum += W6[T7( 6,13,20,27,34,41,48)];
    sum += W6[T7(57,50,43,36,29,22,15)];
    sum += W6[T7(62,53,44,35,26,17, 8)];
  }

  // 7) diag6
  {
    const int16_t* W7 = W + PTYPE_OFFSET[7];
    sum += W7[T6( 2,11,20,29,38,47)];
    sum += W7[T6( 5,12,19,26,33,40)];
    sum += W7[T6(58,51,44,37,30,23)];
    sum += W7[T6(61,52,43,34,25,16)];
  }

  // 8) diag5
  {
    const int16_t* W8 = W + PTYPE_OFFSET[8];
    sum += W8[T5( 3,12,21,30,39)];
    sum += W8[T5( 4,11,18,25,32)];
    sum += W8[T5(59,52,45,38,31)];
    sum += W8[T5(60,51,42,33,24)];
  }

  // 9) corner2x5
  {
    const int16_t* W9 = W + PTYPE_OFFSET[9];
    sum += W9[T10( 0, 1, 2, 3, 4,  8, 9,10,11,12)];
    sum += W9[T10( 7, 6, 5, 4, 3, 15,14,13,12,11)];
    sum += W9[T10(56,57,58,59,60, 48,49,50,51,52)];
    sum += W9[T10(63,62,61,60,59, 55,54,53,52,51)];
    sum += W9[T10( 0, 8,16,24,32,  1, 9,17,25,33)];
    sum += W9[T10(56,48,40,32,24, 57,49,41,33,25)];
    sum += W9[T10( 7,15,23,31,39,  6,14,22,30,38)];
    sum += W9[T10(63,55,47,39,31, 62,54,46,38,30)];
  }

  // 10) diag4
  {
    const int16_t* W10 = W + PTYPE_OFFSET[10];
    sum += W10[T4( 4,13,22,31)];
    sum += W10[T4( 3,10,17,24)];
    sum += W10[T4(60,53,46,39)];
    sum += W10[T4(59,50,41,32)];
  }

  int parity = (64 - discs) & 1;
  return gParams[stage]
       + gParams[MAX_STAGES + stage] * (float)mobDiff
       + gParams[MAX_STAGES * 2 + stage] * (float)parity
       + (float)sum * gParams[MAX_STAGES * 3];
}

// ============================================================
// 8-Byte Table 64-bit Zobrist Hashing
// ============================================================
static uint64_t ZP[8][256];
static uint64_t ZO[8][256];

static void init_zobrist_tables() {
  uint32_t s = 0x12345678u;
  auto nxt = [&]() -> uint32_t {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
  };
  uint64_t zp64[64], zo64[64];
  for (int i = 0; i < 64; i++) {
    uint32_t plo = nxt(), phi = nxt();
    uint32_t olo = nxt(), ohi = nxt();
    zp64[i] = ((uint64_t)phi << 32) | (uint64_t)plo;
    zo64[i] = ((uint64_t)ohi << 32) | (uint64_t)olo;
  }
  for (int b = 0; b < 8; b++) {
    for (int m = 0; m < 256; m++) {
      uint64_t hp = 0, ho = 0;
      for (int bit = 0; bit < 8; bit++) {
        if (m & (1 << bit)) {
          hp ^= zp64[b * 8 + bit];
          ho ^= zo64[b * 8 + bit];
        }
      }
      ZP[b][m] = hp;
      ZO[b][m] = ho;
    }
  }
}

static inline uint64_t compute_hash(uint64_t p, uint64_t o) {
  return
    ZP[0][p & 255] ^ ZP[1][(p >> 8) & 255] ^ ZP[2][(p >> 16) & 255] ^ ZP[3][(p >> 24) & 255] ^
    ZP[4][(p >> 32) & 255] ^ ZP[5][(p >> 40) & 255] ^ ZP[6][(p >> 48) & 255] ^ ZP[7][p >> 56] ^
    ZO[0][o & 255] ^ ZO[1][(o >> 8) & 255] ^ ZO[2][(o >> 16) & 255] ^ ZO[3][(o >> 24) & 255] ^
    ZO[4][(o >> 32) & 255] ^ ZO[5][(o >> 40) & 255] ^ ZO[6][(o >> 48) & 255] ^ ZO[7][o >> 56];
}

// ============================================================
// Lockless XOR-Verified 2-Slot Transposition Table (32.0 MB)
// Safe for Multi-Threaded Lazy SMP without mutexes!
// ============================================================
static constexpr int TT_BUCKET_BITS = 20;
static constexpr uint32_t TT_BUCKETS = 1u << TT_BUCKET_BITS; // 1,048,576
static constexpr uint32_t TT_MASK = TT_BUCKETS - 1;
static constexpr uint32_t TT_SIZE = TT_BUCKETS * 2;          // 2,097,152

struct alignas(16) TTEntry {
  uint64_t keyXor;  // h ^ data64 (XOR verification prevents torn-read corruption)
  uint64_t data64;  // [0..31]=float score bits, [32..39]=int8 depth, [40..47]=uint8 packedFlag, [48..55]=int8 move
};

struct TTDecoded {
  float score;
  int8_t depth;
  uint8_t flag;
  int8_t move;
};

static TTEntry gTT[TT_SIZE];
static uint8_t gGen = 1;

static inline uint64_t pack_tt_data(float score, int8_t depth, uint8_t packedFlag, int8_t move) {
  uint32_t sbits;
  __builtin_memcpy(&sbits, &score, 4);
  return (uint64_t)sbits
       | ((uint64_t)(uint8_t)depth << 32)
       | ((uint64_t)packedFlag << 40)
       | ((uint64_t)(uint8_t)move << 48);
}

static inline void unpack_tt_data(uint64_t d, TTDecoded& out) {
  uint32_t sbits = (uint32_t)d;
  __builtin_memcpy(&out.score, &sbits, 4);
  out.depth = (int8_t)((d >> 32) & 0xffu);
  out.flag  = (uint8_t)((d >> 40) & 0xffu);
  out.move  = (int8_t)((d >> 48) & 0xffu);
}

static inline uint32_t tt_bucket(uint64_t h) {
  return (uint32_t)((h ^ (h >> 32)) & TT_MASK);
}

static inline uint64_t tt_load_u64(const uint64_t* ptr) {
#ifdef SINGLE_THREAD
  return *ptr;
#else
  return __atomic_load_n(ptr, __ATOMIC_RELAXED);
#endif
}

static inline void tt_store_u64(uint64_t* ptr, uint64_t val) {
#ifdef SINGLE_THREAD
  *ptr = val;
#else
  __atomic_store_n(ptr, val, __ATOMIC_RELAXED);
#endif
}

static inline bool tt_probe(uint32_t bIdx, uint64_t h, TTDecoded& out) {
  const TTEntry& s0 = gTT[bIdx << 1];
  uint64_t d0 = tt_load_u64(&s0.data64);
  uint64_t k0 = tt_load_u64(&s0.keyXor);
  if ((k0 ^ d0) == h && ((d0 >> 40) & 0xffu) != 0) {
    unpack_tt_data(d0, out);
    return true;
  }
  const TTEntry& s1 = gTT[(bIdx << 1) | 1];
  uint64_t d1 = tt_load_u64(&s1.data64);
  uint64_t k1 = tt_load_u64(&s1.keyXor);
  if ((k1 ^ d1) == h && ((d1 >> 40) & 0xffu) != 0) {
    unpack_tt_data(d1, out);
    return true;
  }
  return false;
}

static inline void tt_store(uint32_t bIdx, uint64_t h, int8_t depth, uint8_t flag, int8_t move, float score) {
  TTEntry& s0 = gTT[bIdx << 1];
  TTEntry& s1 = gTT[(bIdx << 1) | 1];
  uint8_t gen = gGen;
  uint8_t packed = (uint8_t)((gen << 2) | flag);
  uint64_t newData = pack_tt_data(score, depth, packed, move);
  uint64_t newKeyXor = h ^ newData;

  uint64_t d0 = tt_load_u64(&s0.data64);
  uint64_t k0 = tt_load_u64(&s0.keyXor);
  uint8_t f0 = (uint8_t)((d0 >> 40) & 0xffu);

  if (f0 == 0) {
    tt_store_u64(&s0.data64, newData);
    tt_store_u64(&s0.keyXor, newKeyXor);
    return;
  }
  uint64_t origKey0 = k0 ^ d0;
  int8_t depth0 = (int8_t)((d0 >> 32) & 0xffu);
  if (origKey0 == h) {
    if (depth >= depth0 || flag == 1 || (f0 >> 2) != gen) {
      tt_store_u64(&s0.data64, newData);
      tt_store_u64(&s0.keyXor, newKeyXor);
    }
    return;
  }
  bool sameGen = (f0 >> 2) == gen;
  if (!sameGen || depth >= depth0) {
    if (sameGen) {
      tt_store_u64(&s1.data64, d0);
      tt_store_u64(&s1.keyXor, k0);
    }
    tt_store_u64(&s0.data64, newData);
    tt_store_u64(&s0.keyXor, newKeyXor);
  } else {
    tt_store_u64(&s1.data64, newData);
    tt_store_u64(&s1.keyXor, newKeyXor);
  }
}

// ============================================================
// Multi-Thread Contexts, Stacks & Shared Atomic Stop Flag
// ============================================================
static constexpr int MAX_THREADS = 8;
static constexpr int MAX_PLY = 64;
static constexpr int THREAD_STACK_SIZE = 65536; // 64 KB isolated C++ stack per worker

alignas(16) static uint8_t gThreadStacks[MAX_THREADS][THREAD_STACK_SIZE];

static volatile int32_t gStopFlag = 0;

static inline bool is_stopped() {
#ifdef SINGLE_THREAD
  return gStopFlag != 0;
#else
  return __atomic_load_n(&gStopFlag, __ATOMIC_RELAXED) != 0;
#endif
}

static inline void set_stop(int32_t v) {
#ifdef SINGLE_THREAD
  gStopFlag = v;
#else
  __atomic_store_n(&gStopFlag, v, __ATOMIC_RELEASE);
#endif
}

struct alignas(64) ThreadCtx {
  int8_t   plyMoves[MAX_PLY][32];
  float    plyScores[MAX_PLY][32];
  int32_t  plyPrio[MAX_PLY][32];
  uint64_t plyNP[MAX_PLY][32];
  uint64_t plyNO[MAX_PLY][32];

  uint64_t nodes;
  double   deadline;
  double   result[6]; // [sq, score, depth, nodes, exact (0=mid,1=exact/refined,2=wld), elapsedMs]
  uint32_t rngState;
  uint32_t outHi;
  int32_t  tid;
  bool     aborted;
  bool     useMPC;
  bool     useEndgMPC;
};

static ThreadCtx gCtx[MAX_THREADS];

static inline float rand_f32(ThreadCtx& ctx) {
  uint32_t x = ctx.rngState;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  ctx.rngState = x;
  return (float)(x & 0x00ffffffu) * (1.0f / 16777216.0f);
}

static inline bool check_abort(ThreadCtx& ctx) {
  if (is_stopped()) {
    ctx.aborted = true;
    return true;
  }
  if (ctx.tid == 0) {
    if (now_ms() >= ctx.deadline) {
      set_stop(1);
      ctx.aborted = true;
      return true;
    }
  } else {
    if (now_ms() >= ctx.deadline + 200.0) {
      ctx.aborted = true;
      return true;
    }
  }
  return false;
}

// ============================================================
// Search Tables & Calibrated Midgame + Endgame MPC
// ============================================================
static const int16_t SQ_PRIORITY[64] = {
  100, -20, 12,  6,  6, 12, -20, 100,
  -20, -40, -2, -2, -2, -2, -40, -20,
   12,  -2,  5,  1,  1,  5,  -2,  12,
    6,  -2,  1,  1,  1,  1,  -2,   6,
    6,  -2,  1,  1,  1,  1,  -2,   6,
   12,  -2,  5,  1,  1,  5,  -2,  12,
  -20, -40, -2, -2, -2, -2, -40, -20,
  100, -20, 12,  6,  6, 12, -20, 100
};

static uint8_t SQ_QUAD[64];

struct MPCStage {
  int8_t shallowD;
  float invA;
  float bBias;
  float sigma;
};

static constexpr float MPC_T = 2.10f;

static const MPCStage MPC_S1[19] = {
  { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 },
  { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 },
  { 2, 1.0f / 1.0253f, -1.2087f, 3.8807f },
  { 3, 1.0f / 1.0199f,  1.4684f, 3.4541f },
  { 4, 1.0f / 1.0057f, -0.7969f, 3.1000f },
  { 5, 1.0f / 1.0044f,  0.4491f, 3.0000f },
  { 6, 1.0f / 1.0050f, -0.7500f, 3.0000f },
  { 7, 1.0f / 1.0050f,  0.5500f, 2.9500f },
  { 8, 1.0f / 1.0040f, -0.6500f, 2.9500f },
  { 9, 1.0f / 1.0040f,  0.5000f, 2.9000f },
  { 10, 1.0f / 1.0030f, -0.6000f, 2.9000f },
  { 11, 1.0f / 1.0030f,  0.4500f, 2.8500f },
  { 12, 1.0f / 1.0020f, -0.5500f, 2.8500f }
};

static const MPCStage MPC_S2[19] = {
  { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 },
  { 1, 1.0f / 1.0342f,  0.2344f, 3.5983f },
  { 2, 1.0f / 1.0244f, -0.2425f, 3.0343f },
  { 3, 1.0f / 0.9968f,  0.9415f, 2.8000f },
  { 4, 1.0f / 1.0066f, -1.0968f, 2.9789f },
  { 5, 1.0f / 1.0036f,  0.8703f, 2.6500f },
  { 6, 1.0f / 0.9992f, -0.9762f, 2.5500f },
  { 7, 1.0f / 1.0110f,  0.5594f, 2.5000f },
  { 8, 1.0f / 1.0040f, -0.7000f, 2.5000f },
  { 9, 1.0f / 1.0040f,  0.4500f, 2.4500f },
  { 10, 1.0f / 1.0030f, -0.6000f, 2.4500f },
  { 11, 1.0f / 1.0030f,  0.4000f, 2.4000f },
  { 12, 1.0f / 1.0020f, -0.5000f, 2.4000f },
  { 13, 1.0f / 1.0020f,  0.3500f, 2.4000f },
  { 14, 1.0f / 1.0020f, -0.4500f, 2.4000f }
};

static constexpr float ENDG_MPC_T = 2.00f;

static const MPCStage ENDG_MPC_S1[29] = {
  { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 },
  { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 },
  { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 },
  { 2, 1.0f / 1.0600f,  1.6680f, 6.9584f },
  { 2, 1.0f / 1.0466f,  1.4314f, 7.0891f },
  { 2, 1.0f / 1.0333f,  1.1948f, 7.2198f },
  { 2, 1.0f / 1.0422f,  1.1325f, 7.5795f },
  { 2, 1.0f / 1.0512f,  1.0703f, 7.9392f },
  { 2, 1.0f / 1.0131f,  0.8360f, 8.0120f },
  { 2, 1.0f / 0.9751f,  0.6017f, 8.0849f },
  { 2, 1.0f / 1.0207f,  0.2725f, 7.9119f },
  { 2, 1.0f / 1.0663f, -0.0566f, 7.7389f },
  { 2, 1.0f / 1.0905f,  0.0631f, 7.6275f },
  { 2, 1.0f / 1.1148f,  0.1828f, 7.5161f },
  { 2, 1.0f / 1.0900f,  0.1000f, 7.6500f },
  { 2, 1.0f / 1.0700f,  0.0000f, 7.8000f },
  { 2, 1.0f / 1.0600f,  0.0000f, 7.9000f },
  { 2, 1.0f / 1.0500f,  0.0000f, 8.0000f },
  { 2, 1.0f / 1.0400f,  0.0000f, 8.1000f },
  { 2, 1.0f / 1.0400f,  0.0000f, 8.2000f }
};

static const MPCStage ENDG_MPC_S2[29] = {
  { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 },
  { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 },
  { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 },
  { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 },
  { 0, 0, 0, 0 }, { 0, 0, 0, 0 },
  { 4, 1.0f / 1.0029f,  1.1363f, 6.6956f },
  { 4, 1.0f / 1.0078f,  0.6620f, 6.8411f },
  { 4, 1.0f / 1.0127f,  0.1877f, 6.9866f },
  { 4, 1.0f / 1.0376f,  0.0221f, 6.7585f },
  { 4, 1.0f / 1.0625f, -0.1435f, 6.5304f },
  { 4, 1.0f / 1.0500f, -0.1500f, 6.6500f },
  { 4, 1.0f / 1.0400f, -0.1500f, 6.8000f },
  { 4, 1.0f / 1.0300f, -0.1500f, 6.9500f },
  { 4, 1.0f / 1.0250f, -0.1500f, 7.1000f },
  { 4, 1.0f / 1.0200f, -0.1500f, 7.2500f },
  { 4, 1.0f / 1.0200f, -0.1500f, 7.4000f }
};

static inline int extract_moves(uint64_t m, int8_t* out) {
  int n = 0;
  while (m) {
    out[n++] = (int8_t)ctz64(m);
    m &= m - 1;
  }
  return n;
}

static inline uint32_t quadrant_parity_mask(uint64_t e) {
  return
    (uint32_t)(popcnt64(e & 0x000000000f0f0f0fULL) & 1) |
    ((uint32_t)(popcnt64(e & 0x00000000f0f0f0f0ULL) & 1) << 1) |
    ((uint32_t)(popcnt64(e & 0x0f0f0f0f00000000ULL) & 1) << 2) |
    ((uint32_t)(popcnt64(e & 0xf0f0f0f000000000ULL) & 1) << 3);
}

static float negascout(ThreadCtx& ctx, uint64_t p, uint64_t o, int depth, float alpha, float beta, bool passed, int empty, int ply);

// ============================================================
// Ultra-Fast Endgame Solver (Thread-Safe)
// ============================================================
static inline int endgame1(ThreadCtx& ctx, uint64_t p, uint64_t o, int sq) {
  ctx.nodes++;
  uint64_t fl = get_flips(p, o, sq);
  if (fl) {
    return ((popcnt64(p) + popcnt64(fl)) << 1) - 62;
  }
  fl = get_flips(o, p, sq);
  int pc = popcnt64(p);
  if (fl) {
    return ((pc - popcnt64(fl)) << 1) - 64;
  }
  int d = (pc << 1) - 63;
  return d > 0 ? d + 1 : d - 1;
}

static int endgame2(ThreadCtx& ctx, uint64_t p, uint64_t o, int alpha, int beta, bool passed, int sq1, int sq2) {
  ctx.nodes++;
  int best = -65;
  bool played = false;

  uint64_t fl = get_flips(p, o, sq1);
  if (fl) {
    played = true;
    int sc = -endgame1(ctx, o ^ fl, p | (1ULL << sq1) | fl, sq2);
    if (sc >= beta) return sc;
    best = sc;
    if (sc > alpha) alpha = sc;
  }

  fl = get_flips(p, o, sq2);
  if (fl) {
    played = true;
    int sc = -endgame1(ctx, o ^ fl, p | (1ULL << sq2) | fl, sq1);
    if (sc > best) best = sc;
  }

  if (!played) {
    if (passed) return official_final_diff(p, o);
    return -endgame2(ctx, o, p, -beta, -alpha, true, sq1, sq2);
  }
  return best;
}

static int endgame3(ThreadCtx& ctx, uint64_t p, uint64_t o, int alpha, int beta, bool passed, int s0, int s1, int s2) {
  ctx.nodes++;
  int best = -65;
  bool played = false;

  uint64_t fl = get_flips(p, o, s0);
  if (fl) {
    played = true;
    int sc = -endgame2(ctx, o ^ fl, p | (1ULL << s0) | fl, -beta, -alpha, false, s1, s2);
    if (sc >= beta) return sc;
    best = sc;
    if (sc > alpha) alpha = sc;
  }

  fl = get_flips(p, o, s1);
  if (fl) {
    played = true;
    int sc = -endgame2(ctx, o ^ fl, p | (1ULL << s1) | fl, -beta, -alpha, false, s0, s2);
    if (sc >= beta) return sc;
    if (sc > best) { best = sc; if (sc > alpha) alpha = sc; }
  }

  fl = get_flips(p, o, s2);
  if (fl) {
    played = true;
    int sc = -endgame2(ctx, o ^ fl, p | (1ULL << s2) | fl, -beta, -alpha, false, s0, s1);
    if (sc > best) best = sc;
  }

  if (!played) {
    if (passed) return official_final_diff(p, o);
    return -endgame3(ctx, o, p, -beta, -alpha, true, s0, s1, s2);
  }
  return best;
}

static int endgame4(ThreadCtx& ctx, uint64_t p, uint64_t o, int alpha, int beta, bool passed, int s0, int s1, int s2, int s3) {
  ctx.nodes++;
  int best = -65;
  bool played = false;

  uint64_t fl = get_flips(p, o, s0);
  if (fl) {
    played = true;
    int sc = -endgame3(ctx, o ^ fl, p | (1ULL << s0) | fl, -beta, -alpha, false, s1, s2, s3);
    if (sc >= beta) return sc;
    best = sc;
    if (sc > alpha) alpha = sc;
  }

  fl = get_flips(p, o, s1);
  if (fl) {
    played = true;
    int sc = -endgame3(ctx, o ^ fl, p | (1ULL << s1) | fl, -beta, -alpha, false, s0, s2, s3);
    if (sc >= beta) return sc;
    if (sc > best) { best = sc; if (sc > alpha) alpha = sc; }
  }

  fl = get_flips(p, o, s2);
  if (fl) {
    played = true;
    int sc = -endgame3(ctx, o ^ fl, p | (1ULL << s2) | fl, -beta, -alpha, false, s0, s1, s3);
    if (sc >= beta) return sc;
    if (sc > best) { best = sc; if (sc > alpha) alpha = sc; }
  }

  fl = get_flips(p, o, s3);
  if (fl) {
    played = true;
    int sc = -endgame3(ctx, o ^ fl, p | (1ULL << s3) | fl, -beta, -alpha, false, s0, s1, s2);
    if (sc > best) best = sc;
  }

  if (!played) {
    if (passed) return official_final_diff(p, o);
    return -endgame4(ctx, o, p, -beta, -alpha, true, s0, s1, s2, s3);
  }
  return best;
}

static int endgame_solve(ThreadCtx& ctx, uint64_t p, uint64_t o, int alpha, int beta, bool passed, int empty, int ply) {
  if (empty <= 4) {
    uint64_t e = ~(p | o);
    if (empty == 1) {
      return endgame1(ctx, p, o, ctz64(e));
    }
    int s0 = ctz64(e); e &= e - 1;
    int s1 = ctz64(e); e &= e - 1;
    if (empty == 2) return endgame2(ctx, p, o, alpha, beta, passed, s0, s1);
    int s2 = ctz64(e); e &= e - 1;
    uint32_t qMask = quadrant_parity_mask(~(p | o));
    if (empty == 3) {
      if (!((qMask >> SQ_QUAD[s0]) & 1u)) {
        if ((qMask >> SQ_QUAD[s1]) & 1u) { int t = s0; s0 = s1; s1 = t; }
        else if ((qMask >> SQ_QUAD[s2]) & 1u) { int t = s0; s0 = s2; s2 = t; }
      }
      return endgame3(ctx, p, o, alpha, beta, passed, s0, s1, s2);
    }
    int s3 = ctz64(e);
    if (qMask) {
      if (!((qMask >> SQ_QUAD[s0]) & 1u)) {
        if ((qMask >> SQ_QUAD[s3]) & 1u) { int t = s0; s0 = s3; s3 = t; }
        else if ((qMask >> SQ_QUAD[s2]) & 1u) { int t = s0; s0 = s2; s2 = t; }
        else if ((qMask >> SQ_QUAD[s1]) & 1u) { int t = s0; s0 = s1; s1 = t; }
      }
      if (!((qMask >> SQ_QUAD[s1]) & 1u)) {
        if ((qMask >> SQ_QUAD[s3]) & 1u) { int t = s1; s1 = s3; s3 = t; }
        else if ((qMask >> SQ_QUAD[s2]) & 1u) { int t = s1; s1 = s2; s2 = t; }
      }
    }
    return endgame4(ctx, p, o, alpha, beta, passed, s0, s1, s2, s3);
  }

  ctx.nodes++;
  if ((ctx.nodes & 8191ULL) == 0 && check_abort(ctx)) {
    return 0;
  }

  if (empty >= 7) {
    int stabScore;
    if (stability_cutoff(p, o, alpha, beta, stabScore)) return stabScore;
  }

  uint64_t moves = get_moves(p, o);
  if (!moves) {
    if (passed) return official_final_diff(p, o);
    return -endgame_solve(ctx, o, p, -beta, -alpha, true, empty, ply);
  }

  uint64_t h = 0;
  uint32_t bIdx = 0;
  int ttBest = -1;
  const int8_t reqDepth = (int8_t)((ctx.useEndgMPC ? 32 : 64) + empty);

  if (empty >= 7) {
    h = compute_hash(p, o);
    bIdx = tt_bucket(h);
    TTDecoded hit;
    if (tt_probe(bIdx, h, hit)) {
      ttBest = hit.move;
      if (hit.depth >= reqDepth) {
        uint8_t fl = hit.flag & 3u;
        int sc = (int)hit.score;
        if (fl == 1) return sc;
        if (fl == 2 && sc > alpha) alpha = sc;
        else if (fl == 3 && sc < beta) beta = sc;
        if (alpha >= beta) return sc;
      }
    }
  }

  if (ctx.useEndgMPC && empty >= 12 && beta == alpha + 1 && beta < 64 && alpha > -64) {
    int eIdx = empty <= 28 ? empty : 28;
    const MPCStage stages[2] = { ENDG_MPC_S1[eIdx], ENDG_MPC_S2[eIdx] };
    for (int st = 0; st < 2; st++) {
      int sd = stages[st].shallowD;
      if (sd <= 0 || sd >= empty - 4) continue;
      float margin = ENDG_MPC_T * stages[st].sigma;
      float invA = stages[st].invA;
      float bBias = stages[st].bBias;

      bool prevMPC = ctx.useMPC;
      ctx.useMPC = (sd >= 7);

      float betaBound = (margin + (float)beta - bBias) * invA;
      if (betaBound < 62.0f) {
        float sc = negascout(ctx, p, o, sd, betaBound - 0.02f, betaBound, passed, empty, ply);
        ctx.useMPC = prevMPC;
        if (ctx.aborted) return 0;
        if (sc >= betaBound) return beta;
      } else {
        ctx.useMPC = prevMPC;
      }

      ctx.useMPC = (sd >= 7);
      float alphaBound = (-margin + (float)alpha - bBias) * invA;
      if (alphaBound > -62.0f) {
        float sc = negascout(ctx, p, o, sd, alphaBound, alphaBound + 0.02f, passed, empty, ply);
        ctx.useMPC = prevMPC;
        if (ctx.aborted) return 0;
        if (sc <= alphaBound) return alpha;
      } else {
        ctx.useMPC = prevMPC;
      }
    }
  }

  const int origAlpha = alpha;
  int best = -65;
  int bestSq = -1;
  bool searchedFirst = false;

  if (ttBest >= 0 && ((moves >> ttBest) & 1ULL)) {
    uint64_t fl = get_flips(p, o, ttBest);
    int sc = -endgame_solve(ctx, o ^ fl, p | (1ULL << ttBest) | fl, -beta, -alpha, false, empty - 1, ply + 1);
    if (ctx.aborted) return 0;
    best = sc;
    bestSq = ttBest;
    searchedFirst = true;
    if (sc > alpha) {
      alpha = sc;
      if (alpha >= beta) {
        if (empty >= 7) tt_store(bIdx, h, reqDepth, 2, (int8_t)bestSq, (float)best);
        return best;
      }
    }
  } else {
    ttBest = -1;
  }

  int8_t* mvs = ctx.plyMoves[ply];
  int n = extract_moves(moves, mvs);

  if (empty <= 7) {
    uint32_t qMask = quadrant_parity_mask(~(p | o));
    if (n > 1 && qMask) {
      int w = 0;
      for (int i = 0; i < n; i++) {
        int8_t sq = mvs[i];
        if ((qMask >> SQ_QUAD[sq]) & 1u) {
          if (i != w) { mvs[i] = mvs[w]; mvs[w] = sq; }
          w++;
        }
      }
    }
    for (int i = 0; i < n; i++) {
      int sq = mvs[i];
      if (sq == ttBest) continue;
      uint64_t fl = get_flips(p, o, sq);
      uint64_t np = o ^ fl;
      uint64_t no = p | (1ULL << sq) | fl;
      int sc;
      if (!searchedFirst) {
        searchedFirst = true;
        sc = -endgame_solve(ctx, np, no, -beta, -alpha, false, empty - 1, ply + 1);
      } else {
        sc = -endgame_solve(ctx, np, no, -alpha - 1, -alpha, false, empty - 1, ply + 1);
        if (sc > alpha && sc < beta && !ctx.aborted) {
          sc = -endgame_solve(ctx, np, no, -beta, -sc, false, empty - 1, ply + 1);
        }
      }
      if (ctx.aborted) return 0;
      if (sc > best) {
        best = sc;
        bestSq = sq;
        if (sc > alpha) {
          alpha = sc;
          if (alpha >= beta) break;
        }
      }
    }
    if (empty >= 7 && !ctx.aborted) {
      uint8_t fl = best <= origAlpha ? 3 : (best >= beta ? 2 : 1);
      tt_store(bIdx, h, reqDepth, fl, (int8_t)bestSq, (float)best);
    }
    return best;
  }

  uint32_t qMask = quadrant_parity_mask(~(p | o));
  const bool doETC = empty >= 10;
  const int8_t childReqDepth = (int8_t)(reqDepth - 1);
  int mCnt = 0;
  int32_t* prio = ctx.plyPrio[ply];
  uint64_t* nps = ctx.plyNP[ply];
  uint64_t* nos = ctx.plyNO[ply];

  for (int i = 0; i < n; i++) {
    int sq = mvs[i];
    if (sq == ttBest) continue;
    uint64_t fl = get_flips(p, o, sq);
    uint64_t np = o ^ fl;
    uint64_t no = p | (1ULL << sq) | fl;

    bool hasTTScore = false;
    float ttOrderSc = 0.0f;

    if (doETC) {
      uint64_t ch = compute_hash(np, no);
      uint32_t cb = tt_bucket(ch);
      TTDecoded chit;
      if (tt_probe(cb, ch, chit)) {
        uint8_t cfl = chit.flag & 3u;
        int csc = -(int)chit.score;
        if (chit.depth >= childReqDepth && (cfl == 1 || cfl == 3) && csc >= beta) {
          tt_store(bIdx, h, reqDepth, 2, (int8_t)sq, (float)csc);
          return csc;
        }
        if (chit.depth >= 2 && (cfl == 1 || cfl == 3)) {
          hasTTScore = true;
          ttOrderSc = -chit.score;
        }
      }
    }

    int parityBonus = ((qMask >> SQ_QUAD[sq]) & 1u) ? 48 : 0;
    int oppMob = popcnt64(get_moves(np, no));
    int32_t pr;
    if (empty >= 15) {
      float ev;
      if (hasTTScore) {
        ev = ttOrderSc;
      } else if (empty >= 17) {
        bool prevMPC = ctx.useMPC;
        ctx.useMPC = false;
        ev = -negascout(ctx, np, no, 1, -65.0f, 65.0f, false, empty - 1, ply + 1);
        ctx.useMPC = prevMPC;
        if (ctx.aborted) return 0;
      } else {
        int myMob = popcnt64(get_moves(no, np));
        ev = -evaluate_board(np, no, oppMob - myMob, 65 - empty);
      }
      pr = (int32_t)(ev * 14.0f) + parityBonus - oppMob * 14;
    } else if (empty >= 14) {
      int myMob = popcnt64(get_moves(no, np));
      float ev = hasTTScore ? ttOrderSc : -evaluate_board(np, no, oppMob - myMob, 65 - empty);
      pr = (int32_t)(ev * 12.0f) + parityBonus - oppMob * 14;
    } else {
      pr = parityBonus - oppMob * 16 + SQ_PRIORITY[sq];
    }

    mvs[mCnt] = (int8_t)sq;
    prio[mCnt] = pr;
    nps[mCnt] = np;
    nos[mCnt] = no;
    mCnt++;
  }

  for (int i = 1; i < mCnt; i++) {
    int32_t kp = prio[i];
    int8_t km = mvs[i];
    uint64_t knp = nps[i], kno = nos[i];
    int j = i - 1;
    while (j >= 0 && prio[j] < kp) {
      prio[j + 1] = prio[j];
      mvs[j + 1] = mvs[j];
      nps[j + 1] = nps[j];
      nos[j + 1] = nos[j];
      j--;
    }
    prio[j + 1] = kp;
    mvs[j + 1] = km;
    nps[j + 1] = knp;
    nos[j + 1] = kno;
  }

  for (int i = 0; i < mCnt; i++) {
    uint64_t np = nps[i], no = nos[i];
    int sc;
    if (!searchedFirst) {
      searchedFirst = true;
      sc = -endgame_solve(ctx, np, no, -beta, -alpha, false, empty - 1, ply + 1);
    } else {
      sc = -endgame_solve(ctx, np, no, -alpha - 1, -alpha, false, empty - 1, ply + 1);
      if (sc > alpha && sc < beta && !ctx.aborted) {
        sc = -endgame_solve(ctx, np, no, -beta, -sc, false, empty - 1, ply + 1);
      }
    }
    if (ctx.aborted) return 0;
    if (sc > best) {
      best = sc;
      bestSq = mvs[i];
      if (sc > alpha) {
        alpha = sc;
        if (alpha >= beta) break;
      }
    }
  }

  if (!ctx.aborted) {
    uint8_t fl = best <= origAlpha ? 3 : (best >= beta ? 2 : 1);
    tt_store(bIdx, h, reqDepth, fl, (int8_t)bestSq, (float)best);
  }
  return best;
}

// ============================================================
// Midgame Negascout (Thread-Safe)
// ============================================================
static float negascout(ThreadCtx& ctx, uint64_t p, uint64_t o, int depth, float alpha, float beta, bool passed, int empty, int ply) {
  ctx.nodes++;
  if ((ctx.nodes & 4095ULL) == 0 && check_abort(ctx)) {
    return 0.0f;
  }
  if (empty == 0) return (float)(popcnt64(p) - popcnt64(o));

  uint64_t moves = get_moves(p, o);
  if (!moves) {
    if (passed) return (float)official_final_diff(p, o);
    return -negascout(ctx, o, p, depth, -beta, -alpha, true, empty, ply);
  }

  if (depth <= 0) {
    int mobP = popcnt64(moves);
    int mobO = popcnt64(get_moves(o, p));
    return evaluate_board(p, o, mobP - mobO, 64 - empty);
  }

  uint64_t h = compute_hash(p, o);
  uint32_t bIdx = tt_bucket(h);
  int ttBest = -1;
  {
    TTDecoded hit;
    if (tt_probe(bIdx, h, hit)) {
      ttBest = hit.move;
      if (hit.depth >= depth) {
        uint8_t fl = hit.flag & 3u;
        float sc = hit.score;
        if (fl == 1) return sc;
        if (fl == 2 && sc > alpha) alpha = sc;
        else if (fl == 3 && sc < beta) beta = sc;
        if (alpha >= beta) return sc;
      }
    }
  }

  if (ctx.useMPC && depth >= 5 && empty > depth + 2 && (beta - alpha) <= 0.05f && beta < 60.0f && alpha > -60.0f) {
    int dIdx = depth <= 18 ? depth : 18;
    const MPCStage stages[2] = { MPC_S1[dIdx], MPC_S2[dIdx] };
    for (int st = 0; st < 2; st++) {
      int sd = stages[st].shallowD;
      if (sd <= 0) continue;
      float margin = MPC_T * stages[st].sigma;
      float invA = stages[st].invA;
      float bBias = stages[st].bBias;

      bool prevMPC = ctx.useMPC;
      if (sd < 7) ctx.useMPC = false;

      float betaBound = (margin + beta - bBias) * invA;
      if (betaBound < 62.0f) {
        float sc = negascout(ctx, p, o, sd, betaBound - 0.02f, betaBound, passed, empty, ply);
        ctx.useMPC = prevMPC;
        if (ctx.aborted) return 0.0f;
        if (sc >= betaBound) return beta;
      } else {
        ctx.useMPC = prevMPC;
      }

      if (sd < 7) ctx.useMPC = false;
      float alphaBound = (-margin + alpha - bBias) * invA;
      if (alphaBound > -62.0f) {
        float sc = negascout(ctx, p, o, sd, alphaBound, alphaBound + 0.02f, passed, empty, ply);
        ctx.useMPC = prevMPC;
        if (ctx.aborted) return 0.0f;
        if (sc <= alphaBound) return alpha;
      } else {
        ctx.useMPC = prevMPC;
      }
    }
  }

  const float origAlpha = alpha;
  float best = -1e9f;
  int bestSq = -1;
  bool searchedFirst = false;

  if (ttBest >= 0 && ((moves >> ttBest) & 1ULL)) {
    uint64_t fl = get_flips(p, o, ttBest);
    float sc = -negascout(ctx, o ^ fl, p | (1ULL << ttBest) | fl, depth - 1, -beta, -alpha, false, empty - 1, ply + 1);
    if (ctx.aborted) return 0.0f;
    best = sc;
    bestSq = ttBest;
    searchedFirst = true;
    if (sc > alpha) {
      alpha = sc;
      if (alpha >= beta) {
        tt_store(bIdx, h, (int8_t)depth, 2, (int8_t)bestSq, best);
        return best;
      }
    }
  } else {
    ttBest = -1;
  }

  int8_t* mvs = ctx.plyMoves[ply];
  int n = extract_moves(moves, mvs);

  if (depth < 3) {
    int32_t* prio = ctx.plyPrio[ply];
    if (n > 1) {
      for (int i = 0; i < n; i++) prio[i] = SQ_PRIORITY[mvs[i]];
      for (int i = 1; i < n; i++) {
        int32_t kp = prio[i];
        int8_t km = mvs[i];
        int j = i - 1;
        while (j >= 0 && prio[j] < kp) {
          prio[j + 1] = prio[j];
          mvs[j + 1] = mvs[j];
          j--;
        }
        prio[j + 1] = kp;
        mvs[j + 1] = km;
      }
    }
    for (int i = 0; i < n; i++) {
      int sq = mvs[i];
      if (sq == ttBest) continue;
      uint64_t fl = get_flips(p, o, sq);
      uint64_t np = o ^ fl;
      uint64_t no = p | (1ULL << sq) | fl;
      float sc;
      if (!searchedFirst) {
        searchedFirst = true;
        sc = -negascout(ctx, np, no, depth - 1, -beta, -alpha, false, empty - 1, ply + 1);
      } else {
        sc = -negascout(ctx, np, no, depth - 1, -alpha - 0.01f, -alpha, false, empty - 1, ply + 1);
        if (sc > alpha && sc < beta && !ctx.aborted) {
          sc = -negascout(ctx, np, no, depth - 1, -beta, -sc, false, empty - 1, ply + 1);
        }
      }
      if (ctx.aborted) return 0.0f;
      if (sc > best) {
        best = sc;
        bestSq = sq;
        if (sc > alpha) {
          alpha = sc;
          if (alpha >= beta) break;
        }
      }
    }
    if (!ctx.aborted) {
      uint8_t fl = best <= origAlpha ? 3 : (best >= beta ? 2 : 1);
      tt_store(bIdx, h, (int8_t)depth, fl, (int8_t)bestSq, best);
    }
    return best;
  }

  const bool doETC = depth >= 4;
  const int8_t childReqDepth = (int8_t)(depth - 1);
  int mCnt = 0;
  float* scs = ctx.plyScores[ply];
  uint64_t* nps = ctx.plyNP[ply];
  uint64_t* nos = ctx.plyNO[ply];

  for (int i = 0; i < n; i++) {
    int sq = mvs[i];
    if (sq == ttBest) continue;
    uint64_t fl = get_flips(p, o, sq);
    uint64_t np = o ^ fl;
    uint64_t no = p | (1ULL << sq) | fl;

    float orderSc = -1e9f;
    if (doETC) {
      uint64_t ch = compute_hash(np, no);
      uint32_t cb = tt_bucket(ch);
      TTDecoded chit;
      if (tt_probe(cb, ch, chit)) {
        uint8_t cfl = chit.flag & 3u;
        float csc = -chit.score;
        if (chit.depth >= childReqDepth && (cfl == 1 || cfl == 3) && csc >= beta) {
          tt_store(bIdx, h, (int8_t)depth, 2, (int8_t)sq, csc);
          return csc;
        }
        if (chit.depth >= 2 && (cfl == 1 || cfl == 3)) {
          orderSc = csc;
        }
      }
    }

    if (orderSc <= -1e8f) {
      int mob1 = popcnt64(get_moves(np, no));
      int mob2 = popcnt64(get_moves(no, np));
      orderSc = -evaluate_board(np, no, mob1 - mob2, 65 - empty);
    }

    mvs[mCnt] = (int8_t)sq;
    scs[mCnt] = orderSc;
    nps[mCnt] = np;
    nos[mCnt] = no;
    mCnt++;
  }

  for (int i = 1; i < mCnt; i++) {
    float ks = scs[i];
    int8_t km = mvs[i];
    uint64_t knp = nps[i], kno = nos[i];
    int j = i - 1;
    while (j >= 0 && scs[j] < ks) {
      scs[j + 1] = scs[j];
      mvs[j + 1] = mvs[j];
      nps[j + 1] = nps[j];
      nos[j + 1] = nos[j];
      j--;
    }
    scs[j + 1] = ks;
    mvs[j + 1] = km;
    nps[j + 1] = knp;
    nos[j + 1] = kno;
  }

  for (int i = 0; i < mCnt; i++) {
    uint64_t np = nps[i], no = nos[i];
    float sc;
    if (!searchedFirst) {
      searchedFirst = true;
      sc = -negascout(ctx, np, no, depth - 1, -beta, -alpha, false, empty - 1, ply + 1);
    } else {
      sc = -negascout(ctx, np, no, depth - 1, -alpha - 0.01f, -alpha, false, empty - 1, ply + 1);
      if (sc > alpha && sc < beta && !ctx.aborted) {
        sc = -negascout(ctx, np, no, depth - 1, -beta, -sc, false, empty - 1, ply + 1);
      }
    }
    if (ctx.aborted) return 0.0f;
    if (sc > best) {
      best = sc;
      bestSq = mvs[i];
      if (sc > alpha) {
        alpha = sc;
        if (alpha >= beta) break;
      }
    }
  }

  if (!ctx.aborted) {
    uint8_t fl = best <= origAlpha ? 3 : (best >= beta ? 2 : 1);
    tt_store(bIdx, h, (int8_t)depth, fl, (int8_t)bestSq, best);
  }
  return best;
}

static inline void promote_root_move(int n, int8_t* mvs, uint64_t* nps, uint64_t* nos, int targetSq) {
  for (int i = 1; i < n; i++) {
    if (mvs[i] == targetSq) {
      int8_t tm = mvs[0]; mvs[0] = mvs[i]; mvs[i] = tm;
      uint64_t tp = nps[0]; nps[0] = nps[i]; nps[i] = tp;
      uint64_t to = nos[0]; nos[0] = nos[i]; nos[i] = to;
      break;
    }
  }
}

static inline void rotate_non_pv_moves(int n, int8_t* mvs, uint64_t* nps, uint64_t* nos, int shift) {
  if (n <= 2) return;
  int tail = n - 1;
  shift = shift % tail;
  if (shift <= 0) return;
  int8_t tm[32];
  uint64_t tp[32], to[32];
  for (int i = 0; i < tail; i++) {
    int src = 1 + ((i + shift) % tail);
    tm[i] = mvs[src];
    tp[i] = nps[src];
    to[i] = nos[src];
  }
  for (int i = 0; i < tail; i++) {
    mvs[1 + i] = tm[i];
    nps[1 + i] = tp[i];
    nos[1 + i] = to[i];
  }
}

// ============================================================
// Exported WASM Interface
// ============================================================
extern "C" {

EXPORT void init_engine() {
  init_pattern_tables();
  init_zobrist_tables();
  for (int sq = 0; sq < 64; sq++) {
    int r = sq >> 3, c = sq & 7;
    SQ_QUAD[sq] = (uint8_t)((r >= 4 ? 2 : 0) | (c >= 4 ? 1 : 0));
  }
  memset(gTT, 0, sizeof(gTT));
  memset(gCtx, 0, sizeof(gCtx));
  for (int t = 0; t < MAX_THREADS; t++) {
    gCtx[t].tid = t;
    gCtx[t].rngState = 2463534242u ^ ((uint32_t)(t + 1) * 0x9e3779b9u);
  }
  gGen = 1;
  gNumStages = 30;
  set_stop(0);
}

EXPORT void set_num_stages(int32_t n) {
  if (n < 1) n = 1;
  if (n > MAX_STAGES) n = MAX_STAGES;
  gNumStages = n;
}

EXPORT int32_t get_num_stages() {
  return gNumStages;
}

EXPORT int32_t get_max_stages() {
  return MAX_STAGES;
}

EXPORT int32_t get_max_threads() {
  return MAX_THREADS;
}

EXPORT uint32_t get_thread_stack_top(int32_t tid) {
  if (tid < 0) tid = 0;
  if (tid >= MAX_THREADS) tid = MAX_THREADS - 1;
  uintptr_t top = (uintptr_t)(gThreadStacks[tid] + THREAD_STACK_SIZE);
  return (uint32_t)(top & ~15u);
}

EXPORT void clear_tt() {
  memset(gTT, 0, sizeof(gTT));
  gGen = 1;
}

EXPORT int16_t* get_weights_ptr() {
  return gWeights;
}

EXPORT float* get_params_ptr() {
  return gParams;
}

EXPORT double* get_result_ptr() {
  return gCtx[0].result;
}

EXPORT double* get_thread_result_ptr(int32_t tid) {
  if (tid < 0 || tid >= MAX_THREADS) tid = 0;
  return gCtx[tid].result;
}

EXPORT uint32_t get_out_hi() {
  return gCtx[0].outHi;
}

EXPORT void wasm_prepare_search() {
  set_stop(0);
  gGen = (uint8_t)((gGen + 1) & 63u);
  if (gGen == 0) gGen = 1;
  for (int t = 0; t < MAX_THREADS; t++) {
    gCtx[t].nodes = 0;
    gCtx[t].aborted = false;
  }
}

EXPORT void wasm_stop_search() {
  set_stop(1);
}

EXPORT double wasm_get_total_nodes(int32_t numThreads) {
  if (numThreads < 1) numThreads = 1;
  if (numThreads > MAX_THREADS) numThreads = MAX_THREADS;
  uint64_t total = 0;
  for (int t = 0; t < numThreads; t++) {
    total += gCtx[t].nodes;
  }
  return (double)total;
}

EXPORT void fold_weights() {
  static const int corner3x3_m[9] = { 0,3,6, 1,4,7, 2,5,8 };
  static const int edge2x_m[10]   = { 7,6,5,4,3,2,1,0, 9,8 };
  static const int rev8[8]        = { 7,6,5,4,3,2,1,0 };
  static const int rev7[7]        = { 6,5,4,3,2,1,0 };
  static const int rev6[6]        = { 5,4,3,2,1,0 };
  static const int rev5[5]        = { 4,3,2,1,0 };
  static const int ident10[10]    = { 0,1,2,3,4,5,6,7,8,9 };
  static const int rev4[4]        = { 3,2,1,0 };
  static const int* mirrors[NUM_PTYPES] = {
    corner3x3_m, edge2x_m, rev8, rev8, rev8, rev8, rev7, rev6, rev5, ident10, rev4
  };

  uint8_t digits[10];
  for (int pt = 0; pt < NUM_PTYPES; pt++) {
    if (pt == 9) continue;
    int len = PTYPE_LEN[pt];
    int sz = PTYPE_SIZE[pt];
    const int* mir = mirrors[pt];
    int ptOff = PTYPE_OFFSET[pt];

    for (int v = sz - 1; v >= 0; v--) {
      int t = v;
      for (int i = 0; i < len; i++) {
        digits[i] = (uint8_t)(t % 3);
        t /= 3;
      }
      int mv = 0;
      for (int i = 0; i < len; i++) {
        mv += digits[mir[i]] * POW3[i];
      }
      if (mv < v) {
        for (int s = 0; s < gNumStages; s++) {
          int base = s * STAGE_STRIDE + ptOff;
          gWeights[base + v] = gWeights[base + mv];
        }
      }
    }
  }
}

EXPORT uint32_t wasm_get_moves(uint32_t pLo, uint32_t pHi, uint32_t oLo, uint32_t oHi) {
  uint64_t p = ((uint64_t)pHi << 32) | (uint64_t)pLo;
  uint64_t o = ((uint64_t)oHi << 32) | (uint64_t)oLo;
  uint64_t m = get_moves(p, o);
  gCtx[0].outHi = (uint32_t)(m >> 32);
  return (uint32_t)m;
}

EXPORT uint32_t wasm_get_flips(uint32_t pLo, uint32_t pHi, uint32_t oLo, uint32_t oHi, int32_t sq) {
  uint64_t p = ((uint64_t)pHi << 32) | (uint64_t)pLo;
  uint64_t o = ((uint64_t)oHi << 32) | (uint64_t)oLo;
  uint64_t f = get_flips(p, o, sq);
  gCtx[0].outHi = (uint32_t)(f >> 32);
  return (uint32_t)f;
}

EXPORT int32_t wasm_popcnt64(uint32_t lo, uint32_t hi) {
  return popcnt64(((uint64_t)hi << 32) | (uint64_t)lo);
}

EXPORT float wasm_evaluate(uint32_t pLo, uint32_t pHi, uint32_t oLo, uint32_t oHi, int32_t mobDiff, int32_t discs) {
  uint64_t p = ((uint64_t)pHi << 32) | (uint64_t)pLo;
  uint64_t o = ((uint64_t)oHi << 32) | (uint64_t)oLo;
  return evaluate_board(p, o, mobDiff, discs);
}

// ============================================================
// Multi-Threaded Lazy SMP Search Entry Point
// tid == 0: primary iterative deepening / WLD+Exact solver; sets gStopFlag = 1 on exit.
// tid > 0:  Lazy SMP helper populating shared 32 MB TT until gStopFlag == 1.
// ============================================================
EXPORT int32_t wasm_search_thread(
  int32_t tid, int32_t numThreads,
  uint32_t pLo, uint32_t pHi, uint32_t oLo, uint32_t oHi,
  int32_t maxDepth, int32_t endgameDepth, double timeLimitMs, float noise, int32_t useMPC
) {
  if (tid < 0 || tid >= MAX_THREADS) tid = 0;
  if (numThreads < 1) numThreads = 1;
  if (numThreads > MAX_THREADS) numThreads = MAX_THREADS;

  ThreadCtx& ctx = gCtx[tid];
  ctx.tid = tid;
  ctx.nodes = 0;
  ctx.aborted = false;

  uint64_t p = ((uint64_t)pHi << 32) | (uint64_t)pLo;
  uint64_t o = ((uint64_t)oHi << 32) | (uint64_t)oLo;
  uint64_t moves = get_moves(p, o);
  int8_t* mvs = ctx.plyMoves[0];
  int n = extract_moves(moves, mvs);

  if (n == 0) {
    if (tid == 0) {
      set_stop(1);
      ctx.result[0] = -1; ctx.result[1] = 0; ctx.result[2] = 0;
      ctx.result[3] = 0;  ctx.result[4] = 0; ctx.result[5] = 0;
    }
    return -1;
  }

  int empty = 64 - popcnt64(p) - popcnt64(o);
  if (n == 1) {
    int sq = mvs[0];
    if (tid == 0) {
      set_stop(1);
      uint64_t fl = get_flips(p, o, sq);
      uint64_t np = o ^ fl, no = p | (1ULL << sq) | fl;
      int m1 = popcnt64(get_moves(np, no));
      int m2 = popcnt64(get_moves(no, np));
      float ev = -evaluate_board(np, no, m1 - m2, 65 - empty);
      ctx.result[0] = (double)sq; ctx.result[1] = (double)ev; ctx.result[2] = 1;
      ctx.result[3] = 1; ctx.result[4] = 0; ctx.result[5] = 0;
    }
    return sq;
  }

  double t0 = now_ms();
  ctx.deadline = t0 + timeLimitMs;
  ctx.useMPC = (useMPC != 0);
  ctx.useEndgMPC = false;

  if (noise > 0.0f && tid == 0) {
    ctx.rngState ^= (uint32_t)t0 ^ (uint32_t)p ^ (uint32_t)(o >> 32);
    if (ctx.rngState == 0) ctx.rngState = 0x12345678u;
  }

  uint64_t* nps = ctx.plyNP[0];
  uint64_t* nos = ctx.plyNO[0];
  float* scs = ctx.plyScores[0];

  for (int i = 0; i < n; i++) {
    int sq = mvs[i];
    uint64_t fl = get_flips(p, o, sq);
    nps[i] = o ^ fl;
    nos[i] = p | (1ULL << sq) | fl;
  }

  // ==========================================================
  // ENDGAME SOLVE PATH
  // ==========================================================
  if (empty <= endgameDepth) {
    for (int i = 0; i < n; i++) {
      int m1 = popcnt64(get_moves(nps[i], nos[i]));
      int m2 = popcnt64(get_moves(nos[i], nps[i]));
      scs[i] = -evaluate_board(nps[i], nos[i], m1 - m2, 65 - empty);
    }
    for (int i = 1; i < n; i++) {
      float kp = scs[i]; int8_t km = mvs[i]; uint64_t knp = nps[i], kno = nos[i];
      int j = i - 1;
      while (j >= 0 && scs[j] < kp) {
        scs[j + 1] = scs[j]; mvs[j + 1] = mvs[j]; nps[j + 1] = nps[j]; nos[j + 1] = nos[j];
        j--;
      }
      scs[j + 1] = kp; mvs[j + 1] = km; nps[j + 1] = knp; nos[j + 1] = kno;
    }

    // Helper threads: jump straight into shared-TT endgame exploration with move-order/window diversity
    if (tid > 0) {
      ctx.useEndgMPC = (useMPC != 0) && (empty >= 22);
      if (n >= 2) {
        if (tid & 1) {
          // Swap top 2 or rotate root moves so helper populates complementary subtrees
          int swapIdx = 1 + ((tid >> 1) % (n - 1));
          int8_t tm = mvs[0]; mvs[0] = mvs[swapIdx]; mvs[swapIdx] = tm;
          uint64_t tp = nps[0]; nps[0] = nps[swapIdx]; nps[swapIdx] = tp;
          uint64_t to = nos[0]; nos[0] = nos[swapIdx]; nos[swapIdx] = to;
        } else {
          rotate_non_pv_moves(n, mvs, nps, nos, tid);
        }
      }

      // Pass 1: WLD window [-1, 1] for empty >= 18
      if (empty >= 18 && !ctx.aborted) {
        int alpha = -1, beta = 1;
        for (int i = 0; i < n && !ctx.aborted; i++) {
          int sc = -endgame_solve(ctx, nps[i], nos[i], -beta, -alpha, false, empty - 1, 1);
          if (sc > alpha) {
            alpha = sc;
            if (alpha >= beta) break;
          }
        }
      }

      // Pass 2: Full-score refinement passes with varied windows until tid 0 stops us
      int pass = 0;
      while (!ctx.aborted && !is_stopped()) {
        int offset = ((pass + tid) & 1) ? 2 : -2;
        int alpha = -65, beta = 65;
        if (pass == 0) {
          int est = (int)scs[0] + offset;
          alpha = est - 6; if (alpha < -65) alpha = -65;
          beta  = est + 6; if (beta > 65) beta = 65;
        }
        for (int i = 0; i < n && !ctx.aborted; i++) {
          int sc;
          if (i == 0) {
            sc = -endgame_solve(ctx, nps[i], nos[i], -beta, -alpha, false, empty - 1, 1);
          } else {
            sc = -endgame_solve(ctx, nps[i], nos[i], -alpha - 1, -alpha, false, empty - 1, 1);
            if (sc > alpha && sc < beta && !ctx.aborted) {
              sc = -endgame_solve(ctx, nps[i], nos[i], -beta, -sc, false, empty - 1, 1);
            }
          }
          if (sc > alpha) {
            alpha = sc;
            if (alpha >= beta) break;
          }
        }
        pass++;
        rotate_non_pv_moves(n, mvs, nps, nos, 1);
        if (pass >= 4) break;
      }

      ctx.useEndgMPC = false;
      ctx.result[0] = (double)mvs[0];
      ctx.result[1] = 0.0;
      ctx.result[2] = (double)empty;
      ctx.result[3] = (double)ctx.nodes;
      ctx.result[4] = 0.0;
      ctx.result[5] = now_ms() - t0;
      return mvs[0];
    }

    // Thread 0 primary endgame solver
    int center = 0;
    bool hasPre = false;
    if (empty >= 14) {
      int preD = empty - 10;
      if (preD > 8) preD = 8;
      float preAlpha = -1e9f;
      bool prevMPC = ctx.useMPC;
      ctx.useMPC = (preD >= 7);
      for (int i = 0; i < n; i++) {
        float sc = -negascout(ctx, nps[i], nos[i], preD - 1, -1e9f, -preAlpha, false, empty - 1, 1);
        if (ctx.aborted) break;
        scs[i] = sc;
        if (sc > preAlpha) preAlpha = sc;
      }
      ctx.useMPC = prevMPC;
      if (!ctx.aborted) {
        for (int i = 1; i < n; i++) {
          float kp = scs[i]; int8_t km = mvs[i]; uint64_t knp = nps[i], kno = nos[i];
          int j = i - 1;
          while (j >= 0 && scs[j] < kp) {
            scs[j + 1] = scs[j]; mvs[j + 1] = mvs[j]; nps[j + 1] = nps[j]; nos[j + 1] = nos[j];
            j--;
          }
          scs[j + 1] = kp; mvs[j + 1] = km; nps[j + 1] = knp; nos[j + 1] = kno;
        }
        center = (int)(scs[0] >= 0.0f ? scs[0] + 0.5f : scs[0] - 0.5f);
        hasPre = true;
      }
    }

    ctx.useEndgMPC = (useMPC != 0) && (empty >= 22);

    bool hasWLD = false;
    int wldBestSq = mvs[0];
    int wldBestSc = 0;

    if (empty >= 20 && !ctx.aborted) {
      double fullDeadline = ctx.deadline;
      if (empty >= 22) ctx.deadline = t0 + timeLimitMs * 0.70;
      int alpha = -1, beta = 1;
      int curBestSq = mvs[0];
      int curBestSc = -65;
      for (int i = 0; i < n; i++) {
        int sc;
        if (i == 0) {
          sc = -endgame_solve(ctx, nps[i], nos[i], -beta, -alpha, false, empty - 1, 1);
        } else {
          sc = -endgame_solve(ctx, nps[i], nos[i], -alpha - 1, -alpha, false, empty - 1, 1);
          if (sc > alpha && sc < beta && !ctx.aborted) {
            sc = -endgame_solve(ctx, nps[i], nos[i], -beta, -sc, false, empty - 1, 1);
          }
        }
        if (ctx.aborted) break;
        if (sc > curBestSc) {
          curBestSc = sc;
          curBestSq = mvs[i];
          if (sc > alpha) {
            alpha = sc;
            if (alpha >= beta) break;
          }
        }
      }
      ctx.deadline = fullDeadline;
      if (!ctx.aborted) {
        hasWLD = true;
        wldBestSq = curBestSq;
        wldBestSc = curBestSc;
        promote_root_move(n, mvs, nps, nos, wldBestSq);

        if (wldBestSc == 0) {
          ctx.useEndgMPC = false;
          set_stop(1);
          ctx.result[0] = (double)wldBestSq;
          ctx.result[1] = 0.0;
          ctx.result[2] = (double)empty;
          ctx.result[3] = (double)ctx.nodes;
          ctx.result[4] = 1.0;
          ctx.result[5] = now_ms() - t0;
          return wldBestSq;
        }

        if (now_ms() - t0 >= timeLimitMs * 0.65) {
          ctx.useEndgMPC = false;
          set_stop(1);
          ctx.result[0] = (double)wldBestSq;
          ctx.result[1] = (double)wldBestSc;
          ctx.result[2] = (double)empty;
          ctx.result[3] = (double)ctx.nodes;
          ctx.result[4] = 2.0;
          ctx.result[5] = now_ms() - t0;
          return wldBestSq;
        }
      } else {
        // WLD hit sub-deadline (70%), clear stop if we still have time for fallback midgame
        set_stop(0);
      }
    }

    int winAlpha = -65, winBeta = 65;
    int delta = 4;
    if (hasWLD) {
      if (wldBestSc >= 1) {
        int est = (hasPre && center >= 2) ? center : 6;
        winAlpha = est - delta; if (winAlpha < 0) winAlpha = 0;
        winBeta  = est + delta; if (winBeta > 65) winBeta = 65;
      } else {
        int est = (hasPre && center <= -2) ? center : -6;
        winAlpha = est - delta; if (winAlpha < -65) winAlpha = -65;
        winBeta  = est + delta; if (winBeta > 0) winBeta = 0;
      }
    } else if (hasPre) {
      winAlpha = center - delta; if (winAlpha < -65) winAlpha = -65;
      winBeta  = center + delta; if (winBeta > 65) winBeta = 65;
    }

    int curBestSq = mvs[0];
    int curBestSc = -65;
    while (!ctx.aborted) {
      int alpha = winAlpha, beta = winBeta;
      curBestSq = mvs[0];
      curBestSc = -65;
      for (int i = 0; i < n; i++) {
        int sc;
        if (i == 0) {
          sc = -endgame_solve(ctx, nps[i], nos[i], -beta, -alpha, false, empty - 1, 1);
        } else {
          sc = -endgame_solve(ctx, nps[i], nos[i], -alpha - 1, -alpha, false, empty - 1, 1);
          if (sc > alpha && sc < beta && !ctx.aborted) {
            sc = -endgame_solve(ctx, nps[i], nos[i], -beta, -sc, false, empty - 1, 1);
          }
        }
        if (ctx.aborted) break;
        if (sc > curBestSc) {
          curBestSc = sc;
          curBestSq = mvs[i];
          if (sc > alpha) {
            alpha = sc;
            if (alpha >= beta) break;
          }
        }
      }
      if (ctx.aborted) break;
      if (curBestSc <= winAlpha && winAlpha > -65) {
        winBeta = winAlpha + 1;
        delta *= 3;
        int minA = (hasWLD && wldBestSc >= 1) ? 0 : -65;
        winAlpha = delta > 24 ? minA : (winAlpha - delta < minA ? minA : winAlpha - delta);
      } else if (curBestSc >= winBeta && winBeta < 65) {
        promote_root_move(n, mvs, nps, nos, curBestSq);
        winAlpha = winBeta - 1;
        delta *= 3;
        int maxB = (hasWLD && wldBestSc <= -1) ? 0 : 65;
        winBeta = delta > 24 ? maxB : (winBeta + delta > maxB ? maxB : winBeta + delta);
      } else {
        break;
      }
    }

    ctx.useEndgMPC = false;

    if (!ctx.aborted) {
      set_stop(1);
      ctx.result[0] = (double)curBestSq;
      ctx.result[1] = (double)curBestSc;
      ctx.result[2] = (double)empty;
      ctx.result[3] = (double)ctx.nodes;
      ctx.result[4] = 1.0;
      ctx.result[5] = now_ms() - t0;
      return curBestSq;
    }

    if (hasWLD) {
      set_stop(1);
      ctx.result[0] = (double)wldBestSq;
      ctx.result[1] = (double)wldBestSc;
      ctx.result[2] = (double)empty;
      ctx.result[3] = (double)ctx.nodes;
      ctx.result[4] = 2.0;
      ctx.result[5] = now_ms() - t0;
      return wldBestSq;
    }

    // Fallback to midgame search if endgame timed out without WLD
    ctx.aborted = false;
    set_stop(0);
    double rem = (t0 + timeLimitMs) - now_ms();
    ctx.deadline = now_ms() + (rem > 1200.0 ? rem : 1200.0);
  }

  // ==========================================================
  // MIDGAME ITERATIVE DEEPENING (Lazy SMP)
  // ==========================================================
  int bestSq = mvs[0];
  float bestScore = 0.0f;
  int reachedDepth = 0;

  if (tid > 0 && n > 2) {
    rotate_non_pv_moves(n, mvs, nps, nos, tid);
  }

  int startD = (tid == 0) ? 1 : (1 + (tid & 1));
  int limitD = (tid == 0) ? maxDepth : (maxDepth + 2);

  for (int d = startD; d <= limitD; d++) {
    // Classic Lazy SMP depth skipping on helpers for tree diversity
    if (tid > 0 && d >= 6 && d < maxDepth && ((d + tid) % 3 == 0)) {
      continue;
    }

    float winAlpha = -1e9f, winBeta = 1e9f;
    float delta = (tid == 0) ? 5.0f : (4.0f + (float)(tid & 3));
    if (d >= 5 && noise == 0.0f) {
      winAlpha = bestScore - delta;
      winBeta = bestScore + delta;
    }

    if (d > startD) {
      promote_root_move(n, mvs, nps, nos, bestSq);
      if (tid > 0 && n > 2) {
        rotate_non_pv_moves(n, mvs, nps, nos, 1);
      }
    }

    int curBestSq = mvs[0];
    float curBestSc = -1e9f;

    while (!ctx.aborted) {
      float alpha = winAlpha, beta = winBeta;
      curBestSq = mvs[0];
      curBestSc = -1e9f;

      for (int i = 0; i < n; i++) {
        float sc;
        if (i == 0) {
          sc = -negascout(ctx, nps[i], nos[i], d - 1, -beta, -alpha, false, empty - 1, 1);
        } else {
          sc = -negascout(ctx, nps[i], nos[i], d - 1, -alpha - 0.01f, -alpha, false, empty - 1, 1);
          if (sc > alpha && sc < beta && !ctx.aborted) {
            sc = -negascout(ctx, nps[i], nos[i], d - 1, -beta, -sc, false, empty - 1, 1);
          }
        }
        if (ctx.aborted) break;
        float jitter = (tid == 0 && noise > 0.0f) ? (rand_f32(ctx) - 0.5f) * noise : 0.0f;
        if (sc + jitter > curBestSc) {
          curBestSc = sc + jitter;
          curBestSq = mvs[i];
          if (sc > alpha) {
            alpha = sc;
            if (alpha >= beta) break;
          }
        }
      }
      if (ctx.aborted) break;
      if (curBestSc <= winAlpha && winAlpha > -1e8f) {
        delta *= 3.0f;
        winAlpha = delta > 20.0f ? -1e9f : winAlpha - delta;
      } else if (curBestSc >= winBeta && winBeta < 1e8f) {
        promote_root_move(n, mvs, nps, nos, curBestSq);
        delta *= 3.0f;
        winBeta = delta > 20.0f ? 1e9f : winBeta + delta;
      } else {
        break;
      }
    }

    if (!ctx.aborted) {
      bestSq = curBestSq;
      bestScore = curBestSc;
      reachedDepth = d;
    } else {
      break;
    }
    if (tid == 0 && now_ms() - t0 > timeLimitMs * 0.55) break;
  }

  if (tid == 0) {
    set_stop(1);
  }

  ctx.result[0] = (double)bestSq;
  ctx.result[1] = (double)bestScore;
  ctx.result[2] = (double)reachedDepth;
  ctx.result[3] = (double)ctx.nodes;
  ctx.result[4] = 0.0;
  ctx.result[5] = now_ms() - t0;
  return bestSq;
}

// Single-thread compatible wrapper (identical signature to v6)
EXPORT int32_t wasm_find_best_move(
  uint32_t pLo, uint32_t pHi, uint32_t oLo, uint32_t oHi,
  int32_t maxDepth, int32_t endgameDepth, double timeLimitMs, float noise, int32_t useMPC
) {
  wasm_prepare_search();
  return wasm_search_thread(0, 1, pLo, pHi, oLo, oHi, maxDepth, endgameDepth, timeLimitMs, noise, useMPC);
}

} // extern "C"
