#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

using u64 = uint64_t;
using u32 = uint32_t;
using u16 = uint16_t;
using i32 = int32_t;
using i8  = int8_t;

static inline int popcnt64(u64 x) { return __builtin_popcountll(x); }
static inline int ctz64(u64 x) { return __builtin_ctzll(x); }

static inline u64 get_moves(u64 P, u64 O) {
    u64 empty = ~(P | O);
    u64 moves = 0;
    u64 m, t;

    m = O & 0x7e7e7e7e7e7e7e7eULL;
    t = m & (P << 1); t |= m & (t << 1); t |= m & (t << 1); t |= m & (t << 1); t |= m & (t << 1); t |= m & (t << 1);
    moves |= empty & (t << 1);

    t = m & (P >> 1); t |= m & (t >> 1); t |= m & (t >> 1); t |= m & (t >> 1); t |= m & (t >> 1); t |= m & (t >> 1);
    moves |= empty & (t >> 1);

    m = O & 0x00ffffffffffff00ULL;
    t = m & (P << 8); t |= m & (t << 8); t |= m & (t << 8); t |= m & (t << 8); t |= m & (t << 8); t |= m & (t << 8);
    moves |= empty & (t << 8);

    t = m & (P >> 8); t |= m & (t >> 8); t |= m & (t >> 8); t |= m & (t >> 8); t |= m & (t >> 8); t |= m & (t >> 8);
    moves |= empty & (t >> 8);

    m = O & 0x007e7e7e7e7e7e00ULL;
    t = m & (P << 9); t |= m & (t << 9); t |= m & (t << 9); t |= m & (t << 9); t |= m & (t << 9); t |= m & (t << 9);
    moves |= empty & (t << 9);

    t = m & (P >> 9); t |= m & (t >> 9); t |= m & (t >> 9); t |= m & (t >> 9); t |= m & (t >> 9); t |= m & (t >> 9);
    moves |= empty & (t >> 9);

    t = m & (P << 7); t |= m & (t << 7); t |= m & (t << 7); t |= m & (t << 7); t |= m & (t << 7); t |= m & (t << 7);
    moves |= empty & (t << 7);

    t = m & (P >> 7); t |= m & (t >> 7); t |= m & (t >> 7); t |= m & (t >> 7); t |= m & (t >> 7); t |= m & (t >> 7);
    moves |= empty & (t >> 7);

    return moves;
}

static inline u64 get_flips(u64 P, u64 O, u64 mv) {
    u64 flipped = 0;
    u64 m, t, c;

    m = O & 0x7e7e7e7e7e7e7e7eULL;
    t = m & (mv << 1); t |= m & (t << 1); t |= m & (t << 1); t |= m & (t << 1); t |= m & (t << 1); t |= m & (t << 1);
    c = (t << 1) & P; if (c) flipped |= t;

    t = m & (mv >> 1); t |= m & (t >> 1); t |= m & (t >> 1); t |= m & (t >> 1); t |= m & (t >> 1); t |= m & (t >> 1);
    c = (t >> 1) & P; if (c) flipped |= t;

    m = O & 0x00ffffffffffff00ULL;
    t = m & (mv << 8); t |= m & (t << 8); t |= m & (t << 8); t |= m & (t << 8); t |= m & (t << 8); t |= m & (t << 8);
    c = (t << 8) & P; if (c) flipped |= t;

    t = m & (mv >> 8); t |= m & (t >> 8); t |= m & (t >> 8); t |= m & (t >> 8); t |= m & (t >> 8); t |= m & (t >> 8);
    c = (t >> 8) & P; if (c) flipped |= t;

    m = O & 0x007e7e7e7e7e7e00ULL;
    t = m & (mv << 9); t |= m & (t << 9); t |= m & (t << 9); t |= m & (t << 9); t |= m & (t << 9); t |= m & (t << 9);
    c = (t << 9) & P; if (c) flipped |= t;

    t = m & (mv >> 9); t |= m & (t >> 9); t |= m & (t >> 9); t |= m & (t >> 9); t |= m & (t >> 9); t |= m & (t >> 9);
    c = (t >> 9) & P; if (c) flipped |= t;

    t = m & (mv << 7); t |= m & (t << 7); t |= m & (t << 7); t |= m & (t << 7); t |= m & (t << 7); t |= m & (t << 7);
    c = (t << 7) & P; if (c) flipped |= t;

    t = m & (mv >> 7); t |= m & (t >> 7); t |= m & (t >> 7); t |= m & (t >> 7); t |= m & (t >> 7); t |= m & (t >> 7);
    c = (t >> 7) & P; if (c) flipped |= t;

    return flipped;
}

static inline int official_final_diff(u64 P, u64 O) {
    int pc = popcnt64(P);
    int oc = popcnt64(O);
    int d = pc - oc;
    int emp = 64 - pc - oc;
    if (d > 0) d += emp;
    else if (d < 0) d -= emp;
    return d;
}

// ============================================================
// Pattern Definitions (11 Types, 46 Instances, STAGE_STRIDE = 167,265)
// Supports 12-stage (v4/v5), 30-stage (v6), and 60-stage (v7) seamlessly
// ============================================================
constexpr int NUM_PTYPES = 11;
constexpr int NUM_INSTANCES = 46;

constexpr int PTYPE_LEN[NUM_PTYPES] = {9, 10, 8, 8, 8, 8, 7, 6, 5, 10, 4};
constexpr int PTYPE_SIZE[NUM_PTYPES] = {19683, 59049, 6561, 6561, 6561, 6561, 2187, 729, 243, 59049, 81};
constexpr int PTYPE_OFFSET[NUM_PTYPES] = {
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
constexpr int STAGE_STRIDE = 19683 + 59049 + 6561 * 4 + 2187 + 729 + 243 + 59049 + 81; // 167,265

struct InstanceInfo {
    int ptype;
    int ptype_offset;
    int len;
    u64 mask;
    int cells[10];
    const u16* canon_ptr;
    const u16* pext_ptr;
    std::vector<u16> pext_to_pow3;
};

static InstanceInfo g_inst[NUM_INSTANCES];
static std::vector<u16> g_canon[NUM_PTYPES];
static float g_lr_scale_wthor[65536];
static float g_lr_scale_p1[65536];
static float g_lr_scale_p2[65536];

static int rot_sq(int sq, int sym) {
    int r = sq / 8, c = sq % 8;
    int nr = r, nc = c;
    if (sym & 1) nc = 7 - nc;
    if (sym & 2) nr = 7 - nr;
    if (sym & 4) std::swap(nr, nc);
    return nr * 8 + nc;
}

static void init_patterns() {
    for (int i = 0; i < 65536; ++i) {
        g_lr_scale_wthor[i] = 1.0f / std::sqrt(16.0f + (float)i * 0.04f);
        g_lr_scale_p1[i]    = 1.0f / std::sqrt(14.0f + (float)i * 0.04f);
        g_lr_scale_p2[i]    = 1.0f / std::sqrt(18.0f + (float)i * 0.05f);
    }

    int corner3x3[9] = {0,1,2, 8,9,10, 16,17,18};
    int corner3x3_mirror[9] = {0,3,6, 1,4,7, 2,5,8};

    int edge2x[10] = {0,1,2,3,4,5,6,7, 9,14};
    int edge2x_mirror[10] = {7,6,5,4,3,2,1,0, 9,8};

    int row2[8] = {8,9,10,11,12,13,14,15};
    int row3[8] = {16,17,18,19,20,21,22,23};
    int row4[8] = {24,25,26,27,28,29,30,31};
    int rev8[8] = {7,6,5,4,3,2,1,0};

    int diag8[8] = {0,9,18,27,36,45,54,63};
    int diag7[7] = {1,10,19,28,37,46,55};
    int rev7[7] = {6,5,4,3,2,1,0};
    int diag6[6] = {2,11,20,29,38,47};
    int rev6[6] = {5,4,3,2,1,0};
    int diag5[5] = {3,12,21,30,39};
    int rev5[5] = {4,3,2,1,0};
    int corner2x5[10] = {0,1,2,3,4, 8,9,10,11,12};
    int ident10[10] = {0,1,2,3,4,5,6,7,8,9};
    int diag4[4] = {4,13,22,31};
    int rev4[4] = {3,2,1,0};

    int idx = 0;
    auto add_group = [&](int ptype, const int* base, int len, const std::vector<int>& syms) {
        for (int s : syms) {
            InstanceInfo& info = g_inst[idx++];
            info.ptype = ptype;
            info.len = len;
            info.mask = 0;
            for (int i = 0; i < len; ++i) {
                info.cells[i] = rot_sq(base[i], s);
                info.mask |= (1ULL << info.cells[i]);
            }
            int sorted_sq[10];
            int k = 0;
            u64 tmp = info.mask;
            while (tmp) {
                sorted_sq[k++] = ctz64(tmp);
                tmp &= tmp - 1;
            }
            int pext_bit_to_pow3[10];
            int pow3[10];
            pow3[0] = 1;
            for (int i = 1; i < 10; ++i) pow3[i] = pow3[i - 1] * 3;
            for (int b = 0; b < len; ++b) {
                int sq = sorted_sq[b];
                int pos = -1;
                for (int p = 0; p < len; ++p) {
                    if (info.cells[p] == sq) { pos = p; break; }
                }
                pext_bit_to_pow3[b] = pow3[pos];
            }
            int sz = 1 << len;
            info.pext_to_pow3.resize(sz);
            for (int mask_val = 0; mask_val < sz; ++mask_val) {
                u16 sum = 0;
                for (int b = 0; b < len; ++b) {
                    if (mask_val & (1 << b)) sum += (u16)pext_bit_to_pow3[b];
                }
                info.pext_to_pow3[mask_val] = sum;
            }
        }
    };

    add_group(0, corner3x3, 9, {0, 1, 2, 3});
    add_group(1, edge2x,    10, {0, 2, 4, 6});
    add_group(2, row2,      8, {0, 2, 4, 6});
    add_group(3, row3,      8, {0, 2, 4, 6});
    add_group(4, row4,      8, {0, 2, 4, 6});
    add_group(5, diag8,     8, {0, 1});
    add_group(6, diag7,     7, {0, 1, 2, 3});
    add_group(7, diag6,     6, {0, 1, 2, 3});
    add_group(8, diag5,     5, {0, 1, 2, 3});
    add_group(9, corner2x5, 10, {0, 1, 2, 3, 4, 5, 6, 7});
    add_group(10, diag4,    4, {0, 1, 2, 3});

    const int* mirrors[NUM_PTYPES] = {
        corner3x3_mirror, edge2x_mirror, rev8, rev8, rev8, rev8, rev7, rev6, rev5, ident10, rev4
    };
    for (int pt = 0; pt < NUM_PTYPES; ++pt) {
        int len = PTYPE_LEN[pt];
        int sz = PTYPE_SIZE[pt];
        g_canon[pt].resize(sz);
        int pow3[10];
        pow3[0] = 1;
        for (int i = 1; i < 10; ++i) pow3[i] = pow3[i - 1] * 3;
        for (int v = 0; v < sz; ++v) {
            int digits[10];
            int t = v;
            for (int i = 0; i < len; ++i) { digits[i] = t % 3; t /= 3; }
            int mv = 0;
            for (int i = 0; i < len; ++i) mv += digits[mirrors[pt][i]] * pow3[i];
            g_canon[pt][v] = (u16)std::min(v, mv);
        }
    }
    for (int i = 0; i < NUM_INSTANCES; ++i) {
        g_inst[i].ptype_offset = PTYPE_OFFSET[g_inst[i].ptype];
        g_inst[i].canon_ptr = g_canon[g_inst[i].ptype].data();
        g_inst[i].pext_ptr = g_inst[i].pext_to_pow3.data();
    }
}

struct Model {
    int num_stages;
    size_t total_weights;
    std::vector<float> w;
    std::vector<u16> visits;
    std::vector<float> bias;
    std::vector<float> mob_w;
    std::vector<float> parity_w;

    Model(int stages = 60)
        : num_stages(stages),
          total_weights((size_t)stages * STAGE_STRIDE),
          w((size_t)stages * STAGE_STRIDE, 0.0f),
          visits((size_t)stages * STAGE_STRIDE, 0),
          bias(stages, 0.0f),
          mob_w(stages, 0.35f),
          parity_w(stages, 0.0f) {}

    void resize_stages(int stages) {
        num_stages = stages;
        total_weights = (size_t)stages * STAGE_STRIDE;
        w.assign(total_weights, 0.0f);
        visits.assign(total_weights, 0);
        bias.assign(stages, 0.0f);
        mob_w.assign(stages, 0.35f);
        parity_w.assign(stages, 0.0f);
    }

    inline int get_stage(int discs) const {
        int ply = discs - 4;
        if (ply < 0) ply = 0;
        int s = (num_stages == 60) ? ply : (ply * num_stages) / 60;
        if (s >= num_stages) s = num_stages - 1;
        return s;
    }

    static inline void extract_indices(u64 P, u64 O, u32* out_idx) {
        for (int i = 0; i < NUM_INSTANCES; ++i) {
            const InstanceInfo& info = g_inst[i];
            u64 bp = _pext_u64(P, info.mask);
            u64 bo = _pext_u64(O, info.mask);
            u16 raw = info.pext_ptr[bp] + (u16)(2 * info.pext_ptr[bo]);
            out_idx[i] = info.ptype_offset + info.canon_ptr[raw];
        }
    }

    inline float evaluate(u64 P, u64 O, int stage, int mob_diff, int parity) const {
        const float* sw = w.data() + (size_t)stage * STAGE_STRIDE;
        float sum = bias[stage] + mob_w[stage] * (float)mob_diff + parity_w[stage] * (float)parity;
        for (int i = 0; i < NUM_INSTANCES; ++i) {
            const InstanceInfo& info = g_inst[i];
            u64 bp = _pext_u64(P, info.mask);
            u64 bo = _pext_u64(O, info.mask);
            u16 raw = info.pext_ptr[bp] + (u16)(2 * info.pext_ptr[bo]);
            sum += sw[info.ptype_offset + info.canon_ptr[raw]];
        }
        return sum;
    }

    bool load_bin(const std::string& path) {
        std::ifstream bf(path, std::ios::binary | std::ios::ate);
        if (!bf) return false;
        std::streamsize fsize = bf.tellg();
        bf.seekg(0, std::ios::beg);

        auto size_with_v = [](int st) -> std::streamsize {
            return (std::streamsize)st * 3 * 4 + (std::streamsize)st * STAGE_STRIDE * 6;
        };
        auto size_no_v = [](int st) -> std::streamsize {
            return (std::streamsize)st * 3 * 4 + (std::streamsize)st * STAGE_STRIDE * 4;
        };

        int detected = -1;
        for (int cand : {12, 30, 60}) {
            if (fsize == size_with_v(cand) || fsize == size_no_v(cand)) {
                detected = cand;
                break;
            }
        }
        if (detected < 0) {
            std::cerr << "ERROR: Unrecognized binary weight file size (" << fsize << ") for " << path << "\n";
            return false;
        }

        resize_stages(detected);
        bf.read((char*)bias.data(), num_stages * sizeof(float));
        bf.read((char*)mob_w.data(), num_stages * sizeof(float));
        bf.read((char*)parity_w.data(), num_stages * sizeof(float));
        bf.read((char*)w.data(), total_weights * sizeof(float));
        if (fsize == size_with_v(detected)) {
            bf.read((char*)visits.data(), total_weights * sizeof(u16));
        }
        return true;
    }

    void save_bin(const std::string& path) const {
        std::ofstream bf(path, std::ios::binary);
        bf.write((const char*)bias.data(), num_stages * sizeof(float));
        bf.write((const char*)mob_w.data(), num_stages * sizeof(float));
        bf.write((const char*)parity_w.data(), num_stages * sizeof(float));
        bf.write((const char*)w.data(), total_weights * sizeof(float));
        bf.write((const char*)visits.data(), total_weights * sizeof(u16));
    }

    // Linearly interpolate from lower-resolution model (12s or 30s) to 60 stages
    void warm_start_to_60(const Model& src) {
        if (src.num_stages == 60) {
            *this = src;
            return;
        }
        int src_n = src.num_stages;
        resize_stages(60);
        for (int s = 0; s < 60; ++s) {
            double src_pos = ((double)s + 0.5) * (double)src_n / 60.0 - 0.5;
            int s0, s1;
            float t;
            if (src_pos <= 0.0) {
                s0 = 0; s1 = 0; t = 0.0f;
            } else if (src_pos >= (double)(src_n - 1)) {
                s0 = src_n - 1; s1 = src_n - 1; t = 0.0f;
            } else {
                s0 = (int)std::floor(src_pos);
                s1 = s0 + 1;
                t = (float)(src_pos - (double)s0);
            }
            float a = 1.0f - t;
            bias[s]     = a * src.bias[s0]     + t * src.bias[s1];
            mob_w[s]    = a * src.mob_w[s0]    + t * src.mob_w[s1];
            parity_w[s] = a * src.parity_w[s0] + t * src.parity_w[s1];

            float* dst = w.data() + (size_t)s * STAGE_STRIDE;
            const float* src0 = src.w.data() + (size_t)s0 * STAGE_STRIDE;
            const float* src1 = src.w.data() + (size_t)s1 * STAGE_STRIDE;
            for (int k = 0; k < STAGE_STRIDE; ++k) {
                dst[k] = a * src0[k] + t * src1[k];
            }
        }
    }

    void apply_int16_quantization(float& out_max_abs, float& out_scale, double& out_rmse, float& out_max_err) {
        float max_abs = 0.0f;
        for (float v : w) {
            float av = std::fabs(v);
            if (av > max_abs) max_abs = av;
        }
        float scale = (max_abs > 0.0f) ? (32767.0f / max_abs) : 1.0f;
        double sq_err = 0.0;
        float max_err = 0.0f;
        for (float& v : w) {
            double q = std::nearbyint((double)v * (double)scale);
            if (q > 32767.0) q = 32767.0;
            else if (q < -32767.0) q = -32767.0;
            float deq = (float)(q / (double)scale);
            float err = std::fabs(v - deq);
            if (err > max_err) max_err = err;
            sq_err += (double)err * (double)err;
            v = deq;
        }
        out_max_abs = max_abs;
        out_scale = scale;
        out_rmse = std::sqrt(sq_err / (double)w.size());
        out_max_err = max_err;
    }

    // Global adjacent-stage smoothing regularization: w[s] -= smooth*(2*w[s] - w[s-1] - w[s+1])
    void smooth_adjacent_stages(float reg_smooth) {
        if (reg_smooth <= 0.0f || num_stages < 2) return;
        std::vector<float> next_w = w;
        for (int s = 0; s < num_stages; ++s) {
            const float* cur = w.data() + (size_t)s * STAGE_STRIDE;
            float* dst = next_w.data() + (size_t)s * STAGE_STRIDE;
            if (s > 0 && s < num_stages - 1) {
                const float* prev = w.data() + (size_t)(s - 1) * STAGE_STRIDE;
                const float* nxt  = w.data() + (size_t)(s + 1) * STAGE_STRIDE;
                for (int k = 0; k < STAGE_STRIDE; ++k) {
                    dst[k] = cur[k] - reg_smooth * (2.0f * cur[k] - prev[k] - nxt[k]);
                }
            } else if (s == 0) {
                const float* nxt = w.data() + (size_t)1 * STAGE_STRIDE;
                for (int k = 0; k < STAGE_STRIDE; ++k) {
                    dst[k] = cur[k] - reg_smooth * (cur[k] - nxt[k]);
                }
            } else {
                const float* prev = w.data() + (size_t)(num_stages - 2) * STAGE_STRIDE;
                for (int k = 0; k < STAGE_STRIDE; ++k) {
                    dst[k] = cur[k] - reg_smooth * (cur[k] - prev[k]);
                }
            }
        }
        w.swap(next_w);
    }
};

// ============================================================
// Transposition Tables (Endgame 262K + Midgame 131K)
// ============================================================
constexpr u32 EG_TT_BITS = 18;
constexpr u32 EG_TT_SIZE = 1u << EG_TT_BITS;
constexpr u32 EG_TT_MASK = EG_TT_SIZE - 1u;

struct EgTTEntry {
    u64 P;
    u64 O;
    int8_t lo;
    int8_t hi;
    uint8_t best_sq;
    uint8_t pad;
    u32 gen;
};

constexpr u32 MG_TT_BITS = 17;
constexpr u32 MG_TT_SIZE = 1u << MG_TT_BITS;
constexpr u32 MG_TT_MASK = MG_TT_SIZE - 1u;

struct MgTTEntry {
    u64 P;
    u64 O;
    float lo;
    float hi;
    int8_t depth;
    uint8_t best_sq;
    uint8_t mpc;
    uint8_t pad;
    u32 gen;
};

static inline u64 mix_hash(u64 P, u64 O) {
    u64 h = (P * 0x9E3779B97F4A7C15ULL) ^ (O * 0xBF58476D1CE4E5B9ULL);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    return h;
}

static inline u32 hash_eg(u64 P, u64 O) { return (u32)(mix_hash(P, O) & EG_TT_MASK); }
static inline u32 hash_mg(u64 P, u64 O) { return (u32)(mix_hash(P, O) & MG_TT_MASK); }

// ============================================================
// Fast Exact Endgame Solver (14-Empty Capable, TT + PVS + Ordering)
// ============================================================
static int endgame_solve(
    u64 P, u64 O, int alpha, int beta, bool passed, int empty,
    u64& nodes, EgTTEntry* tt, u32 gen
) {
    nodes++;
    u64 moves = get_moves(P, O);
    if (!moves) {
        if (passed) return official_final_diff(P, O);
        return -endgame_solve(O, P, -beta, -alpha, true, empty, nodes, tt, gen);
    }
    if (empty == 1) {
        u64 flips = get_flips(P, O, moves);
        return popcnt64(P | moves | flips) - popcnt64(O ^ flips);
    }
    if (empty == 2) {
        int best = -65;
        u64 m = moves;
        while (m) {
            u64 mv = m & -m; m ^= mv;
            u64 fl = get_flips(P, O, mv);
            u64 nP = O ^ fl;
            u64 nO = P | mv | fl;
            u64 om = get_moves(nP, nO);
            int sc;
            if (om) {
                u64 ofl = get_flips(nP, nO, om);
                sc = -(popcnt64(nP | om | ofl) - popcnt64(nO ^ ofl));
            } else {
                u64 pm = get_moves(nO, nP);
                if (pm) {
                    u64 pfl = get_flips(nO, nP, pm);
                    sc = popcnt64(nO | pm | pfl) - popcnt64(nP ^ pfl);
                } else {
                    sc = official_final_diff(nO, nP);
                }
            }
            if (sc > best) {
                best = sc;
                if (sc >= beta) return best;
            }
        }
        return best;
    }

    int orig_alpha = alpha;
    u32 idx = 0;
    int tt_best_sq = -1;
    if (empty >= 5) {
        idx = hash_eg(P, O);
        const EgTTEntry& e = tt[idx];
        if (e.gen == gen && e.P == P && e.O == O) {
            if (e.lo >= beta) return e.lo;
            if (e.hi <= alpha) return e.hi;
            if (e.lo == e.hi) return e.lo;
            if (e.lo > alpha) alpha = e.lo;
            if (e.hi < beta) beta = e.hi;
            tt_best_sq = e.best_sq;
        }
    }

    u64 move_list[32];
    int prio[32];
    int n = 0;
    u64 m = moves;
    while (m) {
        u64 mv = m & -m;
        m ^= mv;
        int sq = ctz64(mv);
        move_list[n] = mv;
        if (sq == tt_best_sq) {
            prio[n] = 10000;
        } else if (empty >= 6) {
            u64 fl = get_flips(P, O, mv);
            int omob = popcnt64(get_moves(O ^ fl, P | mv | fl));
            int corner = (mv & 0x8100000000000081ULL) ? 12 : 0;
            prio[n] = -omob * 4 + corner;
        } else {
            prio[n] = (mv & 0x8100000000000081ULL) ? 8 : 0;
        }
        n++;
    }
    if (n > 1 && empty >= 5) {
        for (int i = 1; i < n; ++i) {
            int kp = prio[i]; u64 km = move_list[i];
            int j = i - 1;
            while (j >= 0 && prio[j] < kp) { prio[j + 1] = prio[j]; move_list[j + 1] = move_list[j]; j--; }
            prio[j + 1] = kp; move_list[j + 1] = km;
        }
    }

    int best = -65;
    int best_sq = ctz64(move_list[0]);
    for (int i = 0; i < n; ++i) {
        u64 mv = move_list[i];
        u64 flips = get_flips(P, O, mv);
        u64 nP = O ^ flips;
        u64 nO = P | mv | flips;
        int score;
        if (i == 0 || empty < 6) {
            score = -endgame_solve(nP, nO, -beta, -alpha, false, empty - 1, nodes, tt, gen);
        } else {
            score = -endgame_solve(nP, nO, -alpha - 1, -alpha, false, empty - 1, nodes, tt, gen);
            if (score > alpha && score < beta) {
                score = -endgame_solve(nP, nO, -beta, -alpha, false, empty - 1, nodes, tt, gen);
            }
        }
        if (score > best) {
            best = score;
            best_sq = ctz64(mv);
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) break;
            }
        }
    }

    if (empty >= 5) {
        EgTTEntry& e = tt[idx];
        e.P = P; e.O = O;
        e.best_sq = (uint8_t)best_sq;
        e.gen = gen;
        if (best <= orig_alpha) { e.lo = -64; e.hi = (int8_t)best; }
        else if (best >= beta)  { e.lo = (int8_t)best; e.hi = 64; }
        else                    { e.lo = (int8_t)best; e.hi = (int8_t)best; }
    }
    return best;
}

static u64 endgame_best_move(
    u64 P, u64 O, int empty, u64& nodes, EgTTEntry* tt, u32 gen, int& out_score
) {
    u64 moves = get_moves(P, O);
    if (!moves) { out_score = 0; return 0; }
    if ((moves & (moves - 1)) == 0) {
        u64 fl = get_flips(P, O, moves);
        if (empty == 1) {
            out_score = popcnt64(P | moves | fl) - popcnt64(O ^ fl);
        } else {
            out_score = -endgame_solve(O ^ fl, P | moves | fl, -64, 64, false, empty - 1, nodes, tt, gen);
        }
        return moves;
    }

    u64 move_list[32];
    int prio[32];
    int n = 0;
    u64 m = moves;
    while (m) {
        u64 mv = m & -m; m ^= mv;
        move_list[n] = mv;
        u64 fl = get_flips(P, O, mv);
        int omob = popcnt64(get_moves(O ^ fl, P | mv | fl));
        int corner = (mv & 0x8100000000000081ULL) ? 12 : 0;
        prio[n] = -omob * 4 + corner;
        n++;
    }
    for (int i = 1; i < n; ++i) {
        int kp = prio[i]; u64 km = move_list[i];
        int j = i - 1;
        while (j >= 0 && prio[j] < kp) { prio[j + 1] = prio[j]; move_list[j + 1] = move_list[j]; j--; }
        prio[j + 1] = kp; move_list[j + 1] = km;
    }

    int alpha = -64, beta = 64;
    int best = -65;
    u64 best_mv = move_list[0];
    for (int i = 0; i < n; ++i) {
        u64 mv = move_list[i];
        u64 fl = get_flips(P, O, mv);
        u64 nP = O ^ fl, nO = P | mv | fl;
        int sc;
        if (i == 0) {
            sc = -endgame_solve(nP, nO, -beta, -alpha, false, empty - 1, nodes, tt, gen);
        } else {
            sc = -endgame_solve(nP, nO, -alpha - 1, -alpha, false, empty - 1, nodes, tt, gen);
            if (sc > alpha && sc < beta) {
                sc = -endgame_solve(nP, nO, -beta, -alpha, false, empty - 1, nodes, tt, gen);
            }
        }
        if (sc > best) {
            best = sc;
            best_mv = mv;
            if (sc > alpha) alpha = sc;
        }
    }
    out_score = best;
    return best_mv;
}

// ============================================================
// Deep PVS Alpha-Beta with Midgame TT + Conservative MPC
// ============================================================
static inline float eval_after_move_1ply(const Model& model, u64 P, u64 O, u64 mv, int next_discs) {
    u64 fl = get_flips(P, O, mv);
    u64 nP = O ^ fl;
    u64 nO = P | mv | fl;
    int next_stage = model.get_stage(next_discs);
    int next_parity = (64 - next_discs) & 1;
    u64 nm_p = get_moves(nP, nO);
    if (nm_p) {
        int nmob = popcnt64(nm_p) - popcnt64(get_moves(nO, nP));
        return -model.evaluate(nP, nO, next_stage, nmob, next_parity);
    }
    u64 nm_o = get_moves(nO, nP);
    if (nm_o) {
        int nmob = popcnt64(nm_o);
        return model.evaluate(nO, nP, next_stage, nmob, next_parity);
    }
    return (float)official_final_diff(nO, nP);
}

static constexpr float MPC_T = 1.80f;
static inline bool get_mpc_params(int depth, int& shallow, float& invA, float& b, float& sigma) {
    if (depth == 4) { shallow = 0; invA = 1.0f; b = 0.0f; sigma = 4.5f; return true; }
    if (depth == 5) { shallow = 1; invA = 1.0f / 1.0342f; b = 0.2344f; sigma = 3.5983f; return true; }
    if (depth == 6) { shallow = 2; invA = 1.0f / 1.0244f; b = -0.2425f; sigma = 3.0343f; return true; }
    return false;
}

static float search_ab(
    const Model& model, u64 P, u64 O, int depth, float alpha, float beta,
    bool passed, int empty, bool use_mpc,
    u64& nodes, EgTTEntry* eg_tt, u32 eg_gen, MgTTEntry* mg_tt, u32 mg_gen
) {
    nodes++;
    if (empty == 0) return (float)(popcnt64(P) - popcnt64(O));
    if ((empty <= 10 && depth >= 2) || (empty <= 12 && depth >= 4)) {
        int ia = (alpha <= -64.0f) ? -64 : (alpha >= 64.0f ? 64 : (int)std::floor(alpha));
        int ib = (beta  >=  64.0f) ?  64 : (beta  <= -64.0f ? -64 : (int)std::ceil(beta));
        if (ia >= ib) ib = ia + 1;
        return (float)endgame_solve(P, O, ia, ib, passed, empty, nodes, eg_tt, eg_gen);
    }
    u64 moves = get_moves(P, O);
    if (!moves) {
        if (passed) return (float)official_final_diff(P, O);
        return -search_ab(model, O, P, depth, -beta, -alpha, true, empty, use_mpc, nodes, eg_tt, eg_gen, mg_tt, mg_gen);
    }
    if (depth <= 0) {
        int stage = model.get_stage(64 - empty);
        int mob_diff = popcnt64(moves) - popcnt64(get_moves(O, P));
        return model.evaluate(P, O, stage, mob_diff, empty & 1);
    }
    if (depth == 1) {
        float best = -1e9f;
        int next_discs = 64 - empty + 1;
        u64 m = moves;
        while (m) {
            u64 mv = m & -m; m ^= mv;
            float sc = eval_after_move_1ply(model, P, O, mv, next_discs);
            if (sc > best) {
                best = sc;
                if (best >= beta) return best;
            }
        }
        return best;
    }

    float orig_alpha = alpha;
    u32 tt_idx = 0;
    int tt_best_sq = -1;
    if (depth >= 3) {
        tt_idx = hash_mg(P, O);
        const MgTTEntry& e = mg_tt[tt_idx];
        if (e.gen == mg_gen && e.P == P && e.O == O && e.mpc == (uint8_t)use_mpc) {
            tt_best_sq = e.best_sq;
            if (e.depth >= depth) {
                if (e.lo >= beta) return e.lo;
                if (e.hi <= alpha) return e.hi;
                if (e.lo == e.hi) return e.lo;
                if (e.lo > alpha) alpha = e.lo;
                if (e.hi < beta) beta = e.hi;
            }
        }
    }

    if (use_mpc && empty > 14) {
        int sh = 0;
        float invA = 1.0f, b = 0.0f, sigma = 3.0f;
        if (get_mpc_params(depth, sh, invA, b, sigma)) {
            if (beta < 1e5f) {
                float bound = (beta + MPC_T * sigma - b) * invA;
                float v = search_ab(model, P, O, sh, bound - 0.001f, bound, passed, empty, false, nodes, eg_tt, eg_gen, mg_tt, mg_gen);
                if (v >= bound) return beta;
            }
            if (alpha > -1e5f) {
                float bound = (alpha - MPC_T * sigma - b) * invA;
                float v = search_ab(model, P, O, sh, bound, bound + 0.001f, passed, empty, false, nodes, eg_tt, eg_gen, mg_tt, mg_gen);
                if (v <= bound) return alpha;
            }
        }
    }

    u64 move_list[32];
    float move_scores[32];
    int n = 0;
    int next_discs = 64 - empty + 1;
    u64 m = moves;
    while (m) {
        u64 mv = m & -m; m ^= mv;
        int sq = ctz64(mv);
        move_list[n] = mv;
        if (sq == tt_best_sq) {
            move_scores[n] = 1e6f;
        } else if (depth >= 4) {
            move_scores[n] = eval_after_move_1ply(model, P, O, mv, next_discs);
        } else {
            float s = (mv & 0x8100000000000081ULL) ? 30.0f : 0.0f;
            if (mv & 0x0042000000004200ULL) s -= 15.0f;
            u64 fl = get_flips(P, O, mv);
            s -= (float)popcnt64(get_moves(O ^ fl, P | mv | fl)) * 1.5f;
            move_scores[n] = s;
        }
        n++;
    }
    for (int i = 1; i < n; ++i) {
        float ks = move_scores[i]; u64 km = move_list[i];
        int j = i - 1;
        while (j >= 0 && move_scores[j] < ks) { move_scores[j + 1] = move_scores[j]; move_list[j + 1] = move_list[j]; j--; }
        move_scores[j + 1] = ks; move_list[j + 1] = km;
    }

    float best = -1e9f;
    int best_sq = ctz64(move_list[0]);
    for (int i = 0; i < n; ++i) {
        u64 mv = move_list[i];
        u64 fl = get_flips(P, O, mv);
        u64 nP = O ^ fl, nO = P | mv | fl;
        float score;
        if (i == 0) {
            score = -search_ab(model, nP, nO, depth - 1, -beta, -alpha, false, empty - 1, use_mpc, nodes, eg_tt, eg_gen, mg_tt, mg_gen);
        } else {
            score = -search_ab(model, nP, nO, depth - 1, -alpha - 0.001f, -alpha, false, empty - 1, use_mpc, nodes, eg_tt, eg_gen, mg_tt, mg_gen);
            if (score > alpha && score < beta) {
                score = -search_ab(model, nP, nO, depth - 1, -beta, -alpha, false, empty - 1, use_mpc, nodes, eg_tt, eg_gen, mg_tt, mg_gen);
            }
        }
        if (score > best) {
            best = score;
            best_sq = ctz64(mv);
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) break;
            }
        }
    }

    if (depth >= 3) {
        MgTTEntry& e = mg_tt[tt_idx];
        e.P = P; e.O = O;
        e.depth = (int8_t)depth;
        e.best_sq = (uint8_t)best_sq;
        e.mpc = (uint8_t)use_mpc;
        e.gen = mg_gen;
        if (best <= orig_alpha) { e.lo = -1e9f; e.hi = best; }
        else if (best >= beta)  { e.lo = best;  e.hi = 1e9f; }
        else                    { e.lo = best;  e.hi = best; }
    }
    return best;
}

static inline uint64_t xorshift64(uint64_t& state) {
    uint64_t x = state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    state = x;
    return x;
}

static inline double rand01(uint64_t& state) {
    return (double)(xorshift64(state) >> 11) * (1.0 / 9007199254740992.0);
}

static u64 root_search_deep(
    const Model& model, u64 P, u64 O, int depth, int empty, bool use_mpc,
    uint64_t& rng, double eps, double near_best_prob,
    u64& nodes, EgTTEntry* eg_tt, u32 eg_gen, MgTTEntry* mg_tt, u32& mg_gen,
    float& out_val, uint8_t& out_greedy
) {
    u64 moves = get_moves(P, O);
    if (!moves) { out_val = 0.0f; out_greedy = 1; return 0; }

    mg_gen++;
    if (mg_gen == 0) {
        std::memset(mg_tt, 0, sizeof(MgTTEntry) * MG_TT_SIZE);
        mg_gen = 1;
    }

    u64 move_list[32];
    float order_sc[32];
    int n = 0;
    int next_discs = 64 - empty + 1;
    u64 m = moves;
    while (m) {
        u64 mv = m & -m; m ^= mv;
        move_list[n] = mv;
        order_sc[n] = eval_after_move_1ply(model, P, O, mv, next_discs);
        n++;
    }
    for (int i = 1; i < n; ++i) {
        float ks = order_sc[i]; u64 km = move_list[i];
        int j = i - 1;
        while (j >= 0 && order_sc[j] < ks) { order_sc[j + 1] = order_sc[j]; move_list[j + 1] = move_list[j]; j--; }
        order_sc[j + 1] = ks; move_list[j + 1] = km;
    }

    if (n == 1) {
        u64 mv = move_list[0];
        u64 fl = get_flips(P, O, mv);
        out_val = -search_ab(model, O ^ fl, P | mv | fl, depth - 1, -1e9f, 1e9f, false, empty - 1, use_mpc, nodes, eg_tt, eg_gen, mg_tt, mg_gen);
        out_greedy = 1;
        return mv;
    }

    if (depth >= 6 && n >= 4) {
        for (int i = 0; i < n; ++i) {
            u64 mv = move_list[i];
            u64 fl = get_flips(P, O, mv);
            order_sc[i] = -search_ab(model, O ^ fl, P | mv | fl, 1, -1e9f, 1e9f, false, empty - 1, false, nodes, eg_tt, eg_gen, mg_tt, mg_gen);
        }
        for (int i = 1; i < n; ++i) {
            float ks = order_sc[i]; u64 km = move_list[i];
            int j = i - 1;
            while (j >= 0 && order_sc[j] < ks) { order_sc[j + 1] = order_sc[j]; move_list[j + 1] = move_list[j]; j--; }
            order_sc[j + 1] = ks; move_list[j + 1] = km;
        }
    }

    float alpha = -1e9f, beta = 1e9f;
    float best_sc = -1e9f;
    float second_sc = -1e9f;
    u64 best_mv = move_list[0];
    u64 second_mv = move_list[1];

    for (int i = 0; i < n; ++i) {
        u64 mv = move_list[i];
        u64 fl = get_flips(P, O, mv);
        u64 nP = O ^ fl, nO = P | mv | fl;
        float sc;
        if (i == 0) {
            sc = -search_ab(model, nP, nO, depth - 1, -beta, -alpha, false, empty - 1, use_mpc, nodes, eg_tt, eg_gen, mg_tt, mg_gen);
        } else {
            sc = -search_ab(model, nP, nO, depth - 1, -alpha - 0.001f, -alpha, false, empty - 1, use_mpc, nodes, eg_tt, eg_gen, mg_tt, mg_gen);
            if (sc > alpha && sc < beta) {
                sc = -search_ab(model, nP, nO, depth - 1, -beta, -alpha, false, empty - 1, use_mpc, nodes, eg_tt, eg_gen, mg_tt, mg_gen);
            }
        }
        if (sc > best_sc) {
            second_sc = best_sc;
            second_mv = best_mv;
            best_sc = sc;
            best_mv = mv;
            if (sc > alpha) alpha = sc;
        } else if (sc > second_sc) {
            second_sc = sc;
            second_mv = mv;
        }
    }

    out_val = best_sc;
    if (eps > 0.0 || near_best_prob > 0.0) {
        double r = rand01(rng);
        if (r < eps) {
            int pick = (int)(xorshift64(rng) % n);
            u64 chosen = move_list[pick];
            out_greedy = (chosen == best_mv) ? 1 : 0;
            return chosen;
        } else if (r < eps + near_best_prob && (best_sc - second_sc) <= 4.0f) {
            u64 chosen = second_mv;
            out_greedy = (chosen == best_mv) ? 1 : 0;
            return chosen;
        }
    }
    out_greedy = 1;
    return best_mv;
}

// ============================================================
// Training Data Structures, WTHOR Parser, and Self-Play
// ============================================================
struct RawStep {
    u64 P, O;
    float score;
    int8_t stage;
    int8_t mob_diff;
    int8_t parity;
    int8_t side;
    uint8_t greedy;
    uint8_t is_exact;
};

struct TrainPos {
    u64 P, O;
    float target;
    int8_t stage;
    int8_t mob_diff;
    int8_t parity;
    uint8_t is_exact;
};

struct WthorStats {
    int files_read = 0;
    int total_records = 0;
    int valid_games = 0;
    int skipped_games = 0;
    int score_mismatch = 0;
    size_t positions = 0;
};

static WthorStats load_wthor_dataset(const std::string& dir_path, std::vector<TrainPos>& out_buf, int min_year = 1977, const Model* td_model = nullptr, float td_lambda = 0.70f) {
    WthorStats st;
    std::vector<fs::path> wtb_files;
    if (fs::exists(dir_path) && fs::is_directory(dir_path)) {
        for (const auto& entry : fs::directory_iterator(dir_path)) {
            if (entry.is_regular_file() && entry.path().extension() == ".wtb") {
                wtb_files.push_back(entry.path());
            }
        }
    }
    std::sort(wtb_files.begin(), wtb_files.end());

    out_buf.reserve(7500000);
    std::vector<uint8_t> raw;

    struct GameSnap { u64 P, O; int8_t stage, mob_diff, parity, side; };
    GameSnap snaps[64];

    for (const auto& fpath : wtb_files) {
        std::ifstream f(fpath, std::ios::binary | std::ios::ate);
        if (!f) continue;
        std::streamsize sz = f.tellg();
        if (sz < 16 || ((sz - 16) % 68) != 0) continue;
        f.seekg(0, std::ios::beg);
        raw.resize((size_t)sz);
        f.read((char*)raw.data(), sz);

        uint16_t game_year = (uint16_t)raw[10] | ((uint16_t)raw[11] << 8);
        uint8_t p1 = raw[12]; // 0 or 8 -> 8x8
        uint8_t p2 = raw[13]; // 0 -> normal game
        if ((p1 != 0 && p1 != 8) || p2 != 0) continue;
        if ((int)game_year < min_year) continue;

        st.files_read++;
        int nrec = (int)((sz - 16) / 68);
        st.total_records += nrec;

        for (int r = 0; r < nrec; ++r) {
            const uint8_t* rec = raw.data() + 16 + (size_t)r * 68;
            uint8_t real_score = rec[6];
            if (real_score > 64) { st.skipped_games++; continue; }

            u64 B = (1ULL << 28) | (1ULL << 35);
            u64 W = (1ULL << 27) | (1ULL << 36);
            int turn = 0;
            int slen = 0;
            bool ok = true;

            for (int m_i = 0; m_i < 60; ++m_i) {
                uint8_t mv_byte = rec[8 + m_i];
                if (mv_byte == 0) break;

                int row = (mv_byte / 10) - 1;
                int col = (mv_byte % 10) - 1;
                if (row < 0 || row > 7 || col < 0 || col > 7) { ok = false; break; }
                u64 mv = 1ULL << (row * 8 + col);

                u64& P = (turn == 0) ? B : W;
                u64& O = (turn == 0) ? W : B;
                u64 moves = get_moves(P, O);
                if (!moves) {
                    turn ^= 1;
                    u64& P2 = (turn == 0) ? B : W;
                    u64& O2 = (turn == 0) ? W : B;
                    moves = get_moves(P2, O2);
                    if (!(moves & mv)) { ok = false; break; }
                    int discs = popcnt64(P2 | O2);
                    int empty = 64 - discs;
                    int stage = std::min(59, std::max(0, discs - 4));
                    int mob_diff = popcnt64(moves) - popcnt64(get_moves(O2, P2));
                    snaps[slen++] = {P2, O2, (int8_t)stage, (int8_t)mob_diff, (int8_t)(empty & 1), (int8_t)turn};
                    u64 fl = get_flips(P2, O2, mv);
                    P2 |= mv | fl; O2 ^= fl;
                    turn ^= 1;
                } else {
                    if (!(moves & mv)) { ok = false; break; }
                    int discs = popcnt64(P | O);
                    int empty = 64 - discs;
                    int stage = std::min(59, std::max(0, discs - 4));
                    int mob_diff = popcnt64(moves) - popcnt64(get_moves(O, P));
                    snaps[slen++] = {P, O, (int8_t)stage, (int8_t)mob_diff, (int8_t)(empty & 1), (int8_t)turn};
                    u64 fl = get_flips(P, O, mv);
                    P |= mv | fl; O ^= fl;
                    turn ^= 1;
                }
            }

            if (!ok || slen < 10) { st.skipped_games++; continue; }

            // Verify terminal board & score consistency
            if (get_moves(B, W) != 0 || get_moves(W, B) != 0) {
                st.skipped_games++;
                continue;
            }
            int final_diff = official_final_diff(B, W);
            int expected_diff = 2 * (int)real_score - 64;
            if (final_diff != expected_diff) {
                st.score_mismatch++;
                continue;
            }

            st.valid_games++;
            if (td_model != nullptr) {
                float vals[64];
                for (int i = 0; i < slen; ++i) {
                    const GameSnap& sn = snaps[i];
                    vals[i] = td_model->evaluate(sn.P, sn.O, sn.stage, sn.mob_diff, sn.parity);
                }
                float G = 0.0f;
                float targets[64];
                for (int i = slen - 1; i >= 0; --i) {
                    const GameSnap& sn = snaps[i];
                    float y_final = (sn.side == 0) ? (float)final_diff : (float)(-final_diff);
                    float target;
                    if (sn.stage >= 50 || i == slen - 1) {
                        target = y_final;
                    } else {
                        float next_g = (snaps[i + 1].side == sn.side) ? G : -G;
                        float next_v = (snaps[i + 1].side == sn.side) ? vals[i + 1] : -vals[i + 1];
                        target = (1.0f - td_lambda) * next_v + td_lambda * next_g;
                    }
                    G = target;
                    if (target > 64.0f) target = 64.0f;
                    else if (target < -64.0f) target = -64.0f;
                    targets[i] = target;
                }
                for (int i = 0; i < slen; ++i) {
                    const GameSnap& sn = snaps[i];
                    uint8_t is_ex = (sn.stage >= 50) ? 1 : 0;
                    out_buf.push_back({sn.P, sn.O, targets[i], sn.stage, sn.mob_diff, sn.parity, is_ex});
                }
            } else {
                for (int i = 0; i < slen; ++i) {
                    const GameSnap& sn = snaps[i];
                    float target = (sn.side == 0) ? (float)final_diff : (float)(-final_diff);
                    uint8_t is_ex = (sn.stage >= 50) ? 1 : 0;
                    out_buf.push_back({sn.P, sn.O, target, sn.stage, sn.mob_diff, sn.parity, is_ex});
                }
            }
        }
    }
    st.positions = out_buf.size();
    return st;
}

// Fast 1-ply self-play + 10-empty exact endgame + TD(lambda=0.5)
static void generate_game_fast(
    const Model& model, uint64_t& rng, int exact_empty,
    double eps, double near_best_prob, float lambda,
    std::vector<TrainPos>& out_buf, u64& total_nodes,
    EgTTEntry* eg_tt, u32& eg_gen
) {
    u64 B = (1ULL << 28) | (1ULL << 35);
    u64 W = (1ULL << 27) | (1ULL << 36);
    int turn = 0;
    int ply = 0;
    int pass_cnt = 0;
    int rand_open = (rand01(rng) < 0.70) ? (4 + (int)(xorshift64(rng) % 7)) : (int)(xorshift64(rng) % 5);

    RawStep hist[64];
    int hlen = 0;

    eg_gen++;
    if (eg_gen == 0) {
        std::memset(eg_tt, 0, sizeof(EgTTEntry) * EG_TT_SIZE);
        eg_gen = 1;
    }

    while (pass_cnt < 2) {
        u64& P = (turn == 0) ? B : W;
        u64& O = (turn == 0) ? W : B;
        u64 moves = get_moves(P, O);
        if (!moves) { pass_cnt++; turn ^= 1; continue; }
        pass_cnt = 0;

        int discs = popcnt64(P | O);
        int empty = 64 - discs;
        int stage = model.get_stage(discs);
        int mob_p = popcnt64(moves);
        int mob_o = popcnt64(get_moves(O, P));
        int mob_diff = mob_p - mob_o;
        int parity = empty & 1;

        if (empty <= exact_empty) {
            int ex_score = 0;
            u64 best_mv = endgame_best_move(P, O, empty, total_nodes, eg_tt, eg_gen, ex_score);
            hist[hlen++] = {P, O, (float)ex_score, (int8_t)stage, (int8_t)mob_diff, (int8_t)parity, (int8_t)turn, 1, 1};
            if (empty <= 4) break;
            u64 fl = get_flips(P, O, best_mv);
            P |= best_mv | fl; O ^= fl;
            turn ^= 1;
            ply++;
            continue;
        }

        if (ply < rand_open) {
            int pick = (int)(xorshift64(rng) % mob_p);
            u64 m = moves;
            for (int k = 0; k < pick; ++k) m &= m - 1;
            u64 mv = m & -m;
            u64 fl = get_flips(P, O, mv);
            P |= mv | fl; O ^= fl;
            turn ^= 1;
            ply++;
            continue;
        }

        u64 move_list[32];
        int n = 0;
        float best_sc = -1e9f;
        float second_sc = -1e9f;
        u64 best_mv = 0, second_mv = 0;
        int next_discs = discs + 1;
        u64 m = moves;
        while (m) {
            u64 mv = m & -m; m ^= mv;
            move_list[n++] = mv;
            float sc = eval_after_move_1ply(model, P, O, mv, next_discs);
            total_nodes++;
            if (sc > best_sc) {
                second_sc = best_sc; second_mv = best_mv;
                best_sc = sc; best_mv = mv;
            } else if (sc > second_sc) {
                second_sc = sc; second_mv = mv;
            }
        }

        u64 chosen = best_mv;
        uint8_t greedy = 1;
        if (n > 1 && (eps > 0.0 || near_best_prob > 0.0)) {
            double r = rand01(rng);
            if (r < eps) {
                chosen = move_list[xorshift64(rng) % n];
                greedy = (chosen == best_mv) ? 1 : 0;
            } else if (r < eps + near_best_prob && (best_sc - second_sc) <= 3.5f) {
                chosen = second_mv;
                greedy = 0;
            }
        }

        hist[hlen++] = {P, O, best_sc, (int8_t)stage, (int8_t)mob_diff, (int8_t)parity, (int8_t)turn, greedy, 0};

        u64 fl = get_flips(P, O, chosen);
        P |= chosen | fl; O ^= fl;
        turn ^= 1;
        ply++;
    }

    if (hlen == 0) return;

    int final_diff = official_final_diff(B, W);
    float G = 0.0f;
    for (int h = hlen - 1; h >= 0; --h) {
        const RawStep& st = hist[h];
        float target;
        if (st.is_exact) {
            target = st.score;
        } else if (h == hlen - 1) {
            target = (st.side == 0) ? (float)final_diff : (float)(-final_diff);
        } else if (!st.greedy) {
            target = st.score;
        } else {
            float next_g = (hist[h + 1].side == st.side) ? G : -G;
            target = (1.0f - lambda) * st.score + lambda * next_g;
        }
        G = target;
        if (target > 64.0f) target = 64.0f;
        else if (target < -64.0f) target = -64.0f;

        out_buf.push_back({st.P, st.O, target, st.stage, st.mob_diff, st.parity, st.is_exact});
    }
}

// ============================================================
// Temporal-Smoothed SGD with Adjacent-Stage Regularization
// ============================================================
static double run_sgd_epoch(
    Model& model,
    std::vector<u16>& phase_visits,
    const float* lr_scale_tbl,
    const std::vector<TrainPos>& buf,
    std::vector<u32>& order,
    uint64_t& rng,
    float lr,
    float smooth_coeff,
    float l2,
    float exact_mult = 1.30f
) {
    if (order.empty()) return 0.0;
    for (size_t i = order.size() - 1; i > 0; --i) {
        size_t j = xorshift64(rng) % (i + 1);
        std::swap(order[i], order[j]);
    }

    u32 indices[NUM_INSTANCES];
    float step_lr = lr / (float)(NUM_INSTANCES + 3);
    float alpha_smooth = step_lr * smooth_coeff;
    double sq_err_sum = 0.0;
    const int nstages = model.num_stages;

    for (u32 pos_i : order) {
        const TrainPos& tp = buf[pos_i];
        Model::extract_indices(tp.P, tp.O, indices);
        int s = tp.stage;
        size_t base_off = (size_t)s * STAGE_STRIDE;
        float* sw = model.w.data() + base_off;
        u16* sv = phase_visits.data() + base_off;

        float pred = model.bias[s] + model.mob_w[s] * (float)tp.mob_diff + model.parity_w[s] * (float)tp.parity;
        for (int i = 0; i < NUM_INSTANCES; ++i) pred += sw[indices[i]];

        float err = tp.target - pred;
        sq_err_sum += (double)err * (double)err;

        float clipped_err = err;
        if (clipped_err > 32.0f) clipped_err = 32.0f;
        else if (clipped_err < -32.0f) clipped_err = -32.0f;

        float w_mult = tp.is_exact ? exact_mult : 1.0f;
        float base_delta = step_lr * clipped_err * w_mult;

        model.bias[s] += base_delta * 0.20f;
        model.mob_w[s] += base_delta * 0.020f * (float)tp.mob_diff;
        model.parity_w[s] += base_delta * 0.12f * (float)tp.parity;

        const float* prev_sw = (s > 0) ? (model.w.data() + (size_t)(s - 1) * STAGE_STRIDE) : nullptr;
        const float* next_sw = (s < nstages - 1) ? (model.w.data() + (size_t)(s + 1) * STAGE_STRIDE) : nullptr;

        for (int i = 0; i < NUM_INSTANCES; ++i) {
            u32 idx = indices[i];
            u16 vc = sv[idx];
            if (vc < 65535) sv[idx] = vc + 1;
            float scale = lr_scale_tbl[vc];
            float& wref = sw[idx];

            float smooth_term = 0.0f;
            if (prev_sw && next_sw) {
                smooth_term = alpha_smooth * (next_sw[idx] + prev_sw[idx] - 2.0f * wref);
            } else if (next_sw) {
                smooth_term = alpha_smooth * (next_sw[idx] - wref);
            } else if (prev_sw) {
                smooth_term = alpha_smooth * (prev_sw[idx] - wref);
            }

            wref = wref * (1.0f - l2) + base_delta * scale + smooth_term;
        }
    }

    return std::sqrt(sq_err_sum / (double)order.size());
}

// ============================================================
// Multi-Threaded Exact Head-to-Head Match (NO MPC) at D6/E14
// ============================================================
struct H2HResult {
    int wins = 0, draws = 0, losses = 0;
    int pair_wins = 0, pair_draws = 0, pair_losses = 0;
    double avg_diff = 0.0;
    double wr = 50.0;
    u64 nodes = 0;
    double elapsed_sec = 0.0;
};

static u64 best_move_exact(
    const Model& model, u64 P, u64 O, int depth, int exact_e,
    u64& nodes, EgTTEntry* eg_tt, u32& eg_gen, MgTTEntry* mg_tt, u32& mg_gen
) {
    u64 moves = get_moves(P, O);
    if (!moves) return 0;
    if ((moves & (moves - 1)) == 0) return moves;
    int empty = 64 - popcnt64(P | O);
    eg_gen++;
    if (eg_gen == 0) { std::memset(eg_tt, 0, sizeof(EgTTEntry) * EG_TT_SIZE); eg_gen = 1; }
    if (empty <= exact_e) {
        int sc = 0;
        return endgame_best_move(P, O, empty, nodes, eg_tt, eg_gen, sc);
    }
    uint64_t dummy_rng = 12345;
    float v = 0.0f;
    uint8_t g = 1;
    return root_search_deep(model, P, O, depth, empty, false, dummy_rng, 0.0, 0.0, nodes, eg_tt, eg_gen, mg_tt, mg_gen, v, g);
}

struct OpeningPos { u64 B0, W0; int turn0; };

static H2HResult play_h2h_mt(
    const Model& A, const Model& B, int pairs, int depth, int exact_e, uint64_t seed, int num_threads = 2
) {
    auto t0_clk = std::chrono::steady_clock::now();
    uint64_t rng = seed;
    std::vector<OpeningPos> openings(pairs);
    for (int p = 0; p < pairs; ++p) {
        u64 B0 = (1ULL << 28) | (1ULL << 35);
        u64 W0 = (1ULL << 27) | (1ULL << 36);
        int t0 = 0;
        for (int k = 0; k < 4; ++k) {
            u64& P = (t0 == 0) ? B0 : W0;
            u64& O = (t0 == 0) ? W0 : B0;
            u64 ms = get_moves(P, O);
            if (ms) {
                int cnt = popcnt64(ms);
                int pick = (int)(xorshift64(rng) % cnt);
                u64 m = ms;
                for (int j = 0; j < pick; ++j) m &= m - 1;
                u64 mv = m & -m;
                u64 fl = get_flips(P, O, mv);
                P |= mv | fl; O ^= fl;
            }
            t0 ^= 1;
        }
        openings[p] = {B0, W0, t0};
    }

    int nt = std::max(1, std::min(num_threads, pairs));
    struct ThreadRes {
        int wins = 0, draws = 0, losses = 0;
        int pair_wins = 0, pair_draws = 0, pair_losses = 0;
        long long total_diff = 0;
        u64 nodes = 0;
    };
    std::vector<ThreadRes> tres(nt);
    std::vector<std::thread> workers;

    for (int ti = 0; ti < nt; ++ti) {
        int p_start = (pairs * ti) / nt;
        int p_end   = (pairs * (ti + 1)) / nt;
        workers.emplace_back([&, ti, p_start, p_end]() {
            std::vector<EgTTEntry> eg_tt(EG_TT_SIZE);
            std::vector<MgTTEntry> mg_tt(MG_TT_SIZE);
            std::memset(eg_tt.data(), 0, sizeof(EgTTEntry) * EG_TT_SIZE);
            std::memset(mg_tt.data(), 0, sizeof(MgTTEntry) * MG_TT_SIZE);
            u32 eg_gen = 1, mg_gen = 1;
            ThreadRes& tr = tres[ti];

            for (int p = p_start; p < p_end; ++p) {
                const OpeningPos& op = openings[p];
                int pair_pts = 0;
                for (int sideA = 0; sideA < 2; ++sideA) {
                    u64 Bb = op.B0, Ww = op.W0;
                    int turn = op.turn0;
                    int pass_cnt = 0;
                    while (pass_cnt < 2) {
                        u64& P = (turn == 0) ? Bb : Ww;
                        u64& O = (turn == 0) ? Ww : Bb;
                        u64 ms = get_moves(P, O);
                        if (!ms) { pass_cnt++; turn ^= 1; continue; }
                        pass_cnt = 0;
                        const Model& cur = (turn == sideA) ? A : B;
                        u64 mv = best_move_exact(cur, P, O, depth, exact_e, tr.nodes, eg_tt.data(), eg_gen, mg_tt.data(), mg_gen);
                        u64 fl = get_flips(P, O, mv);
                        P |= mv | fl; O ^= fl;
                        turn ^= 1;
                    }
                    int diff = official_final_diff(Bb, Ww);
                    int adiff = (sideA == 0) ? diff : -diff;
                    tr.total_diff += adiff;
                    if (adiff > 0) { tr.wins++; pair_pts += 2; }
                    else if (adiff < 0) { tr.losses++; }
                    else { tr.draws++; pair_pts += 1; }
                }
                if (pair_pts > 2) tr.pair_wins++;
                else if (pair_pts < 2) tr.pair_losses++;
                else tr.pair_draws++;
            }
        });
    }
    for (auto& w : workers) w.join();

    H2HResult res;
    long long total_diff = 0;
    for (const auto& tr : tres) {
        res.wins += tr.wins;
        res.draws += tr.draws;
        res.losses += tr.losses;
        res.pair_wins += tr.pair_wins;
        res.pair_draws += tr.pair_draws;
        res.pair_losses += tr.pair_losses;
        total_diff += tr.total_diff;
        res.nodes += tr.nodes;
    }
    res.avg_diff = (double)total_diff / (double)(pairs * 2);
    res.wr = 100.0 * (res.wins + 0.5 * res.draws) / (double)(pairs * 2);
    res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_clk).count();
    return res;
}

// ============================================================
// Clean CLI Flag Parser (GitHub Actions & Local Ready)
// ============================================================
struct Config {
    std::string mode = "";
    std::string in_path = "";
    std::string ref_path = "";
    std::string out_path = "";
    std::string wthor_dir = "wthor";
    std::string modelA = "";
    std::string modelB = "";
    int threads = 2;
    int games = 600000;
    int batch = 20000;
    int check_every = 100000;
    int epochs = 8;
    int min_year = 1977;
    int pairs = 50;
    int depth = 6;
    int exact_e = 14;
    uint64_t seed = 0x7070ABCD1234ULL;
    int quantA = 0;
    int quantB = 0;
    float lr = -1.0f;
    float smooth = -1.0f;
    float global_smooth = -1.0f;
    float l2 = -1.0f;
    float lambda = 0.50f;
    int wthor_td = 0;
};

static void print_usage(const char* prog) {
    std::cerr
        << "Reversi Zero v7 (60-Stage, 10,035,900 weights) Trainer & Benchmark\n"
        << "Usage:\n"
        << "  " << prog << " --mode wthor --in <v6_or_v7.bin> --ref <v6.bin> --out <out.bin> --wthor-dir <dir> [--epochs 8] [--lr 0.014] [--smooth 0.28] [--threads 2]\n"
        << "  " << prog << " --mode selfplay --in <v6_or_v7.bin> --ref <v6.bin> --out <out.bin> [--games 600000] [--batch 20000] [--check-every 100000] [--lr 0.010] [--threads 2]\n"
        << "  " << prog << " --mode bench --modelA <A.bin> --modelB <B.bin> [--pairs 50] [--depth 6] [--exact 14] [--seed 0x...] [--quantA 1] [--quantB 1] [--threads 2]\n";
}

int main(int argc, char** argv) {
    init_patterns();
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_str = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << a << "\n"; std::exit(1); }
            return argv[++i];
        };
        if (a == "--mode") cfg.mode = next_str();
        else if (a == "--wthor") cfg.mode = "wthor";
        else if (a == "--selfplay") cfg.mode = "selfplay";
        else if (a == "--bench") cfg.mode = "bench";
        else if (a == "--in") cfg.in_path = next_str();
        else if (a == "--ref") cfg.ref_path = next_str();
        else if (a == "--out") cfg.out_path = next_str();
        else if (a == "--wthor-dir") cfg.wthor_dir = next_str();
        else if (a == "--modelA") cfg.modelA = next_str();
        else if (a == "--modelB") cfg.modelB = next_str();
        else if (a == "--threads") cfg.threads = std::stoi(next_str());
        else if (a == "--games") cfg.games = std::stoi(next_str());
        else if (a == "--batch") cfg.batch = std::stoi(next_str());
        else if (a == "--check-every") cfg.check_every = std::stoi(next_str());
        else if (a == "--epochs") cfg.epochs = std::stoi(next_str());
        else if (a == "--min-year") cfg.min_year = std::stoi(next_str());
        else if (a == "--pairs") cfg.pairs = std::stoi(next_str());
        else if (a == "--depth") cfg.depth = std::stoi(next_str());
        else if (a == "--exact") cfg.exact_e = std::stoi(next_str());
        else if (a == "--seed") cfg.seed = std::stoull(next_str(), nullptr, 0);
        else if (a == "--quantA") cfg.quantA = std::stoi(next_str());
        else if (a == "--quantB") cfg.quantB = std::stoi(next_str());
        else if (a == "--lr") cfg.lr = std::stof(next_str());
        else if (a == "--smooth") cfg.smooth = std::stof(next_str());
        else if (a == "--global-smooth") cfg.global_smooth = std::stof(next_str());
        else if (a == "--l2") cfg.l2 = std::stof(next_str());
        else if (a == "--lambda") cfg.lambda = std::stof(next_str());
        else if (a == "--wthor-td") cfg.wthor_td = std::stoi(next_str());
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else { std::cerr << "Unknown arg: " << a << "\n"; return 1; }
    }

    // ============================================================
    // Mode 1: Standalone Multi-Threaded H2H Benchmark
    // ============================================================
    if (cfg.mode == "bench") {
        Model A, B;
        if (!A.load_bin(cfg.modelA)) { std::cerr << "Failed to load " << cfg.modelA << "\n"; return 1; }
        if (!B.load_bin(cfg.modelB)) { std::cerr << "Failed to load " << cfg.modelB << "\n"; return 1; }

        if (cfg.quantA) {
            float max_abs = 0, scale = 0, max_err = 0; double rmse = 0;
            A.apply_int16_quantization(max_abs, scale, rmse, max_err);
            printf("[Quantized A Int16] max_abs=%.6f, scale=%.6f, RMSE=%.6f, max_err=%.6f\n",
                   max_abs, scale, rmse, max_err);
        }
        if (cfg.quantB) {
            float max_abs = 0, scale = 0, max_err = 0; double rmse = 0;
            B.apply_int16_quantization(max_abs, scale, rmse, max_err);
            printf("[Quantized B Int16] max_abs=%.6f, scale=%.6f, RMSE=%.6f, max_err=%.6f\n",
                   max_abs, scale, rmse, max_err);
        }

        auto res = play_h2h_mt(A, B, cfg.pairs, cfg.depth, cfg.exact_e, cfg.seed, cfg.threads);
        printf("H2H D%d/E%d (%d games = %d pairs, exact PVS no-MPC, seed=0x%llx, %d threads) %s (%ds%s) vs %s (%ds%s):\n",
               cfg.depth, cfg.exact_e, cfg.pairs * 2, cfg.pairs, (unsigned long long)cfg.seed, cfg.threads,
               cfg.modelA.c_str(), A.num_stages, cfg.quantA ? ",Int16" : "",
               cfg.modelB.c_str(), B.num_stages, cfg.quantB ? ",Int16" : "");
        printf("  Games: %dW-%dD-%dL (WinRate: %.2f%%, AvgDiff: %+.2f)\n",
               res.wins, res.draws, res.losses, res.wr, res.avg_diff);
        printf("  Pairs: %dW-%dD-%dL (PairWinRate: %.2f%%) | Time: %.2fs | Nodes: %llu\n",
               res.pair_wins, res.pair_draws, res.pair_losses,
               100.0 * (res.pair_wins + 0.5 * res.pair_draws) / (double)cfg.pairs,
               res.elapsed_sec, (unsigned long long)res.nodes);
        return 0;
    }

    // ============================================================
    // Mode 2: Step A — WTHOR Tournament Supervised Training (60-stage)
    // ============================================================
    if (cfg.mode == "wthor") {
        Model src, ref;
        if (!src.load_bin(cfg.in_path)) { std::cerr << "Failed to load --in " << cfg.in_path << "\n"; return 1; }
        if (!ref.load_bin(cfg.ref_path)) { std::cerr << "Failed to load --ref " << cfg.ref_path << "\n"; return 1; }

        Model model(60);
        model.warm_start_to_60(src);
        Model best_model = model;
        std::vector<u16> visits(model.total_weights, 0);
        std::vector<u16> best_visits(model.total_weights, 0);

        const uint64_t SEL_H2H_SEED = 0x7070ABCD1234ULL;
        float lr_hi = (cfg.lr > 0.0f) ? cfg.lr : 0.014f;
        float smooth_coeff = (cfg.smooth >= 0.0f) ? cfg.smooth : 0.30f;
        float global_smooth = (cfg.global_smooth >= 0.0f) ? cfg.global_smooth : 0.0020f;
        float l2 = (cfg.l2 >= 0.0f) ? cfg.l2 : 4.0e-7f;

        auto t_start = std::chrono::steady_clock::now();
        printf("=== Reversi Zero v7 (60-Stage, 10,035,900 params) Step A: WTHOR Tournament Training ===\n");
        printf("Init: %s (%ds -> 60s) | Ref: %s (%ds) | Out: %s\n",
               cfg.in_path.c_str(), src.num_stages, cfg.ref_path.c_str(), ref.num_stages, cfg.out_path.c_str());
        printf("Config: epochs=%d, lr_hi=%.4f, smooth=%.3f, global_smooth=%.4f, l2=%.1e, threads=%d\n",
               cfg.epochs, lr_hi, smooth_coeff, global_smooth, l2, cfg.threads);
        fflush(stdout);

        // Verify 0-game warm-start equivalence
        auto init_h2h = play_h2h_mt(model, ref, 50, 6, 14, SEL_H2H_SEED, cfg.threads);
        double best_score = init_h2h.wr + 0.05 * init_h2h.avg_diff;
        int best_ep = 0;
        model.save_bin(cfg.out_path);
        printf("[Warm-Start 0ep] H2H D6/E14 (100g, %.1fs): %dW-%dD-%dL (%.1f%%, %+.2f, Pairs %d-%d-%d) *INIT*\n",
               init_h2h.elapsed_sec, init_h2h.wins, init_h2h.draws, init_h2h.losses,
               init_h2h.wr, init_h2h.avg_diff, init_h2h.pair_wins, init_h2h.pair_draws, init_h2h.pair_losses);
        fflush(stdout);

        auto t_load0 = std::chrono::steady_clock::now();
        std::vector<TrainPos> wthor_buf;
        WthorStats wst = load_wthor_dataset(cfg.wthor_dir, wthor_buf, cfg.min_year, cfg.wthor_td ? &model : nullptr, cfg.lambda);
        double load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        printf("Loaded WTHOR (%s): %d files, %d records -> %d valid games (%d skipped, %d score_mismatch), %zu positions in %.2fs\n",
               cfg.wthor_dir.c_str(), wst.files_read, wst.total_records, wst.valid_games,
               wst.skipped_games, wst.score_mismatch, wst.positions, load_sec);
        fflush(stdout);

        if (wthor_buf.empty()) {
            std::cerr << "ERROR: No valid WTHOR positions loaded!\n";
            return 1;
        }

        std::vector<u32> order(wthor_buf.size());
        std::iota(order.begin(), order.end(), 0);
        uint64_t sgd_rng = 0x20261217CAFE0001ULL;

        for (int ep = 0; ep < cfg.epochs; ++ep) {
            auto t_ep0 = std::chrono::steady_clock::now();
            double progress = (double)ep / (double)std::max(1, cfg.epochs - 1);
            double cos_decay = 0.5 * (1.0 + std::cos(3.14159265358979323846 * progress));
            float lr = (float)(lr_hi * cos_decay + lr_hi * 0.15);

            double rmse = run_sgd_epoch(model, visits, g_lr_scale_wthor, wthor_buf, order, sgd_rng, lr, smooth_coeff, l2, 1.25f);
            model.smooth_adjacent_stages(global_smooth);
            double sgd_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ep0).count();

            auto h2h = play_h2h_mt(model, ref, 50, 6, 14, SEL_H2H_SEED, cfg.threads);
            double comp = h2h.wr + 0.05 * h2h.avg_diff;
            bool is_best = false;
            if (comp > best_score) {
                best_score = comp;
                best_ep = ep + 1;
                best_model = model;
                best_visits = visits;
                is_best = true;
                Model snap = best_model;
                snap.visits = best_visits;
                snap.save_bin(cfg.out_path);
            }
            double elap = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            printf("[WTHOR ep %2d/%d] %5.1fs | sgd %.1fs | LR:%.4f RMSE:%.3f | H2H D6/E14 (100g, %.1fs): %dW-%dD-%dL (%.1f%%, %+.2f, Pairs %d-%d-%d)%s\n",
                   ep + 1, cfg.epochs, elap, sgd_sec, lr, rmse,
                   h2h.elapsed_sec, h2h.wins, h2h.draws, h2h.losses, h2h.wr, h2h.avg_diff,
                   h2h.pair_wins, h2h.pair_draws, h2h.pair_losses, is_best ? " *BEST*" : "");
            fflush(stdout);
        }

        double elap = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        printf("=== Step A (WTHOR) Complete in %.1fs | Best epoch: %d/%d (SelScore: %.2f) -> %s ===\n",
               elap, best_ep, cfg.epochs, best_score, cfg.out_path.c_str());
        return 0;
    }

    // ============================================================
    // Mode 3: Step B — High-Volume Multi-Threaded Self-Play (60-stage)
    // ============================================================
    if (cfg.mode == "selfplay") {
        Model src, ref;
        if (!src.load_bin(cfg.in_path)) { std::cerr << "Failed to load --in " << cfg.in_path << "\n"; return 1; }
        bool has_ref = !cfg.ref_path.empty();
        if (has_ref) {
            if (!ref.load_bin(cfg.ref_path)) { std::cerr << "Failed to load --ref " << cfg.ref_path << "\n"; return 1; }
        } else {
            ref = src;
        }

        Model model(60);
        model.warm_start_to_60(src);
        Model best_model = model;
        std::vector<u16> p1_visits(model.total_weights, 0);
        if (src.num_stages == 60) {
            // Preserve dampened visit counts from prior stage so frequent weights stay stable
            for (size_t i = 0; i < model.total_weights; ++i) p1_visits[i] = (u16)(src.visits[i] / 4);
        }
        std::vector<u16> best_visits = p1_visits;

        const uint64_t SEL_H2H_SEED = 0x7070ABCD1234ULL;
        float lr_hi = (cfg.lr > 0.0f) ? cfg.lr : 0.010f;
        float smooth_coeff = (cfg.smooth >= 0.0f) ? cfg.smooth : 0.30f;
        float global_smooth = (cfg.global_smooth >= 0.0f) ? cfg.global_smooth : 0.0020f;
        float l2 = (cfg.l2 >= 0.0f) ? cfg.l2 : 4.0e-7f;

        auto t_start = std::chrono::steady_clock::now();
        printf("=== Reversi Zero v7 (60-Stage, 10,035,900 params) Step B: Self-Play Specialization ===\n");
        printf("Init: %s (%ds -> 60s) | Ref: %s (%ds) | Out: %s\n",
               cfg.in_path.c_str(), src.num_stages,
               has_ref ? cfg.ref_path.c_str() : cfg.in_path.c_str(), ref.num_stages, cfg.out_path.c_str());
        printf("Plan: %d games (batch %d, check every %d, %d threads, TD(%.2f) + E10 exact, lr_hi=%.4f, smooth=%.2f/%.4f)\n",
               cfg.games, cfg.batch, cfg.check_every, cfg.threads, cfg.lambda, lr_hi, smooth_coeff, global_smooth);
        fflush(stdout);

        auto init_h2h = play_h2h_mt(model, ref, 50, 6, 14, SEL_H2H_SEED, cfg.threads);
        double best_score = init_h2h.wr + 0.05 * init_h2h.avg_diff;
        int best_games = 0;
        model.save_bin(cfg.out_path);
        printf("[Init 0g] H2H D6/E14 (100g, %.1fs): %dW-%dD-%dL (%.1f%%, %+.2f, Pairs %d-%d-%d) *INIT*\n",
               init_h2h.elapsed_sec, init_h2h.wins, init_h2h.draws, init_h2h.losses,
               init_h2h.wr, init_h2h.avg_diff, init_h2h.pair_wins, init_h2h.pair_draws, init_h2h.pair_losses);
        fflush(stdout);

        int num_batches = (cfg.games + cfg.batch - 1) / cfg.batch;
        int games_done = 0;
        long long total_pos = 0;
        u64 total_nodes = 0;
        uint64_t sgd_rng = 0x20261217BEEF0002ULL;

        for (int b = 0; b < num_batches; ++b) {
            int cur_batch = std::min(cfg.batch, cfg.games - games_done);
            double progress = (double)games_done / (double)std::max(1, cfg.games);
            double cos_decay = 0.5 * (1.0 + std::cos(3.14159265358979323846 * progress));

            double eps = 0.045 * cos_decay + 0.015;
            double near_best = 0.075 * cos_decay + 0.025;

            auto t_b0 = std::chrono::steady_clock::now();
            std::vector<std::vector<TrainPos>> tbufs(cfg.threads);
            std::vector<u64> tnodes(cfg.threads, 0);
            std::vector<std::thread> workers;

            for (int ti = 0; ti < cfg.threads; ++ti) {
                int g_start = (cur_batch * ti) / cfg.threads;
                int g_end   = (cur_batch * (ti + 1)) / cfg.threads;
                int g_cnt   = g_end - g_start;
                uint64_t trng = 0xD1E2F3A4B5C60001ULL ^ ((uint64_t)(b + 1) * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)(ti + 1) * 0xBF58476D1CE4E5B9ULL);
                workers.emplace_back([&, ti, g_cnt, trng]() mutable {
                    std::vector<EgTTEntry> eg_tt(EG_TT_SIZE);
                    std::memset(eg_tt.data(), 0, sizeof(EgTTEntry) * EG_TT_SIZE);
                    u32 eg_gen = 1;
                    tbufs[ti].reserve((size_t)g_cnt * 52);
                    u64 local_nodes = 0;
                    for (int g = 0; g < g_cnt; ++g) {
                        generate_game_fast(model, trng, 10, eps, near_best, cfg.lambda, tbufs[ti], local_nodes, eg_tt.data(), eg_gen);
                    }
                    tnodes[ti] = local_nodes;
                });
            }
            for (auto& w : workers) w.join();

            size_t bpos = 0;
            for (int ti = 0; ti < cfg.threads; ++ti) {
                bpos += tbufs[ti].size();
                total_nodes += tnodes[ti];
            }
            std::vector<TrainPos> merged;
            merged.reserve(bpos);
            for (int ti = 0; ti < cfg.threads; ++ti) {
                merged.insert(merged.end(), tbufs[ti].begin(), tbufs[ti].end());
                tbufs[ti].clear();
            }
            double gen_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_b0).count();

            auto t_sgd0 = std::chrono::steady_clock::now();
            std::vector<u32> order(merged.size());
            std::iota(order.begin(), order.end(), 0);

            float lr = (float)(lr_hi * cos_decay + lr_hi * 0.20);
            double rmse = run_sgd_epoch(model, p1_visits, g_lr_scale_p1, merged, order, sgd_rng, lr, smooth_coeff, l2, 1.35f);
            model.smooth_adjacent_stages(global_smooth);
            double sgd_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sgd0).count();

            games_done += cur_batch;
            total_pos += (long long)merged.size();

            if (games_done % cfg.check_every == 0 || games_done == cfg.games) {
                auto h2h = play_h2h_mt(model, ref, 50, 6, 14, SEL_H2H_SEED, cfg.threads);
                double comp = h2h.wr + 0.05 * h2h.avg_diff;
                bool is_best = false;
                if (comp > best_score) {
                    best_score = comp;
                    best_games = games_done;
                    best_model = model;
                    best_visits = p1_visits;
                    is_best = true;
                    Model snap = best_model;
                    snap.visits = best_visits;
                    snap.save_bin(cfg.out_path);
                }
                double elap = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                printf("[SP %7d/%d] %5.1fs | %.0f g/s (gen %.1fs, sgd %.2fs) | LR:%.4f RMSE:%.3f | H2H D6/E14 (100g, %.1fs): %dW-%dD-%dL (%.1f%%, %+.2f, Pairs %d-%d-%d)%s\n",
                       games_done, cfg.games, elap, (double)cur_batch / gen_sec, gen_sec, sgd_sec,
                       lr, rmse, h2h.elapsed_sec, h2h.wins, h2h.draws, h2h.losses,
                       h2h.wr, h2h.avg_diff, h2h.pair_wins, h2h.pair_draws, h2h.pair_losses,
                       is_best ? " *BEST*" : "");
                fflush(stdout);
            }
        }

        double elap = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        printf("=== Step B (Self-Play) Complete: %d games (%lld pos) in %.1fs | Best at %d games (SelScore: %.2f) -> %s ===\n",
               games_done, total_pos, elap, best_games, best_score, cfg.out_path.c_str());
        return 0;
    }

    print_usage(argv[0]);
    return 1;
}
