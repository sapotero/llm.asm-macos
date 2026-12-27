#include <metal_stdlib>
using namespace metal;

#define BM 64
#define BN 32
#define LD 72
#define MK 36

struct P {
    uint rows, in_dim, xs, os, nb, gs;
};

static inline float bf(ushort h) { return as_type<float>(uint(h) << 16); }
static inline thread float2 &te(thread simdgroup_float8x8 &m) { return reinterpret_cast<thread float2 &>(m.thread_elements()); }

template <bool F, uint NI, uint K = 64, uint L = LD>
static inline void tile(thread simdgroup_float8x8 (&pm)[NI][4], threadgroup const float *xt, threadgroup const float *wt, uint ni) {
    for (uint k = 0; k < K; k += 8) {
        simdgroup_float8x8 mx[NI], mw[4];
        for (uint j = 0; j < 4; j++) simdgroup_load(mw[j], wt + j * 8 * L + k, L, ulong2(0, 0), true);
        for (uint i = 0; i < NI; i++)
            if (F || i < ni) {
                simdgroup_load(mx[i], xt + i * 8 * L + k, L);
                for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(pm[i][j], mx[i], mw[j], pm[i][j]);
            }
    }
}

kernel void mm(device const uint2 *W [[buffer(0)]], device const ushort *S [[buffer(1)]], device const ushort *B [[buffer(2)]],
               device const float *X [[buffer(3)]], device float *O [[buffer(4)]], constant P &p [[buffer(5)]],
               uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NI = BN / 16;
    threadgroup float wt[BM * MK];
    threadgroup float xt[BN * MK];
    uint G = p.in_dim / 32, gh = p.gs / 64, r0 = tg.x * BM, n0 = tg.y * BN;
    uint wr = t / 2, wh = t % 2, xi = t / 4, xq = t % 4;
    ulong row = min(r0 + wr, p.rows - 1);
    device const uint2 *wp = W + row * G * 2 + wh;
    device const ushort *s = S + row * (G >> gh), *b = B + row * (G >> gh);
    device const float4 *xp = (device const float4 *)(X + ulong(min(n0 + xi, p.nb - 1)) * p.xs) + xq * 2;
    threadgroup float4 *wd = (threadgroup float4 *)(wt + wr * MK + wh * 16);
    threadgroup float4 *xd = (threadgroup float4 *)(xt + xi * MK + xq * 8);
    uint sn = sg / 2 * (BN / 2), sr = sg % 2 * 32, qd = lane / 4;
    uint fm = (qd & 4) + (lane / 2) % 4, fn = (qd & 2) * 2 + lane % 2 * 2;
    uint ni = min((max(int(p.nb - n0 - sn), 0) + 7) / 8, int(NI));
    simdgroup_float8x8 pm[NI][4];
    for (uint i = 0; i < NI; i++)
        for (uint j = 0; j < 4; j++) pm[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = 0; g < G; g++) {
        uint2 v = wp[g * 2];
        float sc = bf(s[g >> gh]), bi = bf(b[g >> gh]);
        for (uint k = 0; k < 2; k++) {
            uint u = v[k];
            wd[k * 2] = float4(uint4(u, u >> 4, u >> 8, u >> 12) & 15) * sc + bi;
            wd[k * 2 + 1] = float4(uint4(u >> 16, u >> 20, u >> 24, u >> 28) & 15) * sc + bi;
        }
        for (uint k = 0; k < 2; k++) xd[k] = xp[g * 8 + k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ni == NI)
            tile<true, NI, 32, MK>(pm, xt + sn * MK, wt + sr * MK, ni);
        else
            tile<false, NI, 32, MK>(pm, xt + sn * MK, wt + sr * MK, ni);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < NI; i++) {
        uint n = n0 + sn + i * 8 + fm;
        if (n < p.nb)
            for (uint j = 0; j < 4; j++) *(device float2 *)(O + ulong(n) * p.os + r0 + sr + j * 8 + fn) = reinterpret_cast<thread float2 &>(pm[i][j].thread_elements());
    }
}

kernel void mh(device const uint2 *W [[buffer(0)]], device const ushort *S [[buffer(1)]], device const ushort *B [[buffer(2)]],
               device const float *X [[buffer(3)]], device float *O [[buffer(4)]], constant P &p [[buffer(5)]],
               uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NI = BN / 16;
    threadgroup half wt[32 * LD];
    threadgroup bfloat xt[BN * MK];
    uint G = p.in_dim / 32, r0 = tg.x * BM, n0 = tg.y * BN;
    uint wr = t / 2, wh = t % 2, xi = t / 4, xq = t % 4;
    ulong row = min(r0 + wr, p.rows - 1);
    device const uint2 *wp = W + row * G * 2 + wh;
    device const ushort *s = S + row * (G / 2), *b = B + row * (G / 2);
    device const float4 *xp = (device const float4 *)(X + ulong(min(n0 + xi, p.nb - 1)) * p.xs) + xq * 2;
    threadgroup half *wd = wt + wh * 16 * LD + wr;
    threadgroup bfloat4 *xd = (threadgroup bfloat4 *)(xt + xi * MK + xq * 8);
    uint sn = sg / 2 * (BN / 2), sr = sg % 2 * 32, qd = lane / 4;
    uint fm = (qd & 4) + (lane / 2) % 4, fn = (qd & 2) * 2 + lane % 2 * 2;
    simdgroup_float8x8 pm[NI][4];
    for (uint i = 0; i < NI; i++)
        for (uint j = 0; j < 4; j++) pm[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = 0; g < G; g++) {
        uint2 v = wp[g * 2];
        half sc = half(bf(s[g / 2])), bi = half(bf(b[g / 2]));
        for (uint k = 0; k < 2; k++) {
            uint u = v[k];
            for (uint c = 0; c < 8; c++) wd[(k * 8 + c) * LD] = half((u >> (4 * c)) & 15) * sc + bi;
        }
        for (uint k = 0; k < 2; k++) xd[k] = bfloat4(xp[g * 8 + k]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_half8x8 mw[4];
            for (uint j = 0; j < 4; j++) simdgroup_load(mw[j], wt + k * LD + sr + j * 8, LD);
            for (uint i = 0; i < NI; i++) {
                simdgroup_float8x8 mx;
                te(mx) = float2(*(threadgroup bfloat2 *)(xt + (sn + i * 8 + fm) * MK + k + fn));
                for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(pm[i][j], mx, mw[j], pm[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < NI; i++) {
        uint n = n0 + sn + i * 8 + fm;
        if (n < p.nb)
            for (uint j = 0; j < 4; j++) *(device float2 *)(O + ulong(n) * p.os + r0 + sr + j * 8 + fn) = te(pm[i][j]);
    }
}

kernel void rt(device const ushort4 *W [[buffer(0)]], device const float *X [[buffer(1)]], device float *O [[buffer(2)]],
               constant P &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NI = BN / 16;
    threadgroup float wt[BM * LD];
    threadgroup float xt[BN * LD];
    uint r0 = tg.x * BM, n0 = tg.y * BN, wr = t / 2, wh = t % 2, xi = t / 4, xq = t % 4;
    device const ushort4 *wp = W + ulong(min(r0 + wr, p.rows - 1)) * (p.in_dim / 4) + wh * 8;
    bool xv = n0 + xi < p.nb;
    device const float4 *xp = (device const float4 *)(X + ulong(min(n0 + xi, p.nb - 1)) * p.xs) + xq * 4;
    threadgroup float4 *wd = (threadgroup float4 *)(wt + wr * LD + wh * 32);
    threadgroup float4 *xd = (threadgroup float4 *)(xt + xi * LD + xq * 16);
    uint sn = sg / 2 * (BN / 2), sr = sg % 2 * 32, qd = lane / 4;
    uint fm = (qd & 4) + (lane / 2) % 4, fn = (qd & 2) * 2 + lane % 2 * 2;
    uint ni = min((max(int(p.nb - n0 - sn), 0) + 7) / 8, int(NI));
    float2 acc[NI][4];
    for (uint i = 0; i < NI; i++)
        for (uint j = 0; j < 4; j++) acc[i][j] = 0;
    for (uint g = 0; g < p.in_dim / 64; g++) {
        for (uint k = 0; k < 8; k++) wd[k] = as_type<float4>(uint4(wp[g * 16 + k]) << 16);
        for (uint k = 0; k < 4; k++) xd[k] = xv ? xp[g * 16 + k] : float4(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 pm[NI][4];
        for (uint i = 0; i < NI; i++)
            for (uint j = 0; j < 4; j++) pm[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (ni == NI)
            tile<true, NI>(pm, xt + sn * LD, wt + sr * LD, ni);
        else
            tile<false, NI>(pm, xt + sn * LD, wt + sr * LD, ni);
        for (uint i = 0; i < NI; i++)
            for (uint j = 0; j < 4; j++) acc[i][j] += reinterpret_cast<thread float2 &>(pm[i][j].thread_elements());
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < NI; i++) {
        uint n = n0 + sn + i * 8 + fm;
        if (n < p.nb)
            for (uint j = 0; j < 4; j++) *(device float2 *)(O + ulong(n) * p.os + r0 + sr + j * 8 + fn) = acc[i][j];
    }
}

kernel void mv(device const uint2 *W [[buffer(0)]], device const ushort *S [[buffer(1)]], device const ushort *B [[buffer(2)]],
               device const float *X [[buffer(3)]], device float *O [[buffer(4)]], constant P &p [[buffer(5)]],
               uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
               uint lane [[thread_index_in_simdgroup]]) {
    uint r0 = (tg * 2 + sg) * 4, gh = p.gs / 64, ng = (p.in_dim / 32) >> gh;
    if (r0 >= p.rows) return;
    device const uint2 *w[4];
    device const ushort *s[4], *b[4];
    for (uint i = 0; i < 4; i++) {
        ulong r = min(r0 + i, p.rows - 1);
        w[i] = W + r * (p.in_dim / 16) + lane;
        s[i] = S + r * ng + ((lane / 2) >> gh);
        b[i] = B + r * ng + ((lane / 2) >> gh);
    }
    device const float4 *x = (device const float4 *)X + lane * 4;
    const float4 lo = float4(1, 1.0f / 16, 1.0f / 256, 1.0f / 4096), hi = lo / 65536;
    float acc[4] = {0, 0, 0, 0};
    for (uint k = 0; k < p.in_dim / 512; k++) {
        float4 x0 = x[k * 128], x1 = x[k * 128 + 1], x2 = x[k * 128 + 2], x3 = x[k * 128 + 3];
        float xs = dot(x0 + x1 + x2 + x3, float4(1));
        x0 *= lo, x1 *= hi, x2 *= lo, x3 *= hi;
        for (uint i = 0; i < 4; i++) {
            uint2 v = w[i][k * 32];
            float qx = dot(x0, float4(v.x & 0xf, v.x & 0xf0, v.x & 0xf00, v.x & 0xf000)) +
                       dot(x1, float4(v.x & 0xf0000, v.x & 0xf00000, v.x & 0xf000000, v.x & 0xf0000000)) +
                       dot(x2, float4(v.y & 0xf, v.y & 0xf0, v.y & 0xf00, v.y & 0xf000)) +
                       dot(x3, float4(v.y & 0xf0000, v.y & 0xf00000, v.y & 0xf000000, v.y & 0xf0000000));
            acc[i] += bf(s[i][(k * 16) >> gh]) * qx + bf(b[i][(k * 16) >> gh]) * xs;
        }
    }
    for (uint i = 0; i < 4; i++) {
        float a = simd_sum(acc[i]);
        if (lane == 0 && r0 + i < p.rows) O[r0 + i] = a;
    }
}

kernel void ms(device const uint2 *W [[buffer(0)]], device const ushort *S [[buffer(1)]], device const ushort *B [[buffer(2)]],
               device const float *X [[buffer(3)]], device float *O [[buffer(4)]], constant P &p [[buffer(5)]],
               uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
               uint lane [[thread_index_in_simdgroup]]) {
    uint qd = lane / 4, fm = (qd & 4) + (lane / 2) % 4, fn = (qd & 2) * 2 + lane % 2 * 2;
    uint G = min(p.in_dim, 8192u) / 64, gh = p.gs / 64, nc = min((p.nb + 7) / 8, 4u), r = (tg * 4 + sg) * 8 + fm;
    ulong rc = min(r, p.rows - 1);
    device const uint2 *w = W + rc * (G * 4) + fn / 2;
    device const ushort *s = S + rc * ((G * 2) >> gh) + ((fn / 4) >> gh), *b = B + rc * ((G * 2) >> gh) + ((fn / 4) >> gh);
    device const float4 *x[4][2];
    simdgroup_float8x8 acc[4];
    for (uint c = 0; c < 4; c++) {
        for (uint e = 0; e < 2; e++) x[c][e] = (device const float4 *)(X + ulong(min(c * 8 + fn + e, p.nb - 1)) * p.xs + fm * 8);
        acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint g = 0; g < G; g++) {
        uint2 wv = w[g * 4];
        float sc = bf(s[(g * 2) >> gh]), bi = bf(b[(g * 2) >> gh]);
        for (uint c = 0; c < 4; c++)
            if (c < nc) {
                float4 xv[2][2] = {{x[c][0][g * 16], x[c][0][g * 16 + 1]}, {x[c][1][g * 16], x[c][1][g * 16 + 1]}};
                for (uint k = 0; k < 8; k++) {
                    simdgroup_float8x8 mx, mw;
                    mx.thread_elements()[0] = xv[0][k / 4][k % 4];
                    mx.thread_elements()[1] = xv[1][k / 4][k % 4];
                    mw.thread_elements()[0] = float((wv.x >> (4 * k)) & 15) * sc + bi;
                    mw.thread_elements()[1] = float((wv.y >> (4 * k)) & 15) * sc + bi;
                    simdgroup_multiply_accumulate(acc[c], mw, mx, acc[c]);
                }
            }
    }
    for (uint c = 0; c < 4; c++)
        for (uint e = 0; e < 2; e++)
            if (c * 8 + fn + e < p.nb && r < p.rows) O[ulong(c * 8 + fn + e) * p.os + r] = acc[c].thread_elements()[e];
}

#define AT 8
#define AK 64
#define HD 128
#define NKB (AK / 8)
#define CL (AK / 4)
#define PER (AK * HD / (AT * 32))
#define NEG -1e30f

struct A {
    uint n, L, win, ks, cs, hg, pad[2];
    float sink[64];
};

static inline void tile(threadgroup half *kv, device const half *b, device const half *c, uint j, uint thi, uint L, uint t) {
    j += t * PER / HD;
    uint e = min(j, thi);
    device const half4 *p = (device const half4 *)((e < L ? c + ulong(e) * HD : b + ulong(e - L) * HD) + t * PER % HD);
    threadgroup half4 *o = (threadgroup half4 *)(kv + t * PER);
    for (uint k = 0; k < PER / 4; k++) o[k] = j <= thi ? p[k] : half4(0);
}

static inline void rows_scale(thread simdgroup_float8x8 *mo, threadgroup float *dg, float v, uint lane) {
    if (simd_all(v == 1.0f)) return;
    uint r = lane / 4, c = (lane % 4) * 2;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    dg[r * 8 + c] = c == r ? v : 0;
    dg[r * 8 + c + 1] = c + 1 == r ? v : 0;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 d;
    simdgroup_load(d, dg, 8);
    for (uint i = 0; i < 16; i++) simdgroup_multiply(mo[i], d, mo[i]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void attn(device const float *Q [[buffer(0)]], device const half *KB [[buffer(1)]], device const half *VB [[buffer(2)]],
                 device const half *KC [[buffer(3)]], device const half *VC [[buffer(4)]], device float *O [[buffer(5)]],
                 constant A &a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint2 ng [[threadgroups_per_grid]], uint t [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half kv[AK * HD];
    threadgroup float sp[AT * 8 * AK];
    uint g = tg.y, t0 = tg.x * AT, tok = min(t0 + sg, a.n - 1);
    bool live = t0 + sg < a.n;
    uint hi = a.L + tok, lo = a.win && hi > a.win ? hi - a.win : 0;
    uint thi = a.L + min(t0 + AT, a.n) - 1, tlo = a.win && a.L + t0 > a.win ? a.L + t0 - a.win : 0;
    device const float *q = Q + ulong(tok) * (ng.y * a.hg * HD) + g * (a.hg * HD);
    device const half *kb = KB + ulong(g) * a.ks, *vb = VB + ulong(g) * a.ks, *kc = KC + ulong(g) * a.cs, *vc = VC + ulong(g) * a.cs;
    threadgroup float *s = sp + sg * 8 * AK;
    simdgroup_float8x8 mo[16];
    for (uint i = 0; i < 16; i++) mo[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint r = lane / 4, c0 = (lane % 4) * CL;
    float m = NEG, l = 0;
    for (uint jb = 0, nj = thi < tlo ? 0 : (thi - tlo) / AK + 1; jb < nj; jb++) {
        uint j0 = tlo + jb * AK;
        bool on = live && lo < j0 + AK && hi >= j0;
        tile(kv, kb, kc, j0, thi, a.L, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (on) {
            simdgroup_float8x8 ms[NKB];
            for (uint k = 0; k < NKB; k++) ms[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint i = 0; i < 16; i++) {
                simdgroup_float8x8 mq;
                simdgroup_load(mq, q + i * 8, HD);
                for (uint k = 0; k < NKB; k++) {
                    simdgroup_half8x8 mk;
                    simdgroup_load(mk, kv + k * 8 * HD + i * 8, HD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(ms[k], mq, mk, ms[k]);
                }
            }
            for (uint k = 0; k < NKB; k++) simdgroup_store(ms[k], s + k * 8, AK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float x[CL], mx = NEG, sum = 0;
            for (uint k = 0; k < CL; k++) {
                uint j = j0 + c0 + k;
                x[k] = j >= lo && j <= hi ? s[r * AK + c0 + k] : NEG;
                mx = max(mx, x[k]);
            }
            mx = max(mx, simd_shuffle_xor(mx, 1));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(m, mx);
            for (uint k = 0; k < CL; k++) {
                x[k] = precise::exp(x[k] - mx);
                sum += x[k];
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 2);
            float al = precise::exp(m - mx);
            l = l * al + sum;
            m = mx;
            rows_scale(mo, s, al, lane);
            for (uint k = 0; k < CL; k++) s[r * AK + c0 + k] = x[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tile(kv, vb, vc, j0, thi, a.L, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (on) {
            simdgroup_float8x8 mp[NKB];
            for (uint k = 0; k < NKB; k++) simdgroup_load(mp[k], s + k * 8, AK);
            for (uint i = 0; i < 16; i++)
                for (uint k = 0; k < NKB; k++) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, kv + k * 8 * HD + i * 8, HD);
                    simdgroup_multiply_accumulate(mo[i], mp[k], mv, mo[i]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!live) return;
    float sk = a.sink[g * 8 + r], mf = max(m, sk), e = precise::exp(m - mf);
    rows_scale(mo, s, e / (l * e + precise::exp(sk - mf)), lane);
    uint fm = (lane / 4 & 4) + (lane / 2) % 4, fn = (lane / 4 & 2) * 2 + lane % 2 * 2;
    device float *o = O + ulong(tok) * (ng.y * a.hg * HD) + g * (a.hg * HD) + fm * HD + fn;
    if (fm < a.hg)
        for (uint i = 0; i < 16; i++) *(device float2 *)(o + i * 8) = reinterpret_cast<thread float2 &>(mo[i].thread_elements());
}

struct R {
    uint n, add;
    float eps;
};

kernel void rn(device float *X [[buffer(0)]], device float *H [[buffer(1)]], device const float *W [[buffer(2)]],
               constant R &r [[buffer(3)]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ps[32];
    uint n = min(r.n, 16384u);
    float sum = 0;
    for (uint i = t; i < n; i += 1024) {
        float x = X[i];
        if (r.add) {
            x += H[i];
            X[i] = x;
        }
        sum = fma(x, x, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) ps[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(ps[lane]);
    float s = precise::divide(1.0f, precise::sqrt(precise::divide(sum, float(n)) + r.eps));
    for (uint i = t; i < n; i += 1024) H[i] = X[i] * s * W[i];
}

struct RQ {
    uint nq, nk, cs;
    float scale;
};

kernel void rq(device float *Q [[buffer(0)]], device const float *K [[buffer(1)]], device const float *V [[buffer(2)]],
               device const float *T [[buffer(3)]], device half *KC [[buffer(4)]], device half *VC [[buffer(5)]],
               constant RQ &q [[buffer(6)]], uint h [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    float c = T[i], s = T[HD / 2 + i];
    if (h < q.nq) {
        device float *x = Q + h * HD;
        float x0 = x[i], x1 = x[HD / 2 + i];
        x[i] = fma(-x1, s, x0 * c) * q.scale;
        x[HD / 2 + i] = fma(x0, s, x1 * c) * q.scale;
    } else if (h < q.nq + q.nk) {
        device const float *x = K + (h - q.nq) * HD;
        device half *o = KC + (h - q.nq) * q.cs;
        float x0 = x[i], x1 = x[HD / 2 + i];
        o[i] = half(fma(-x1, s, x0 * c));
        o[HD / 2 + i] = half(fma(x0, s, x1 * c));
    } else {
        device const float *x = V + (h - q.nq - q.nk) * HD;
        device half *o = VC + (h - q.nq - q.nk) * q.cs;
        o[i] = half(x[i]);
        o[HD / 2 + i] = half(x[HD / 2 + i]);
    }
}

kernel void sm(device float *A [[buffer(0)]], device const float *B [[buffer(1)]], constant uint &n [[buffer(2)]],
               uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float x = A[i], e = precise::exp(-abs(x));
    A[i] = precise::divide((x < 0 ? e : 1.0f) * x, e + 1.0f) * B[i];
}

#define SB 8192
#define JB 1024

struct AS {
    uint n, nb, cs, nk;
};

template <uint HG>
static inline void split(device const float *Q, device const half *KC, device const half *VC, device float *P, device float *SM,
                         constant AS &a, uint tg, uint lane) {
    uint g = tg % a.nk, b = tg / a.nk, ch = (a.n + a.nb - 1) / a.nb, j0 = min(b * ch, a.n), nj = min(min(ch, a.n - j0), uint(SB));
    device const half4 *k = (device const half4 *)(KC + ulong(g) * a.cs + ulong(j0) * HD) + lane;
    device const half4 *v = (device const half4 *)(VC + ulong(g) * a.cs + ulong(j0) * HD) + lane;
    float4 q[HG], o[HG];
    float m[HG], l[HG];
    for (uint h = 0; h < HG; h++) {
        q[h] = ((device const float4 *)(Q + (g * HG + h) * HD))[lane];
        o[h] = 0, m[h] = NEG, l[h] = 0;
    }
    for (uint j = 0; j < nj; j++) {
        float4 kr = float4(k[j * 32]), vr = float4(v[j * 32]);
        for (uint h = 0; h < HG; h++) {
            float s = simd_sum(dot(q[h], kr)), mx = max(m[h], s), f = exp(m[h] - mx), e = exp(s - mx);
            m[h] = mx;
            l[h] = l[h] * f + e;
            o[h] = o[h] * f + e * vr;
        }
    }
    for (uint h = 0; h < HG; h++) {
        ulong i = ulong(g * HG + h) * a.nb + b;
        ((device float4 *)(P + i * HD))[lane] = o[h];
        if (lane == 0) *(device float2 *)(SM + i * 2) = float2(l[h], m[h]);
    }
}

kernel void as(device const float *Q [[buffer(0)]], device const half *KC [[buffer(1)]], device const half *VC [[buffer(2)]],
               device float *P [[buffer(3)]], device float *SM [[buffer(4)]], constant AS &a [[buffer(5)]],
               uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    split<7>(Q, KC, VC, P, SM, a, tg, lane);
}

kernel void as3(device const float *Q [[buffer(0)]], device const half *KC [[buffer(1)]], device const half *VC [[buffer(2)]],
                device float *P [[buffer(3)]], device float *SM [[buffer(4)]], constant AS &a [[buffer(5)]],
                uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    split<3>(Q, KC, VC, P, SM, a, tg, lane);
}

kernel void aj(device const float *P [[buffer(0)]], device const float *SM [[buffer(1)]], device float *O [[buffer(2)]],
               constant AS &a [[buffer(3)]], uint h [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    uint nb = min(a.nb, uint(JB));
    device const float2 *sm = (device const float2 *)SM + ulong(h) * a.nb;
    device const float *p = P + ulong(h) * a.nb * HD + t;
    float m = NEG, l = 0, o = 0;
    for (uint b = 0; b < nb; b++) m = max(m, sm[b].y);
    for (uint b = 0; b < nb; b++) {
        float w = exp(sm[b].y - m);
        l += w * sm[b].x;
        o += w * p[b * HD];
    }
    O[h * HD + t] = o / l;
}

#define PQ 32
#define PK 16
#define LQ (HD + 8)
#define LK (PK + 8)
#define PB 16384

static inline void mma(thread float2 &d, float2 a, float2 b) {
    simdgroup_float8x8 ma, mb, md;
    te(ma) = a, te(mb) = b, te(md) = d;
    simdgroup_multiply_accumulate(md, ma, mb, md);
    d = te(md);
}

template <typename T>
static inline void qtile(threadgroup T *qs, device const float *q, uint t) {
    device const float4 *s = (device const float4 *)(q + t % 4 * 32);
    threadgroup vec<T, 4> *d = (threadgroup vec<T, 4> *)(qs + t / 4 * LQ + t % 4 * 32);
    float lim = sizeof(T) == 2 ? HALF_MAX : FLT_MAX;
    for (uint i = 0; i < 8; i++) d[i] = vec<T, 4>(clamp(s[i], -lim, lim));
}

template <typename T, bool WN = false>
static inline void keys(threadgroup const T *qs, threadgroup half *kv, device const half *k, device const half *v, uint t, uint sg,
                        uint lane, uint col, uint pos, uint lo, thread float2 *ot, thread float &mx, thread float &sum) {
    uint sm = (lane / 4 & 4) + (lane / 2) % 4, sn = (lane / 4 & 2) * 2 + lane % 2 * 2;
    threadgroup half *kd = kv + t % 8 * 16 * LK + t / 8;
    threadgroup half4 *vd = (threadgroup half4 *)(kv + t / 8 * LQ + t % 8 * 16);
    threadgroup const T *qp = qs + (sg * 8 + sm) * LQ + sn;
    threadgroup const half *kp = kv + sm * LK + sn, *vp = kv + sm * LQ + sn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 4; i++) {
        half4 x = ((device const half4 *)(k + t % 8 * 16))[i];
        for (uint c = 0; c < 4; c++) kd[(i * 4 + c) * LK] = x[c];
    }
    float2 st[2] = {0, 0};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = 0; d < 16; d++) {
        simdgroup_barrier(mem_flags::mem_none);
        float2 qt = float2(*(threadgroup const vec<T, 2> *)(qp + d * 8));
        float2 k0 = float2(*(threadgroup const half2 *)(kp + d * 8 * LK)), k1 = float2(*(threadgroup const half2 *)(kp + d * 8 * LK + 8));
        simdgroup_barrier(mem_flags::mem_none);
        mma(st[0], qt, k0);
        mma(st[1], qt, k1);
    }
    for (uint j = 0; j < 2; j++) {
        uint c = col + j * 8 + sn;
        st[j] = select(st[j] * M_LOG2E_F, float2(NEG), bool2(pos < c || c < lo, pos < c + 1 || c + 1 < lo));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 4; i++) vd[i] = ((device const half4 *)(v + t % 8 * 16))[i];
    float nm = max(max(st[0].x, st[0].y), max(st[1].x, st[1].y));
    nm = max(nm, simd_shuffle_xor(nm, 1));
    nm = max(max(nm, simd_shuffle_xor(nm, 8)), mx);
    st[0] = fast::exp2(st[0] - nm), st[1] = fast::exp2(st[1] - nm);
    if (WN && nm <= NEG) st[0] = 0, st[1] = 0;
    float f = fast::exp2(mx - nm), s = st[0].x + st[0].y + st[1].x + st[1].y;
    s += simd_shuffle_xor(s, 1);
    s += simd_shuffle_xor(s, 8);
    sum = sum * f + s, mx = nm;
    for (uint i = 0; i < 16; i++) ot[i] *= f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 16; i++)
        for (uint j = 0; j < 2; j++) {
            simdgroup_barrier(mem_flags::mem_none);
            float2 vt = float2(*(threadgroup const half2 *)(vp + j * 8 * LQ + i * 8));
            simdgroup_barrier(mem_flags::mem_none);
            mma(ot[i], st[j], vt);
        }
}

struct AP {
    uint n, L, cs, hg;
};

struct APW {
    uint n, L, cs, hg, win;
};

template <typename S, bool WN>
static inline void prompt(threadgroup half *qs, threadgroup half *kv, device const float *Q, device const half *KC, device const half *VC,
                          device float *O, constant S &a, uint win, uint2 tg, uint2 ng, uint t, uint sg, uint lane) {
    uint q0 = tg.x * PQ, kl = a.L + a.n, row = q0 + sg * 8 + (lane / 4 & 4) + (lane / 2) % 4, sn = (lane / 4 & 2) * 2 + lane % 2 * 2;
    uint nb = min((a.L + min(q0 + PQ, a.n) + PK - 1) / PK, uint(PB));
    ulong ts = ng.y * HD, qo = ulong(tg.y) * HD;
    device const half *kc = KC + ulong(tg.y / a.hg) * a.cs, *vc = VC + ulong(tg.y / a.hg) * a.cs;
    qtile(qs, Q + min(q0 + t / 4, a.n - 1) * ts + qo, t);
    float2 ot[16];
    for (uint i = 0; i < 16; i++) ot[i] = 0;
    float mx = NEG, sum = 0;
    uint lo = win && a.L + row >= win ? a.L + row + 1 - win : 0;
    for (uint kb = win && a.L + q0 >= win ? (a.L + q0 + 1 - win) / PK : 0; kb < nb; kb++) {
        ulong ko = ulong(min(kb * PK + t / 8, kl - 1)) * HD;
        keys<half, WN>(qs, kv, kc + ko, vc + ko, t, sg, lane, kb * PK, a.L + row, lo, ot, mx, sum);
    }
    if (row < a.n)
        for (uint i = 0; i < 16; i++) *(device float2 *)(O + row * ts + qo + i * 8 + sn) = ot[i] / sum;
}

kernel void ap(device const float *Q [[buffer(0)]], device const half *KC [[buffer(1)]], device const half *VC [[buffer(2)]],
               device float *O [[buffer(3)]], constant AP &a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
               uint2 ng [[threadgroups_per_grid]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half qs[PQ * LQ];
    threadgroup half kv[LK * HD];
    prompt<AP, false>(qs, kv, Q, KC, VC, O, a, 0, tg, ng, t, sg, lane);
}

kernel void apw(device const float *Q [[buffer(0)]], device const half *KC [[buffer(1)]], device const half *VC [[buffer(2)]],
                device float *O [[buffer(3)]], constant APW &a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                uint2 ng [[threadgroups_per_grid]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half qs[PQ * LQ];
    threadgroup half kv[LK * HD];
    prompt<APW, true>(qs, kv, Q, KC, VC, O, a, a.win, tg, ng, t, sg, lane);
}

struct AR {
    uint n, nb, cs, nk, L, sb;
};

struct ARW {
    uint n, nb, cs, nk, L, sb, win;
};

template <uint HG, typename S, bool WN>
static inline void rows(threadgroup float *qs, threadgroup half *kv, device const float *Q, device const half *KC, device const half *VC,
                        device float *P, device float *SM, constant S &a, uint win, uint2 tg, uint t, uint sg, uint lane) {
    uint nr = HG * a.n, rbs = (nr + PQ - 1) / PQ, sp = tg.x / rbs, r0 = tg.x % rbs * PQ, kl = a.L + a.n, kn = (kl + PK - 1) / PK;
    uint row = r0 + sg * 8 + (lane / 4 & 4) + (lane / 2) % 4, sn = (lane / 4 & 2) * 2 + lane % 2 * 2, lr = min(r0 + t / 4, nr - 1);
    uint kf = min(sp * a.sb, kn), nb = min(min(a.sb, uint(PB)), kn - kf);
    ulong ts = a.nk * HG * HD;
    device const half *kc = KC + ulong(tg.y) * a.cs, *vc = VC + ulong(tg.y) * a.cs;
    qtile(qs, Q + lr / HG * ts + (tg.y * HG + lr % HG) * HD, t);
    float2 ot[16];
    for (uint i = 0; i < 16; i++) ot[i] = 0;
    float mx = NEG, sum = 0;
    uint pos = a.L + row / HG, lo = win && pos >= win ? pos + 1 - win : 0;
    for (uint kb = kf; kb < kf + nb; kb++) {
        ulong ko = ulong(min(kb * PK + t / 8, kl - 1)) * HD;
        keys<float, WN>(qs, kv, kc + ko, vc + ko, t, sg, lane, kb * PK, pos, lo, ot, mx, sum);
    }
    if (row >= nr) return;
    ulong i = (ulong(row / HG) * (a.nk * HG) + tg.y * HG + row % HG) * a.nb + sp;
    for (uint d = 0; d < 16; d++) *(device float2 *)(P + i * HD + d * 8 + sn) = ot[d];
    if (sn == 0) *(device float2 *)(SM + i * 2) = float2(sum, mx * M_LN2_F);
}

kernel void ar(device const float *Q [[buffer(0)]], device const half *KC [[buffer(1)]], device const half *VC [[buffer(2)]],
               device float *P [[buffer(3)]], device float *SM [[buffer(4)]], constant AR &a [[buffer(5)]],
               uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float qs[PQ * LQ];
    threadgroup half kv[LK * HD];
    rows<7, AR, false>(qs, kv, Q, KC, VC, P, SM, a, 0, tg, t, sg, lane);
}

kernel void ar16(device const float *Q [[buffer(0)]], device const half *KC [[buffer(1)]], device const half *VC [[buffer(2)]],
                 device float *P [[buffer(3)]], device float *SM [[buffer(4)]], constant ARW &a [[buffer(5)]],
                 uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float qs[PQ * LQ];
    threadgroup half kv[LK * HD];
    rows<16, ARW, true>(qs, kv, Q, KC, VC, P, SM, a, a.win, tg, t, sg, lane);
}

kernel void nr(device float *X [[buffer(0)]], device float *H [[buffer(1)]], device const float *W [[buffer(2)]],
               constant R &r [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ps[32];
    uint n = min(r.n, 16384u);
    X += ulong(tg) * n, H += ulong(tg) * n;
    float sum = 0;
    for (uint i = t; i < n; i += 1024) {
        float x = X[i];
        if (r.add) {
            x += H[i];
            X[i] = x;
        }
        sum = fma(x, x, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) ps[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(ps[lane]);
    float s = precise::divide(1.0f, precise::sqrt(precise::divide(sum, float(n)) + r.eps));
    for (uint i = t; i < n; i += 1024) H[i] = X[i] * s * W[i];
}

kernel void rr(device float *Q [[buffer(0)]], device const float *K [[buffer(1)]], device const float *V [[buffer(2)]],
               device const float *T [[buffer(3)]], device half *KC [[buffer(4)]], device half *VC [[buffer(5)]],
               constant RQ &q [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    uint h = tg.x;
    ulong n = tg.y;
    float c = T[n * HD + i], s = T[n * HD + HD / 2 + i];
    if (h < q.nq) {
        device float *x = Q + n * (q.nq * HD) + h * HD;
        float x0 = x[i], x1 = x[HD / 2 + i];
        x[i] = fma(-x1, s, x0 * c) * q.scale;
        x[HD / 2 + i] = fma(x0, s, x1 * c) * q.scale;
    } else if (h < q.nq + q.nk) {
        device const float *x = K + n * (q.nk * HD) + (h - q.nq) * HD;
        device half *o = KC + ulong(h - q.nq) * q.cs + n * HD;
        float x0 = x[i], x1 = x[HD / 2 + i];
        o[i] = half(fma(-x1, s, x0 * c));
        o[HD / 2 + i] = half(fma(x0, s, x1 * c));
    } else {
        device const float *x = V + n * (q.nk * HD) + (h - q.nq - q.nk) * HD;
        device half *o = VC + ulong(h - q.nq - q.nk) * q.cs + n * HD;
        o[i] = half(x[i]);
        o[HD / 2 + i] = half(x[HD / 2 + i]);
    }
}

kernel void mq(device const uchar *W [[buffer(0)]], device const ushort *S [[buffer(1)]], device const ushort *B [[buffer(2)]],
               device const float *X [[buffer(3)]], device float *O [[buffer(4)]], constant P &p [[buffer(5)]],
               uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ps[3 * 4 * 32];
    uint fm = (lane / 4 & 4) + (lane / 2) % 4, fn = (lane / 4 & 2) * 2 + lane % 2 * 2, kn = min(p.in_dim, 32768u);
    device const uchar *w[2];
    device const ushort *s[2], *b[2];
    device const float *x[2];
    float2 c[2];
    for (uint t = 0; t < 2; t++) {
        ulong r = min(tg * 16 + t * 8 + fm, p.rows - 1);
        w[t] = W + r * (p.in_dim / 2) + fn * 8;
        s[t] = S + r * (p.in_dim / 64) + fn / 4;
        b[t] = B + r * (p.in_dim / 64) + fn / 4;
        c[t] = 0;
    }
    for (uint j = 0; j < 2; j++) x[j] = X + ulong(min(fn + j, p.nb - 1)) * p.xs + fm * 16;
    for (uint k = sg * 128; k < kn; k += 512) {
        float4 xs[2][4];
        for (uint j = 0; j < 2; j++)
            for (uint g = 0; g < 4; g++) xs[j][g] = ((device const float4 *)(x[j] + k))[g];
        uint4 ws[2];
        float sc[2], bs[2];
        for (uint t = 0; t < 2; t++) {
            device const uint2 *wp = (device const uint2 *)(w[t] + k / 2);
            ws[t] = uint4(wp[0], wp[1]);
            sc[t] = bf(s[t][k / 64]), bs[t] = bf(b[t][k / 64]);
        }
        for (uint g = 0; g < 4; g++)
            for (uint t = 0; t < 2; t++) {
                uint lo = ws[t][g / 2], hi = ws[t][2 + g / 2];
                uint q = g % 2 == 0 ? (lo & 0xffff) | (hi << 16) : (lo >> 16) | (hi & 0xffff0000);
                for (uint i = 0; i < 4; i++) {
                    half2 v = as_type<half2>(((q >> (4 * i)) & 0x000f000f) | 0x64006400) - half2(1024.0h);
                    float2 wa = fma(float2(v), float2(sc[t]), float2(bs[t]));
                    mma(c[t], wa, float2(xs[0][g][i], xs[1][g][i]));
                }
            }
    }
    if (sg > 0)
        for (uint e = 0; e < 4; e++) ps[((sg - 1) * 4 + e) * 32 + lane] = c[e / 2][e % 2];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0) return;
    for (uint e = 0; e < 4; e++) {
        float a = c[e / 2][e % 2];
        for (uint g = 0; g < 3; g++) a += ps[(g * 4 + e) * 32 + lane];
        uint n = fn + e % 2, r = tg * 16 + e / 2 * 8 + fm;
        if (n < p.nb && r < p.rows) O[ulong(n) * p.os + r] = a;
    }
}

struct RK {
    uint nq, nk, cs;
    float scale, eps;
};

kernel void rk(device float *Q [[buffer(0)]], device const float *K [[buffer(1)]], device const float *V [[buffer(2)]],
               device const float *T [[buffer(3)]], device half *KC [[buffer(4)]], device half *VC [[buffer(5)]],
               device const float *QW [[buffer(6)]], device const float *KW [[buffer(7)]], constant RK &q [[buffer(8)]],
               uint2 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ps[2];
    uint h = tg.x;
    ulong n = tg.y;
    if (h >= q.nq + q.nk) {
        device const float *x = V + n * (q.nk * HD) + (h - q.nq - q.nk) * HD;
        device half *o = VC + ulong(h - q.nq - q.nk) * q.cs + n * HD;
        o[i] = half(x[i]);
        o[HD / 2 + i] = half(x[HD / 2 + i]);
        return;
    }
    bool k = h >= q.nq;
    device float *qo = Q + n * (q.nq * HD) + h * HD;
    device const float *x = k ? K + n * (q.nk * HD) + (h - q.nq) * HD : qo;
    device const float *w = k ? KW : QW;
    float c = T[n * HD + i], s = T[n * HD + HD / 2 + i], x0 = x[i], x1 = x[HD / 2 + i];
    float r0 = fma(-x1, s, x0 * c), r1 = fma(x0, s, x1 * c);
    float sum = simd_sum(fma(r0, r0, r1 * r1));
    if (lane == 0) ps[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float f = precise::divide(1.0f, precise::sqrt(precise::divide(ps[0] + ps[1], float(HD)) + q.eps));
    r0 *= f * w[i], r1 *= f * w[HD / 2 + i];
    if (k) {
        device half *o = KC + ulong(h - q.nq) * q.cs + n * HD;
        o[i] = half(r0);
        o[HD / 2 + i] = half(r1);
    } else {
        qo[i] = r0 * q.scale;
        qo[HD / 2 + i] = r1 * q.scale;
    }
}


struct MF {
    uint rows, in_dim, xs, os, nb, flags;
};

static inline float2 gelu(float2 x) {
    float2 z = abs(x) * M_SQRT1_2_F, t = 1.0f / (1.0f + 0.3275911f * z);
    float2 y = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f)))) * precise::exp(-z * z);
    return 0.5f * x * select(2.0f - y, y, x < 0);
}

kernel void mf(device const half4 *W [[buffer(0)]], device const half *B [[buffer(1)]], device const float *X [[buffer(2)]],
               device float *O [[buffer(3)]], constant MF &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
               uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NI = BN / 16;
    threadgroup half wt[32 * LD];
    threadgroup float xt[BN * MK];
    uint r0 = tg.x * BM, n0 = tg.y * BN, wr = t / 2, wh = t % 2, xi = t / 4, xq = t % 4;
    device const half4 *wp = W + ulong(min(r0 + wr, p.rows - 1)) * (p.in_dim / 4) + wh * 4;
    device const float4 *xp = (device const float4 *)(X + ulong(min(n0 + xi, p.nb - 1)) * p.xs) + xq * 2;
    threadgroup half *wd = wt + wh * 16 * LD + wr;
    threadgroup float4 *xd = (threadgroup float4 *)(xt + xi * MK + xq * 8);
    uint sn = sg / 2 * (BN / 2), sr = sg % 2 * 32, qd = lane / 4;
    uint fm = (qd & 4) + (lane / 2) % 4, fn = (qd & 2) * 2 + lane % 2 * 2;
    simdgroup_float8x8 pm[NI][4];
    for (uint i = 0; i < NI; i++)
        for (uint j = 0; j < 4; j++) pm[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = 0; g < p.in_dim / 32; g++) {
        for (uint k = 0; k < 4; k++) {
            half4 w = wp[g * 8 + k];
            for (uint c = 0; c < 4; c++) wd[(k * 4 + c) * LD] = w[c];
        }
        for (uint k = 0; k < 2; k++) xd[k] = xp[g * 8 + k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_half8x8 mw[4];
            for (uint j = 0; j < 4; j++) simdgroup_load(mw[j], wt + k * LD + sr + j * 8, LD);
            for (uint i = 0; i < NI; i++) {
                simdgroup_float8x8 mx;
                te(mx) = *(threadgroup float2 *)(xt + (sn + i * 8 + fm) * MK + k + fn);
                for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(pm[i][j], mx, mw[j], pm[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < NI; i++) {
        uint n = n0 + sn + i * 8 + fm;
        if (n < p.nb)
            for (uint j = 0; j < 4; j++) {
                uint c = r0 + sr + j * 8 + fn;
                float2 v = te(pm[i][j]);
                if (p.flags & 1) v += float2(*(device const half2 *)(B + c));
                if (p.flags & 2) v = gelu(v);
                device float2 *o = (device float2 *)(O + ulong(n) * p.os + c);
                *o = p.flags & 4 ? *o + v : v;
            }
    }
}

kernel void m1(device const half4 *W [[buffer(0)]], device const half *B [[buffer(1)]], device const float4 *X [[buffer(2)]],
               device float *O [[buffer(3)]], constant MF &p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint r0 = (tg * 2 + sg) * 4, n = p.in_dim / 4;
    if (r0 >= p.rows) return;
    device const half4 *w[4];
    float4 acc[4];
    for (uint i = 0; i < 4; i++) {
        w[i] = W + ulong(min(r0 + i, p.rows - 1)) * n + lane;
        acc[i] = 0;
    }
    for (uint k = 0; k < n; k += 32) {
        float4 x = X[k + lane];
        for (uint i = 0; i < 4; i++) acc[i] += x * float4(w[i][k]);
    }
    for (uint i = 0; i < 4; i++) {
        float2 v = simd_sum(dot(acc[i], float4(1)));
        if (lane != i || r0 + i >= p.rows) continue;
        if (p.flags & 1) v += float(B[r0 + i]);
        if (p.flags & 2) v = gelu(v);
        O[r0 + i] = p.flags & 4 ? O[r0 + i] + v.x : v.x;
    }
}

struct NL {
    uint n;
    float eps;
};

kernel void nl(device const float *X [[buffer(0)]], device float *H [[buffer(1)]], device const half *W [[buffer(2)]],
               device const half *B [[buffer(3)]], constant NL &r [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
               uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ps[64];
    uint n = min(r.n, 16384u);
    X += ulong(tg) * n, H += ulong(tg) * n;
    float s = 0, q = 0;
    for (uint i = t; i < n; i += 1024) s += X[i];
    s = simd_sum(s);
    if (lane == 0) ps[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = precise::divide(simd_sum(ps[lane]), float(n));
    for (uint i = t; i < n; i += 1024) {
        float d = X[i] - m;
        q = fma(d, d, q);
    }
    q = simd_sum(q);
    if (lane == 0) ps[32 + sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float f = precise::divide(1.0f, precise::sqrt(precise::divide(simd_sum(ps[32 + lane]), float(n)) + r.eps));
    for (uint i = t; i < n; i += 1024) H[i] = (X[i] - m) * f * float(W[i]) + float(B[i]);
}

#define FD 64
#define FK 32
#define FKB 64

struct AF {
    uint n, heads;
    float scale;
};

kernel void af(device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]], device const float *V [[buffer(2)]],
               device float *O [[buffer(3)]], constant AF &a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
               uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float kt[FK * LD];
    threadgroup float vt[FK * LD];
    uint fm = (lane / 4 & 4) + (lane / 2) % 4, fn = (lane / 4 & 2) * 2 + lane % 2 * 2;
    uint row = tg.x * 32 + sg * 8 + fm, ki = t / 4, kq = t % 4;
    ulong ts = a.heads * FD, ho = tg.y * FD;
    device const float *q = Q + min(row, a.n - 1) * ts + ho + fn;
    threadgroup float4 *kd = (threadgroup float4 *)(kt + ki * LD + kq * 16), *vd = (threadgroup float4 *)(vt + ki * LD + kq * 16);
    simdgroup_float8x8 mq[FD / 8], mo[FD / 8];
    for (uint d = 0; d < FD / 8; d++) {
        te(mq[d]) = *(device const float2 *)(q + d * 8) * a.scale;
        mo[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float mx = NEG, sum = 0;
    for (uint kb = 0, nb = min((a.n + FK - 1) / FK, uint(FKB)); kb < nb; kb++) {
        ulong ko = min(kb * FK + ki, a.n - 1) * ts + ho + kq * 16;
        for (uint i = 0; i < 4; i++) {
            kd[i] = ((device const float4 *)(K + ko))[i];
            vd[i] = ((device const float4 *)(V + ko))[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 ms[FK / 8];
        for (uint j = 0; j < FK / 8; j++) ms[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0; d < FD / 8; d++)
            for (uint j = 0; j < FK / 8; j++) {
                simdgroup_float8x8 mk;
                simdgroup_load(mk, kt + j * 8 * LD + d * 8, LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(ms[j], mq[d], mk, ms[j]);
            }
        float2 st[FK / 8];
        float nm = NEG;
        for (uint j = 0; j < FK / 8; j++) {
            uint c = kb * FK + j * 8 + fn;
            st[j] = select(te(ms[j]), float2(NEG), bool2(c >= a.n, c + 1 >= a.n));
            nm = max(nm, max(st[j].x, st[j].y));
        }
        nm = max(nm, simd_shuffle_xor(nm, 1));
        nm = max(max(nm, simd_shuffle_xor(nm, 8)), mx);
        float f = precise::exp(mx - nm), s = 0;
        for (uint j = 0; j < FK / 8; j++) {
            st[j] = precise::exp(st[j] - nm);
            s += st[j].x + st[j].y;
        }
        s += simd_shuffle_xor(s, 1);
        s += simd_shuffle_xor(s, 8);
        sum = sum * f + s, mx = nm;
        for (uint d = 0; d < FD / 8; d++) {
            te(mo[d]) *= f;
            for (uint j = 0; j < FK / 8; j++) {
                simdgroup_float8x8 mp, mv;
                te(mp) = st[j];
                simdgroup_load(mv, vt + j * 8 * LD + d * 8, LD);
                simdgroup_multiply_accumulate(mo[d], mp, mv, mo[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < a.n)
        for (uint d = 0; d < FD / 8; d++) *(device float2 *)(O + row * ts + ho + d * 8 + fn) = te(mo[d]) / sum;
}

#define LB 201
#define LF 400
#define LH 160
#define LM 128

kernel void lm(device const float *S [[buffer(0)]], device const float *T [[buffer(1)]], device const float *M [[buffer(2)]],
               device float *O [[buffer(3)]], constant float &lo [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
               uint t [[thread_index_in_threadgroup]]) {
    threadgroup float pw[256];
    device const float4 *s = (device const float4 *)(S + tg.y * LH), *c = (device const float4 *)(T + min(t, LB - 1u) * (2 * LF));
    float4 re = 0, im = 0;
    for (uint i = 0; i < LF / 4; i++) {
        re += s[i] * c[i];
        im += s[i] * c[LF / 4 + i];
    }
    float a = dot(re, float4(1)), b = dot(im, float4(1));
    pw[t] = a * a + b * b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t >= LM) return;
    float e = 0;
    for (uint k = 0; k < LB; k++) e += pw[k] * M[t * LB + k];
    O[(tg.y + 1) * LM + t] = precise::log10(max(e, lo));
}

#define OK 2048
#define OS 16

kernel void a1(device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]], device const float *V [[buffer(2)]],
               device float *O [[buffer(3)]], constant AF &a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
               uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float w[OK];
    threadgroup float ps[64];
    threadgroup float po[OS * FD];
    uint nk = min(a.n, uint(OK)), ho = tg * FD;
    ulong ts = a.heads * FD;
    device const float4 *q = (device const float4 *)(Q + ho);
    float mx = NEG, sum = 0, o = 0;
    for (uint k = t; k < nk; k += OS * FD) {
        device const float4 *kp = (device const float4 *)(K + k * ts + ho);
        float4 s = 0;
        for (uint i = 0; i < FD / 4; i++) s += q[i] * kp[i];
        w[k] = dot(s, float4(1)) * a.scale;
        mx = max(mx, w[k]);
    }
    mx = simd_max(mx);
    if (lane == 0) ps[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = simd_max(ps[lane]);
    for (uint k = t; k < nk; k += OS * FD) {
        w[k] = precise::exp(w[k] - mx);
        sum += w[k];
    }
    sum = simd_sum(sum);
    if (lane == 0) ps[32 + sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = t / FD; k < nk; k += OS) o = fma(w[k], V[k * ts + ho + t % FD], o);
    po[t] = o;
    sum = simd_sum(ps[32 + lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t >= FD) return;
    o = 0;
    for (uint s = 0; s < OS; s++) o += po[s * FD + t];
    O[ho + t] = o / sum;
}

struct PN {
    uint n, post;
    float eps, peps;
};

kernel void pn(device float *X [[buffer(0)]], device float *H [[buffer(1)]], device const float *W [[buffer(2)]],
               device const float *PW [[buffer(3)]], constant PN &r [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
               uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ps[64];
    uint n = min(r.n, 16384u);
    X += ulong(tg) * n, H += ulong(tg) * n;
    float q = 0, sum = 0;
    for (uint i = t; i < n; i += 1024) q = fma(H[i], H[i], q);
    q = simd_sum(q);
    if (lane == 0) ps[32 + sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q = precise::divide(1.0f, precise::sqrt(precise::divide(simd_sum(ps[32 + lane]), float(n)) + r.peps));
    for (uint i = t; i < n; i += 1024) {
        float x = X[i];
        if (r.post) {
            x = fma(H[i] * q, PW[i], x);
            X[i] = x;
        }
        sum = fma(x, x, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) ps[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = precise::divide(1.0f, precise::sqrt(precise::divide(simd_sum(ps[lane]), float(n)) + r.eps));
    for (uint i = t; i < n; i += 1024) H[i] = X[i] * s * W[i];
}

struct QN {
    uint nq, nk, cs;
    float scale, eps;
    uint rope;
};

kernel void qn(device float *Q [[buffer(0)]], device const float *K [[buffer(1)]], device const float *V [[buffer(2)]],
               device const float *T [[buffer(3)]], device half *KC [[buffer(4)]], device half *VC [[buffer(5)]],
               device const float *QW [[buffer(6)]], device const float *KW [[buffer(7)]], constant QN &q [[buffer(8)]],
               uint2 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ps[2];
    uint h = tg.x;
    ulong n = tg.y;
    if (h >= q.nq + q.nk) {
        device const float2 *x = (device const float2 *)(V + n * (q.nk * HD) + (h - q.nq - q.nk) * HD);
        ((device half2 *)(VC + ulong(h - q.nq - q.nk) * q.cs + n * HD))[i] = half2(x[i]);
        return;
    }
    bool k = h >= q.nq;
    device float2 *qo = (device float2 *)(Q + n * (q.nq * HD) + h * HD);
    device const float2 *x = k ? (device const float2 *)(K + n * (q.nk * HD) + (h - q.nq) * HD) : qo;
    device const float2 *w = (device const float2 *)(k ? KW : QW);
    float2 v = x[i];
    float sum = simd_sum(dot(v, v));
    if (lane == 0) ps[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v *= precise::divide(1.0f, precise::sqrt(precise::divide(ps[0] + ps[1], float(HD)) + q.eps)) * w[i];
    if (q.rope) {
        float c = T[n * HD + i], s = T[n * HD + HD / 2 + i];
        v = float2(fma(-v.y, s, v.x * c), fma(v.x, s, v.y * c));
    }
    if (k)
        ((device half2 *)(KC + ulong(h - q.nq) * q.cs + n * HD))[i] = half2(v);
    else
        qo[i] = v * q.scale;
}

kernel void gm(device float *A [[buffer(0)]], device const float *B [[buffer(1)]], constant uint &n [[buffer(2)]],
               uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    A[i] = precise::divide(A[i], 1.0f + precise::exp(-B[i]));
}

struct TC {
    uint n;
    float scale, cap;
};

kernel void tc(device float *O [[buffer(0)]], constant TC &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    O[i] = p.cap * precise::tanh(precise::divide(O[i] * p.scale, p.cap));
}

struct MW {
    uint rows, in_dim;
};

kernel void mv256(device const uint2 *W [[buffer(0)]], device const half2 *C [[buffer(1)]], device const float *X [[buffer(2)]],
                  device float *O [[buffer(3)]], constant MW &p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint r0 = (tg * 2 + sg) * 4;
    if (r0 >= p.rows) return;
    device const uint2 *w[4];
    device const half2 *c[4];
    for (uint i = 0; i < 4; i++) {
        ulong r = min(r0 + i, p.rows - 1);
        w[i] = W + r * (p.in_dim / 16) + lane;
        c[i] = C + r * (p.in_dim / 256) + lane / 16;
    }
    device const float4 *x = (device const float4 *)X + lane * 4;
    const float4 lo = float4(1, 1.0f / 16, 1.0f / 256, 1.0f / 4096), hi = lo / 65536;
    float acc[4] = {0, 0, 0, 0};
    for (uint k = 0; k < p.in_dim / 512; k++) {
        float4 x0 = x[k * 128], x1 = x[k * 128 + 1], x2 = x[k * 128 + 2], x3 = x[k * 128 + 3];
        float xs = dot(x0 + x1 + x2 + x3, float4(1));
        x0 *= lo, x1 *= hi, x2 *= lo, x3 *= hi;
        for (uint i = 0; i < 4; i++) {
            uint2 v = w[i][k * 32];
            float2 sc = float2(c[i][k * 2]);
            float qx = dot(x0, float4(v.x & 0xf, v.x & 0xf0, v.x & 0xf00, v.x & 0xf000)) +
                       dot(x1, float4(v.x & 0xf0000, v.x & 0xf00000, v.x & 0xf000000, v.x & 0xf0000000)) +
                       dot(x2, float4(v.y & 0xf, v.y & 0xf0, v.y & 0xf00, v.y & 0xf000)) +
                       dot(x3, float4(v.y & 0xf0000, v.y & 0xf00000, v.y & 0xf000000, v.y & 0xf0000000));
            acc[i] += sc.x * qx + sc.y * xs;
        }
    }
    for (uint i = 0; i < 4; i++) {
        float a = simd_sum(acc[i]);
        if (lane == 0 && r0 + i < p.rows) O[r0 + i] = a;
    }
}

struct MB {
    uint rows, in_dim, xs, os, nb, flags, ws;
    float s2;
};

static inline float2 mb_out(float2 v, device const float *G, device const float2 *o, uint c, uint flags) {
    if (flags & 2) v = max(v, 0.0f) * max(v, 0.0f);
    if (flags & 1) v *= *(device const float2 *)(G + c);
    return flags & 4 ? *o + v : v;
}

kernel void mb(device const ushort4 *W [[buffer(0)]], device const float *G [[buffer(1)]], device const float *X [[buffer(2)]],
               device float *O [[buffer(3)]], constant MB &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
               uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NI = BN / 16;
    threadgroup bfloat wt[32 * LD];
    threadgroup float xt[BN * MK];
    uint r0 = tg.x * BM, n0 = tg.y * BN, wr = t / 2, wh = t % 2, xi = t / 4, xq = t % 4;
    device const ushort4 *wp = W + ulong(min(r0 + wr, p.rows - 1)) * (p.ws / 4) + wh * 4;
    device const float4 *xp = (device const float4 *)(X + ulong(min(n0 + xi, p.nb - 1)) * p.xs) + xq * 2;
    threadgroup bfloat *wd = wt + wh * 16 * LD + wr;
    threadgroup float4 *xd = (threadgroup float4 *)(xt + xi * MK + xq * 8);
    uint sn = sg / 2 * (BN / 2), sr = sg % 2 * 32, qd = lane / 4;
    uint fm = (qd & 4) + (lane / 2) % 4, fn = (qd & 2) * 2 + lane % 2 * 2;
    bool live = n0 + sn < p.nb;
    simdgroup_float8x8 pm[NI][4];
    for (uint i = 0; i < NI; i++)
        for (uint j = 0; j < 4; j++) pm[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = 0; g < p.in_dim / 32; g++) {
        for (uint k = 0; k < 4; k++) {
            bfloat4 w = as_type<bfloat4>(wp[g * 8 + k]);
            for (uint c = 0; c < 4; c++) wd[(k * 4 + c) * LD] = w[c];
        }
        for (uint k = 0; k < 2; k++) xd[k] = xp[g * 8 + k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; live && k < 32; k += 8) {
            simdgroup_bfloat8x8 mw[4];
            for (uint j = 0; j < 4; j++) simdgroup_load(mw[j], wt + k * LD + sr + j * 8, LD);
            for (uint i = 0; i < NI; i++) {
                simdgroup_float8x8 mx;
                te(mx) = *(threadgroup float2 *)(xt + (sn + i * 8 + fm) * MK + k + fn);
                for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(pm[i][j], mx, mw[j], pm[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < NI; i++) {
        uint n = n0 + sn + i * 8 + fm;
        for (uint j = 0; j < 4; j++) {
            uint c = r0 + sr + j * 8 + fn;
            if (n >= p.nb || c >= p.rows) continue;
            device float2 *o = (device float2 *)(O + ulong(n) * p.os + c);
            *o = mb_out(te(pm[i][j]), G, o, c, p.flags);
        }
    }
}

kernel void mvb(device const ushort4 *W [[buffer(0)]], device const float *G [[buffer(1)]], device const float4 *X [[buffer(2)]],
                device float *O [[buffer(3)]], constant MB &p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint r0 = (tg * 2 + sg) * 4, n = p.in_dim / 4;
    if (r0 >= p.rows) return;
    device const ushort4 *w[4];
    float4 acc[4];
    for (uint i = 0; i < 4; i++) {
        w[i] = W + ulong(min(r0 + i, p.rows - 1)) * n + lane;
        acc[i] = 0;
    }
    for (uint k = 0; k < n; k += 32) {
        float4 x = X[k + lane];
        for (uint i = 0; i < 4; i++) acc[i] += x * as_type<float4>(uint4(w[i][k]) << 16);
    }
    for (uint i = 0; i < 4; i++) {
        float v = simd_sum(dot(acc[i], float4(1)));
        if (lane != i || r0 + i >= p.rows) continue;
        if (p.flags & 2) v = max(v, 0.0f) * max(v, 0.0f);
        if (p.flags & 1) v *= G[r0 + i];
        O[r0 + i] = p.flags & 4 ? O[r0 + i] + v : v;
    }
}

struct GN {
    uint n, groups;
    float eps;
};

kernel void gn(device const float *X [[buffer(0)]], device float *H [[buffer(1)]], device const float *W [[buffer(2)]],
               device const float *B [[buffer(3)]], constant GN &r [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
               uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ps[32];
    uint n = min(r.n, 16384u), g = tg % r.groups;
    X += ulong(tg) * n, H += ulong(tg) * n, W += g * n, B += g * n;
    float sum = 0;
    for (uint i = t; i < n; i += 1024) sum = fma(X[i], X[i], sum);
    sum = simd_sum(sum);
    if (lane == 0) ps[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(ps[lane]);
    float s = precise::divide(1.0f, precise::sqrt(precise::divide(sum, float(n)) + r.eps));
    for (uint i = t; i < n; i += 1024) H[i] = fma(X[i] * s, W[i], B[i]);
}

#define SEQ_MAX 4096

static inline float silu1(float x) {
    float e = precise::exp(-abs(x));
    return precise::divide((x < 0 ? e : 1.0f) * x, e + 1.0f);
}

#define DK 64
#define DV 32
#define DH 96
#define DG 12
#define DM 3
#define DKD (DK * DH / DG)
#define DVD (DV * DH)
#define DAB ((DM + 1) * DH)

struct CV {
    uint n, xs;
};

kernel void cv(device const float *X [[buffer(0)]], device const float4 *W [[buffer(1)]], device const float *S [[buffer(2)]],
               device float *XO [[buffer(3)]], device float *SO [[buffer(4)]], device float *Z [[buffer(5)]],
               device const float *AB [[buffer(6)]], device const float *AD [[buffer(7)]], device const float *DT [[buffer(8)]],
               device float *ABO [[buffer(9)]], constant CV &p [[buffer(10)]], uint c [[thread_position_in_grid]]) {
    if (c >= DM * DVD) return;
    float4 w = W[c];
    float3 s = float3(S[c * 3], S[c * 3 + 1], S[c * 3 + 2]);
    uint g = c - DVD;
    float ad = AD[g % DH], dt = DT[g % DH];
    for (uint t = 0, n = min(p.n, uint(SEQ_MAX)); t < n; t++) {
        device float *z = Z + ulong(t) * DVD + c;
        ulong ai = ulong(t) * DAB + g;
        float xv = X[ulong(t) * p.xs + c];
        XO[ulong(t) * p.xs + c] = silu1(dot(w.xyz, s) + w.w * xv);
        s = float3(s.yz, xv);
        if (c < DVD)
            *z = silu1(*z);
        else if (g < DH) {
            float a = AB[ai] + dt;
            ABO[ai] = precise::exp((a > 20.0f ? a : precise::log(1.0f + precise::exp(a))) * ad);
        } else if (g < DAB)
            ABO[ai] = precise::divide(1.0f, 1.0f + precise::exp(-AB[ai]));
    }
    SO[c * 3] = s.x, SO[c * 3 + 1] = s.y, SO[c * 3 + 2] = s.z;
}

kernel void ck(device const float *X [[buffer(0)]], device const float4 *W [[buffer(1)]], device const float *S [[buffer(2)]],
               device float *XO [[buffer(3)]], device float *SO [[buffer(4)]], constant CV &p [[buffer(5)]],
               uint i [[thread_position_in_grid]]) {
    if (i >= (DM + 1) * DKD / 2) return;
    uint c = DM * DVD + i / 32 * DK + i % 32;
    float4 w0 = W[c], w1 = W[c + 32];
    float3 s0 = float3(S[c * 3], S[c * 3 + 1], S[c * 3 + 2]), s1 = float3(S[c * 3 + 96], S[c * 3 + 97], S[c * 3 + 98]);
    for (uint t = 0, n = min(p.n, uint(SEQ_MAX)); t < n; t++) {
        ulong x = ulong(t) * p.xs + c;
        float2 xv = float2(X[x], X[x + 32]);
        float2 y = float2(silu1(dot(w0.xyz, s0) + w0.w * xv.x), silu1(dot(w1.xyz, s1) + w1.w * xv.y));
        s0 = float3(s0.yz, xv.x), s1 = float3(s1.yz, xv.y);
        y *= precise::divide(1.0f, precise::sqrt(simd_sum(dot(y, y)) + 1e-6f));
        XO[x] = y.x, XO[x + 32] = y.y;
    }
    SO[c * 3] = s0.x, SO[c * 3 + 1] = s0.y, SO[c * 3 + 2] = s0.z;
    SO[c * 3 + 96] = s1.x, SO[c * 3 + 97] = s1.y, SO[c * 3 + 98] = s1.z;
}

struct GD {
    uint n, ms;
};

#define DP 8
#define DE (DK / DP / 4)

static inline float gdot(thread float4 *s, device const float4 *k) {
    float4 uu = 0;
    for (uint d = 0; d < DE; d++) uu += s[d] * k[d];
    float u = dot(uu, float4(1));
    for (uint b = 1; b < DP; b *= 2) u += simd_shuffle_xor(u, b);
    return u;
}

kernel void gd(device const float *M [[buffer(0)]], device const float *Z [[buffer(1)]], device const float *AB [[buffer(2)]],
               device const float *S [[buffer(3)]], device float *O [[buffer(4)]], device float *SO [[buffer(5)]],
               constant GD &p [[buffer(6)]], uint id [[thread_position_in_grid]]) {
    if (id >= DVD * DP) return;
    uint i = id / DP, h = i / DV, e = id % DP * (DK / DP);
    device const float4 *sp = (device const float4 *)(S + i * DK + e);
    device float4 *so = (device float4 *)(SO + i * DK + e);
    float4 s[DE];
    for (uint d = 0; d < DE; d++) s[d] = sp[d];
    for (uint t = 0, n = min(p.n, uint(SEQ_MAX)); t < n; t++) {
        device const float *m = M + ulong(t) * p.ms, *ab = AB + ulong(t) * DAB;
        device const float4 *k = (device const float4 *)(m + DM * DVD + h / DG * DK + e);
        float decay = ab[h];
        for (uint d = 0; d < DE; d++) s[d] *= decay;
        for (uint j = 0; j < DM; j++, k += DKD / 4) {
            float dl = (m[j * DVD + i] - gdot(s, k)) * ab[(j + 1) * DH + h];
            for (uint d = 0; d < DE; d++) s[d] += k[d] * dl;
        }
        float u = gdot(s, k);
        if (e == 0) O[ulong(t) * DVD + i] = u * precise::divide(1.0f, precise::sqrt(float(DK))) * Z[ulong(t) * DVD + i];
    }
    for (uint d = 0; d < DE; d++) so[d] = s[d];
}

struct SE {
    uint n, dim, op;
};

kernel void se(device float *A [[buffer(0)]], device const float *B [[buffer(1)]], device const float *C [[buffer(2)]],
               device float *E [[buffer(3)]], device const float *V1 [[buffer(4)]], device const float *V2 [[buffer(5)]],
               constant SE &p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    uint d = i % p.dim;
    float b = B[i];
    if (p.op == 0)
        A[i] = E[i] = b + C[i];
    else if (p.op == 1)
        A[i] += b * V1[d];
    else
        A[i] = b + precise::divide(V2[d], 1.0f + precise::exp(-(C[i] + V1[d]))) * (E[i] - b);
}

static inline float4 e4m3(uint u) {
    uint4 b = uint4(u << 20, u << 12, u << 4, u >> 4);
    float4 v = select(as_type<float4>((b & 0x07f00000) + 0x3C000000), float4(b >> 20 & 7) * 0x1p-9f, (b & 0x07800000) == 0);
    return as_type<float4>(as_type<uint4>(v) | (b << 4 & 0x80000000));
}

#define E2(n) (float(0xC8643210u >> ((n) & 7) * 4 & 15) * ((n) & 8 ? -1.0f : 1.0f))
#define E2_1(b) float2(E2(b), E2((b) >> 4))
#define E2_4(b) E2_1(b), E2_1(b + 1), E2_1(b + 2), E2_1(b + 3)
#define E2_16(b) E2_4(b), E2_4(b + 4), E2_4(b + 8), E2_4(b + 12)
#define E2_64(b) E2_16(b), E2_16(b + 16), E2_16(b + 32), E2_16(b + 48)

static constant float2 e2m1_pairs[256] = {E2_64(0), E2_64(64), E2_64(128), E2_64(192)};

static inline float4 e2m1(uint u) { return float4(e2m1_pairs[u & 255], e2m1_pairs[u >> 8 & 255]); }

template <uint F>
static inline void mbq(threadgroup bfloat *wt, threadgroup float *xt, device const uint *W, device const uchar *S, device const float *G,
                       device const float *X, device float *O, constant MB &p, uint2 tg, uint t, uint sg, uint lane) {
    constexpr uint NI = BN / 16;
    uint r0 = tg.x * BM, n0 = tg.y * BN, wr = t / 2, wh = t % 2, xi = t / 4, xq = t % 4;
    ulong row = min(r0 + wr, p.rows - 1);
    device const uint *wp = W + row * (p.ws / (F * 4)) + wh * (4 / F);
    device const uchar *sp = S + row * (p.ws / (32 / F)) + wh * (F - 1);
    device const float4 *xp = (device const float4 *)(X + ulong(min(n0 + xi, p.nb - 1)) * p.xs) + xq * 2;
    threadgroup bfloat *wd = wt + wh * 16 * LD + wr;
    threadgroup float4 *xd = (threadgroup float4 *)(xt + xi * MK + xq * 8);
    uint sn = sg / 2 * (BN / 2), sr = sg % 2 * 32, qd = lane / 4;
    uint fm = (qd & 4) + (lane / 2) % 4, fn = (qd & 2) * 2 + lane % 2 * 2;
    bool live = n0 + sn < p.nb;
    simdgroup_float8x8 pm[NI][4];
    for (uint i = 0; i < NI; i++)
        for (uint j = 0; j < 4; j++) pm[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = 0; g < p.in_dim / 32; g++) {
        float4 w[4];
        if (F == 1) {
            float sc = as_type<float>(uint(sp[g]) << 23);
            for (uint k = 0; k < 4; k++) w[k] = e4m3(wp[g * 8 + k]) * sc;
        } else {
            float sc = e4m3(uint(sp[g * 2])).x;
            uint a = wp[g * 4], b = wp[g * 4 + 1];
            w[0] = e2m1(a) * sc, w[1] = e2m1(a >> 16) * sc, w[2] = e2m1(b) * sc, w[3] = e2m1(b >> 16) * sc;
        }
        for (uint k = 0; k < 4; k++)
            for (uint c = 0; c < 4; c++) wd[(k * 4 + c) * LD] = bfloat(w[k][c]);
        for (uint k = 0; k < 2; k++) xd[k] = xp[g * 8 + k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; live && k < 32; k += 8) {
            simdgroup_bfloat8x8 mw[4];
            for (uint j = 0; j < 4; j++) simdgroup_load(mw[j], wt + k * LD + sr + j * 8, LD);
            for (uint i = 0; i < NI; i++) {
                simdgroup_float8x8 mx;
                te(mx) = *(threadgroup float2 *)(xt + (sn + i * 8 + fm) * MK + k + fn);
                for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(pm[i][j], mx, mw[j], pm[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < NI; i++) {
        uint n = n0 + sn + i * 8 + fm;
        for (uint j = 0; j < 4; j++) {
            uint c = r0 + sr + j * 8 + fn;
            if (n >= p.nb || c >= p.rows) continue;
            device float2 *o = (device float2 *)(O + ulong(n) * p.os + c);
            *o = mb_out(F == 2 ? te(pm[i][j]) * (p.s2 * 0.5f) : te(pm[i][j]), G, o, c, p.flags);
        }
    }
}

#define BP 48

template <uint F>
static inline void mpk(threadgroup bfloat *wt, device const uchar *W, device const uchar *S, device const float *G, device const float *X,
                       device float *O, constant MB &p, uint2 tg, uint t, uint sg, uint lane) {
    constexpr uint NI = BP / 16;
    uint r0 = tg.x * 32, n0 = tg.y * BP + sg * (BP / 2), wr = t / 2, wh = t % 2, qd = lane / 4;
    uint fm = (qd & 4) + (lane / 2) % 4, fn = (qd & 2) * 2 + lane % 2 * 2;
    ulong row = min(r0 + wr, p.rows - 1);
    device const uchar *wp = W + row * (p.ws * 2 >> F) + wh * (32 >> F);
    device const uchar *sp = S + row * (p.ws * F / 32) + wh * (F / 2);
    threadgroup bfloat *wd = wt + wh * 16 * LD + wr;
    bool live = n0 < p.nb;
    device const float *xp[NI];
    simdgroup_float8x8 pm[NI][4];
    for (uint i = 0; i < NI; i++) {
        xp[i] = X + ulong(min(n0 + i * 8 + fm, p.nb - 1)) * p.xs + fn;
        for (uint j = 0; j < 4; j++) pm[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint g = 0; g < p.in_dim / 32; g++) {
        bfloat4 w[4];
        if (F == 0) {
            for (uint k = 0; k < 4; k++) w[k] = as_type<bfloat4>(((device const ushort4 *)wp)[g * 8 + k]);
        } else if (F == 1) {
            float sc = as_type<float>(uint(sp[g]) << 23);
            for (uint k = 0; k < 4; k++) w[k] = bfloat4(e4m3(((device const uint *)wp)[g * 8 + k]) * sc);
        } else {
            float sc = e4m3(uint(sp[g * 2])).x;
            uint a = ((device const uint *)wp)[g * 4], b = ((device const uint *)wp)[g * 4 + 1];
            w[0] = bfloat4(e2m1(a) * sc), w[1] = bfloat4(e2m1(a >> 16) * sc), w[2] = bfloat4(e2m1(b) * sc), w[3] = bfloat4(e2m1(b >> 16) * sc);
        }
        for (uint k = 0; k < 4; k++)
            for (uint c = 0; c < 4; c++) wd[(k * 4 + c) * LD] = w[k][c];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; live && k < 32; k += 8) {
            simdgroup_bfloat8x8 mw[4];
            for (uint j = 0; j < 4; j++)
                reinterpret_cast<thread bfloat2 &>(mw[j].thread_elements()) = *(threadgroup bfloat2 *)(wt + (k + fm) * LD + j * 8 + fn);
            for (uint i = 0; i < NI; i++) {
                simdgroup_float8x8 mx;
                te(mx) = *(device const float2 *)(xp[i] + g * 32 + k);
                for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(pm[i][j], mx, mw[j], pm[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < NI; i++) {
        uint n = n0 + i * 8 + fm;
        for (uint j = 0; j < 4; j++) {
            uint c = r0 + j * 8 + fn;
            if (n >= p.nb || c >= p.rows) continue;
            device float2 *o = (device float2 *)(O + ulong(n) * p.os + c);
            *o = mb_out(F == 2 ? te(pm[i][j]) * (p.s2 * 0.5f) : te(pm[i][j]), G, o, c, p.flags);
        }
    }
}

kernel void mp(device const uchar *W [[buffer(0)]], device const float *G [[buffer(1)]], device const float *X [[buffer(2)]],
               device float *O [[buffer(3)]], constant MB &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
               uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat wt[32 * LD];
    mpk<0>(wt, W, W, G, X, O, p, tg, t, sg, lane);
}

template <uint F>
static inline void mvq(device const uint *W, device const uchar *S, device const float *G, device const float4 *X, device float *O,
                       constant MB &p, uint tg, uint sg, uint lane) {
    uint r0 = (tg * 2 + sg) * 4, n = p.in_dim / 16;
    if (r0 >= p.rows) return;
    device const uint *w[4];
    device const uchar *s[4];
    float acc[4];
    for (uint i = 0; i < 4; i++) {
        ulong r = min(r0 + i, p.rows - 1);
        w[i] = W + r * (p.in_dim / (F * 4));
        s[i] = S + r * (p.in_dim / (32 / F));
        acc[i] = 0;
    }
    for (uint k = lane; k < n; k += 32) {
        float4 x0 = X[k * 4], x1 = X[k * 4 + 1], x2 = X[k * 4 + 2], x3 = X[k * 4 + 3];
        for (uint i = 0; i < 4; i++) {
            if (F == 1) {
                device const uint *q = w[i] + k * 4;
                acc[i] += as_type<float>(uint(s[i][k / 2]) << 23) *
                          (dot(x0, e4m3(q[0])) + dot(x1, e4m3(q[1])) + dot(x2, e4m3(q[2])) + dot(x3, e4m3(q[3])));
            } else {
                uint a = w[i][k * 2], b = w[i][k * 2 + 1];
                float2 d = x0.xy * e2m1_pairs[a & 255] + x0.zw * e2m1_pairs[a >> 8 & 255] + x1.xy * e2m1_pairs[a >> 16 & 255] +
                           x1.zw * e2m1_pairs[a >> 24] + x2.xy * e2m1_pairs[b & 255] + x2.zw * e2m1_pairs[b >> 8 & 255] +
                           x3.xy * e2m1_pairs[b >> 16 & 255] + x3.zw * e2m1_pairs[b >> 24];
                acc[i] += e4m3(uint(s[i][k])).x * (d.x + d.y);
            }
        }
    }
    for (uint i = 0; i < 4; i++) {
        float v = simd_sum(acc[i]);
        if (lane != i || r0 + i >= p.rows) continue;
        if (F == 2) v *= p.s2 * 0.5f;
        if (p.flags & 2) v = max(v, 0.0f) * max(v, 0.0f);
        if (p.flags & 1) v *= G[r0 + i];
        O[r0 + i] = p.flags & 4 ? O[r0 + i] + v : v;
    }
}

#define QUANT(F, MBQ, MVQ, MPQ) \
    kernel void MBQ(device const uint *W [[buffer(0)]], device const uchar *S [[buffer(1)]], device const float *G [[buffer(2)]], \
                    device const float *X [[buffer(3)]], device float *O [[buffer(4)]], constant MB &p [[buffer(5)]], \
                    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], \
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
        threadgroup bfloat wt[32 * LD]; \
        threadgroup float xt[BN * MK]; \
        mbq<F>(wt, xt, W, S, G, X, O, p, tg, t, sg, lane); \
    } \
    kernel void MVQ(device const uint *W [[buffer(0)]], device const uchar *S [[buffer(1)]], device const float *G [[buffer(2)]], \
                    device const float4 *X [[buffer(3)]], device float *O [[buffer(4)]], constant MB &p [[buffer(5)]], \
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                    uint lane [[thread_index_in_simdgroup]]) { \
        mvq<F>(W, S, G, X, O, p, tg, sg, lane); \
    } \
    kernel void MPQ(device const uchar *W [[buffer(0)]], device const uchar *S [[buffer(1)]], device const float *G [[buffer(2)]], \
                    device const float *X [[buffer(3)]], device float *O [[buffer(4)]], constant MB &p [[buffer(5)]], \
                    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], \
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
        threadgroup bfloat wt[32 * LD]; \
        mpk<F>(wt, W, S, G, X, O, p, tg, t, sg, lane); \
    }

QUANT(1, mb8, mv8, mp8)
QUANT(2, mb4, mv4, mp4)
