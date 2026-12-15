#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void exp_f32(float *x, long n);
void silu_mul_f32(float *a, const float *b, long n);
void rmsnorm_f32(float *out, const float *x, const float *w, long n, float eps);
void vec_add_f32(float *a, const float *b, long n);
void saxpy_f32(float *y, const float *x, long n, float a);
void sigmoid_f32(float *x, long n);
void rope_half_f32(float *x, const float *cos, const float *sin, long half);
void topk_route(const float *scores, int *idx, float *weights, long n, long k);
void attn_block(const float *q, const uint16_t *k, const uint16_t *v, long n, float *part);
void attn_merge(const float *parts, long nb, const float *sinks, float *out, long heads);
int sample_token(const float *logits, long n, float temp, float top_p, long top_k, uint64_t *rng);
void apply_penalties(float *logits, const uint16_t *counts, long n, float presence, float frequency);
void apply_mask(float *logits, const uint8_t *bits, long n);
float top_logprobs(const float *logits, long n, long k, int *ids, float *logprobs);

static uint64_t seed = 0x9E3779B97F4A7C15ULL;
static int failed;
static int bad;

static double rnd(double lo, double hi) {
    seed ^= seed >> 12;
    seed ^= seed << 25;
    seed ^= seed >> 27;
    return lo + (hi - lo) * ((seed * 0x2545F4914F6CDD1DULL) >> 11) * 0x1.0p-53;
}

static void fill(float *x, long n, double lo, double hi) {
    for (long i = 0; i < n; i++) x[i] = (float)rnd(lo, hi);
}

static void near(double got, double want, double floor) {
    if (!(fabs(got - want) <= 1e-5 * fmax(fabs(want), floor))) {
        if (bad < 5) fprintf(stderr, "  got %.9g want %.9g\n", got, want);
        bad++;
    }
}

static void same(long got, long want) {
    if (got != want) {
        if (bad < 5) fprintf(stderr, "  got %ld want %ld\n", got, want);
        bad++;
    }
}

static void report(const char *name) {
    if (bad) {
        printf("FAIL %s (%d)\n", name, bad);
        failed = 1;
    } else {
        printf("ok %s\n", name);
    }
    bad = 0;
}

static uint16_t to_f16(float f) {
    _Float16 h = (_Float16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static double from_f16(uint16_t u) {
    _Float16 h;
    memcpy(&h, &u, 2);
    return (double)h;
}

static void ref_topk(const float *x, long n, long k, int skip_ninf, int *ids) {
    char *used = calloc(n, 1);
    for (long j = 0; j < k; j++) {
        long best = -1;
        for (long t = 0; t < n; t++) {
            if (used[t] || (skip_ninf && x[t] == -INFINITY)) continue;
            if (best < 0 || x[t] > x[best]) best = t;
        }
        ids[j] = (int)best;
        if (best >= 0) used[best] = 1;
    }
    free(used);
}

static void test_elementwise(void) {
    enum { N = 1003, M = 2048 };
    float x[M], y[M], w[M], o[M];

    fill(x, N, -20, 20);
    memcpy(y, x, sizeof x);
    exp_f32(y, N);
    for (int i = 0; i < N; i++) near(y[i], exp((double)x[i]), 0);
    report("exp_f32");

    fill(x, 1024, -10, 10);
    fill(w, 1024, -2, 2);
    memcpy(y, x, sizeof x);
    silu_mul_f32(y, w, 1024);
    for (int i = 0; i < 1024; i++) near(y[i], (double)x[i] / (1 + exp(-(double)x[i])) * w[i], 1);
    report("silu_mul_f32");

    fill(x, M, -3, 3);
    fill(w, M, 0.5, 1.5);
    rmsnorm_f32(o, x, w, M, 1e-6f);
    double ss = 0;
    for (int i = 0; i < M; i++) ss += (double)x[i] * x[i];
    double r = 1 / sqrt(ss / M + 1e-6);
    for (int i = 0; i < M; i++) near(o[i], x[i] * r * w[i], 1);
    report("rmsnorm_f32");

    fill(x, M, -3, 3);
    fill(w, M, -3, 3);
    memcpy(y, x, sizeof x);
    vec_add_f32(y, w, M);
    for (int i = 0; i < M; i++) near(y[i], (double)x[i] + w[i], 1);
    report("vec_add_f32");

    fill(x, 512, -1, 1);
    fill(w, 512, -1, 1);
    memcpy(y, x, sizeof x);
    saxpy_f32(y, w, 512, 0.75f);
    for (int i = 0; i < 512; i++) near(y[i], x[i] + 0.75 * w[i], 1);
    report("saxpy_f32");

    fill(x, N, -10, 10);
    memcpy(y, x, sizeof x);
    sigmoid_f32(y, N);
    for (int i = 0; i < N; i++) near(y[i], 1 / (1 + exp(-(double)x[i])), 0);
    report("sigmoid_f32");

    float c[64], s[64];
    for (int i = 0; i < 64; i++) {
        double a = rnd(-10, 10);
        c[i] = (float)cos(a);
        s[i] = (float)sin(a);
    }
    fill(x, 128, -2, 2);
    memcpy(y, x, sizeof x);
    rope_half_f32(y, c, s, 64);
    for (int i = 0; i < 64; i++) {
        near(y[i], (double)x[i] * c[i] - (double)x[i + 64] * s[i], 1);
        near(y[i + 64], (double)x[i] * s[i] + (double)x[i + 64] * c[i], 1);
    }
    report("rope_half_f32");
}

static void test_topk_route(void) {
    float sc[256], wt[6];
    int idx[6], ref[6];
    for (int round = 0; round < 50; round++) {
        fill(sc, 256, 0, 1);
        if (round & 1) {
            sc[200] = sc[100] = sc[7] = 0.999f;
            sc[3] = sc[250] = 0.998f;
        }
        topk_route(sc, idx, wt, 256, 6);
        ref_topk(sc, 256, 6, 0, ref);
        for (int i = 1; i < 6; i++)
            for (int j = i; j > 0 && ref[j - 1] > ref[j]; j--) {
                int t = ref[j];
                ref[j] = ref[j - 1];
                ref[j - 1] = t;
            }
        double sum = 0;
        for (int i = 0; i < 6; i++) sum += sc[ref[i]];
        for (int i = 0; i < 6; i++) {
            same(idx[i], ref[i]);
            near(wt[i], sc[ref[i]] / sum, 1e-3);
        }
    }
    report("topk_route");
}

static void test_attn(void) {
    enum { G = 8, D = 128, PART = 16 + G * D };
    long ns[3] = {1, 513, 5000}, nbs[2] = {1, 7};
    for (int c = 0; c < 3; c++) {
        long n = ns[c];
        float q[G * D], sinks[G], out[G * D], out7[G * D];
        uint16_t *k = malloc(n * D * 2), *v = malloc(n * D * 2);
        float *parts = malloc(7 * PART * sizeof(float));
        double *p = malloc(n * sizeof(double));
        fill(q, G * D, -1, 1);
        fill(sinks, G, -2, 2);
        for (long i = 0; i < n * D; i++) {
            k[i] = to_f16((float)rnd(-1, 1));
            v[i] = to_f16((float)rnd(-1, 1));
        }
        for (int s = 0; s < 2; s++) {
            long nb = nbs[s];
            for (long b = 0; b < nb; b++) {
                long lo = b * n / nb, hi = (b + 1) * n / nb;
                attn_block(q, k + lo * D, v + lo * D, hi - lo, parts + b * PART);
            }
            attn_merge(parts, nb, sinks, out, G);
            memset(out7, 0xff, sizeof out7);
            attn_merge(parts, nb, sinks, out7, G - 1);
            same(memcmp(out7, out, (G - 1) * D * 4), 0);
            same(out7[(G - 1) * D] != out7[(G - 1) * D], 1);
            for (int h = 0; h < G; h++) {
                double m = sinks[h];
                for (long j = 0; j < n; j++) {
                    double t = 0;
                    for (int i = 0; i < D; i++) t += (double)q[h * D + i] * from_f16(k[j * D + i]);
                    p[j] = t;
                    m = fmax(m, t);
                }
                double z = exp(sinks[h] - m);
                for (long j = 0; j < n; j++) z += (p[j] = exp(p[j] - m));
                for (int i = 0; i < D; i++) {
                    double o = 0;
                    for (long j = 0; j < n; j++) o += p[j] / z * from_f16(v[j * D + i]);
                    near(out[h * D + i], o, 0.1);
                }
            }
        }
        free(k);
        free(v);
        free(parts);
        free(p);
    }
    report("attn_block");
}

static void test_sample(void) {
    enum { N = 1000 };
    float lg[N], keep[N];
    uint64_t rng = 42;

    fill(lg, N, -5, 5);
    lg[300] = lg[700] = 9;
    same(sample_token(lg, N, 0, 0.9f, 20, &rng), 300);
    same(sample_token(lg, N, -1, 0.9f, 20, &rng), 300);
    for (int i = 0; i < 100; i++) same(sample_token(lg, N, 1, 1, 1, &rng), 300);
    lg[700] = INFINITY, same(sample_token(lg, N, 1e-40f, 0.9f, 20, &rng), 700);

    uint8_t bits[(N + 7) / 8] = {0};
    for (int i = 0; i < 10; i++) {
        int t = (int)rnd(0, N);
        bits[t / 8] |= 1 << (t % 8);
    }
    fill(lg, N, -5, 5);
    apply_mask(lg, bits, N);
    memcpy(keep, lg, sizeof lg);
    for (int i = 0; i < 10000; i++) {
        int t = sample_token(lg, N, 1.5f, 1, 0, &rng);
        if (t < 0 || t >= N || !(bits[t / 8] >> (t % 8) & 1)) bad++;
    }
    if (memcmp(keep, lg, sizeof lg)) bad++;

    float five[5] = {1.0f, 2.0f, 0.5f, 1.5f, -1.0f};
    float temp = 0.8f, top_p = 0.9f;
    double pr[5], z = 0, want[5] = {0};
    int ord[5];
    for (int i = 0; i < 5; i++) z += (pr[i] = exp(five[i] / temp));
    ref_topk(five, 5, 4, 1, ord);
    double cum = 0;
    int kept = 0;
    while (kept < 4 && cum < top_p) cum += pr[ord[kept++]] / z;
    for (int i = 0; i < kept; i++) want[ord[i]] = pr[ord[i]] / z / cum;
    long hits[5] = {0};
    for (int i = 0; i < 200000; i++) hits[sample_token(five, 5, temp, top_p, 4, &rng)]++;
    for (int i = 0; i < 5; i++)
        if (fabs(hits[i] / 200000.0 - want[i]) > 0.01) bad++;
    if (kept != 3 || hits[2] || hits[4]) bad++;
    report("sample_token");
}

static long ref_argmax(const float *x, long n) {
    long b = 0;
    for (long i = 1; i < n; i++)
        if (x[i] > x[b]) b = i;
    return b;
}

static void test_argmax(void) {
    enum { N = 150144 };
    static float x[N];
    uint64_t rng = 1;
    long lens[] = {1, 2, 15, 16, 17, 31, 33, 63, 64, 65, 100, 1003, N - 5, N};

    for (int l = 0; l < (int)(sizeof lens / sizeof *lens); l++) {
        long n = lens[l];
        long tail = n - 1 - (n % 16 ? 0 : 3);
        long pos[] = {0, n - 1, tail, n / 2};
        fill(x, n, -5, 5);
        same(sample_token(x, n, 0, 1, 0, &rng), ref_argmax(x, n));
        for (int p = 0; p < 4; p++) {
            fill(x, n, -5, 5);
            x[pos[p]] = 9;
            same(sample_token(x, n, 0, 1, 0, &rng), pos[p]);
        }
        for (int t = 0; t < 4; t++) {
            for (long i = 0; i < n; i++) x[i] = (float)(int)rnd(0, 4);
            same(sample_token(x, n, 0, 1, 0, &rng), ref_argmax(x, n));
        }
        fill(x, n, -5, 5);
        x[n - 1] = x[tail] = x[n / 2] = 9;
        same(sample_token(x, n, 0, 1, 0, &rng), ref_argmax(x, n));
        for (long i = 0; i < n; i++) x[i] = rnd(0, 1) < 0.5 ? 0.0f : -0.0f;
        same(sample_token(x, n, 0, 1, 0, &rng), 0);
        for (long i = 0; i < n; i++) x[i] = -INFINITY;
        same(sample_token(x, n, 0, 1, 0, &rng), 0);
        fill(x, n, -5, 5);
        for (long i = 0; i < n; i += 3) x[i] = NAN;
        same(sample_token(x, n, 0, 1, 0, &rng), ref_argmax(x, n));
        x[0] = 1;
        same(sample_token(x, n, 0, 1, 0, &rng), ref_argmax(x, n));
    }
    report("sample_token argmax");
}

static void test_logit_ops(void) {
    enum { N = 1003 };
    float lg[N], x[N], lp[20];
    uint16_t cnt[N];
    uint8_t bits[(N + 7) / 8];
    int ids[20], ref[20];

    fill(x, N, -5, 5);
    for (int i = 0; i < N; i++) cnt[i] = (uint16_t)rnd(0, 4);
    memcpy(lg, x, sizeof x);
    apply_penalties(lg, cnt, N, 0.7f, 0.3f);
    for (int i = 0; i < N; i++) near(lg[i], x[i] - (0.7 * (cnt[i] > 0) + 0.3 * cnt[i]), 1);
    report("apply_penalties");

    for (int i = 0; i < (N + 7) / 8; i++) bits[i] = (uint8_t)rnd(0, 256);
    memcpy(lg, x, sizeof x);
    apply_mask(lg, bits, N);
    for (int i = 0; i < N; i++) {
        float want = (bits[i / 8] >> (i % 8) & 1) ? x[i] : -INFINITY;
        if (memcmp(&lg[i], &want, 4)) bad++;
    }
    report("apply_mask");

    double z = 0;
    for (int i = 0; i < N; i++) z += exp((double)lg[i]);
    double lse = log(z);
    near(top_logprobs(lg, N, 20, ids, lp), lse, 1);
    ref_topk(lg, N, 20, 0, ref);
    for (int i = 0; i < 20; i++) {
        same(ids[i], ref[i]);
        near(lp[i], lg[ref[i]] - lse, 1);
    }
    near(top_logprobs(lg, N, 0, ids, lp), lse, 1);

    float few[10];
    for (int i = 0; i < 10; i++) few[i] = -INFINITY;
    few[2] = 1.0f;
    few[5] = 3.0f;
    few[8] = 1.0f;
    lse = log(exp(1.0) * 2 + exp(3.0));
    near(top_logprobs(few, 10, 5, ids, lp), lse, 1);
    int want_ids[5] = {5, 2, 8, 0, 1};
    for (int i = 0; i < 5; i++) same(ids[i], want_ids[i]);
    near(lp[0], 3 - lse, 1);
    near(lp[1], 1 - lse, 1);
    if (lp[3] != -INFINITY || lp[4] != -INFINITY) bad++;
    report("top_logprobs");
}

int main(void) {
    test_elementwise();
    test_topk_route();
    test_attn();
    test_sample();
    test_argmax();
    test_logit_ops();
    return failed;
}
