#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/defs.h"

extern unsigned char g_ctx[];
int model_load(const char *dir, long ctx_tokens, long threads);
void matmul4_prep(const float *x, long in_dim, void *prep);
void matmul4_rows(const uint8_t *w, const uint16_t *scales, const uint16_t *biases, const void *prep, float *out, long row0, long row1, long in_dim);
int gpu_init(void *const *bases, const long *lens, long n, const void *cache_lo, const void *cache_hi);
void *gpu_alloc(long bytes);
void gpu_begin(void);
void gpu_matmul4(const uint8_t *w, const uint16_t *scales, const uint16_t *biases, const float *x, long x_stride, float *out, long out_stride, long rows, long in_dim, long nbatch);
void gpu_commit_wait(void);
void gpu_commit(void);
void gpu_wait(void);
int pool_init(long threads);
void pool_run(void (*fn)(void *, long, long), void *arg, long total, long chunk);
void gpu_router(const uint16_t *w, const float *x, float *out, long n, long rows, long in_dim);
void dot_bf16_rows(const uint16_t *w, const float *x, float *out, long rows, long in_dim);
void gpu_attn(const float *q, const _Float16 *kb, const _Float16 *vb, const _Float16 *kc, const _Float16 *vc, float *out, const void *args, long kv_heads);

#define NB 256
#define PAD 64

typedef struct {
    const char *name;
    const uint8_t *w;
    const uint16_t *s, *b;
    long rows, in_dim, xs, os;
    float *x, *out;
    double *cpu, *exact;
} mat;

static int fails;

static const void *ctxp(long off) {
    const void *p;
    memcpy(&p, g_ctx + off, sizeof p);
    return p;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static double frand(void) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (double)(rng >> 11) / (1ull << 52) - 1.0;
}

static double bf(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static const char *pass(int ok) {
    fails += !ok;
    return ok ? "ok" : "FAIL";
}

static double maxrel(const float *a, long as, const double *r, long rows, long nb, double k) {
    double d = 0, m = 0;
    for (long n = 0; n < nb; n++)
        for (long i = 0; i < rows; i++) {
            double e = fabs(a[n * as + i] - k * r[n * rows + i]);
            if (!(e <= d)) d = e;
            m = fmax(m, fabs(k * r[n * rows + i]));
        }
    return d / m;
}

static mat setup(const char *name, long layer, long wo, long so, long bo, long rows, long in_dim) {
    const uint8_t *lr = g_ctx + CTX_LAYERS + layer * LR_SIZE;
    mat m = {name, ctxp(lr - g_ctx + wo), ctxp(lr - g_ctx + so), ctxp(lr - g_ctx + bo), rows, in_dim, in_dim + PAD, rows + PAD, 0, 0, 0, 0};
    m.x = gpu_alloc(NB * m.xs * 4);
    m.out = gpu_alloc(2 * NB * m.os * 4);
    m.cpu = malloc(NB * rows * 8);
    m.exact = malloc(NB * rows * 8);
    double *xd = malloc(NB * in_dim * 8), *wd = malloc(in_dim * 8);
    float *c = malloc(rows * 4);
    uint8_t *prep = aligned_alloc(64, PREP_SIZE);
    for (long n = 0; n < NB; n++) {
        for (long i = 0; i < in_dim; i++) m.x[n * m.xs + i] = (float)frand(), xd[n * in_dim + i] = m.x[n * m.xs + i];
        matmul4_prep(m.x + n * m.xs, in_dim, prep);
        matmul4_rows(m.w, m.s, m.b, prep, c, 0, rows, in_dim);
        for (long r = 0; r < rows; r++) m.cpu[n * rows + r] = c[r];
    }
    long G = in_dim / GROUP;
    for (long r = 0; r < rows; r++) {
        for (long i = 0; i < in_dim; i++)
            wd[i] = ((m.w[r * in_dim / 2 + i / 2] >> (4 * (i & 1))) & 15) * bf(m.s[r * G + i / GROUP]) + bf(m.b[r * G + i / GROUP]);
        for (long n = 0; n < NB; n++) {
            double acc = 0;
            for (long i = 0; i < in_dim; i++) acc += wd[i] * xd[n * in_dim + i];
            m.exact[n * rows + r] = acc;
        }
    }
    free(xd), free(wd), free(c), free(prep);
    return m;
}

static double run(const mat *m, long nb) {
    double t0 = now();
    gpu_begin();
    gpu_matmul4(m->w, m->s, m->b, m->x, m->xs, m->out, m->os, m->rows, m->in_dim, nb);
    gpu_commit_wait();
    return now() - t0;
}

static void bench(const mat *m) {
    static const long nbs[] = {1, 2, 7, 8, 9, 31, 32, 64, 256};
    for (int k = 0; k < 9; k++) {
        long nb = nbs[k];
        memset(m->out, 0xff, NB * m->os * 4);
        for (int i = 0; i < 10; i++) run(m, nb);
        double t = 1e9;
        for (int i = 0; i < 5; i++) t = fmin(t, run(m, nb));
        double ec = maxrel(m->out, m->os, m->cpu, m->rows, nb, 1), ee = maxrel(m->out, m->os, m->exact, m->rows, nb, 1);
        printf("%s %s nbatch %ld: %.3f ns/(row x input), max|d|/max|ref| vs cpu %.2e vs exact %.2e\n", pass(ec < 1e-3 && ee < 1e-4), m->name, nb, t * 1e9 / (m->rows * nb), ec, ee);
    }
}

static void overflow(const mat *m, long nb, double k) {
    float *x = malloc(NB * m->xs * 4);
    memcpy(x, m->x, NB * m->xs * 4);
    for (long i = 0; i < NB * m->xs; i++) m->x[i] *= k;
    memset(m->out, 0xff, NB * m->os * 4);
    run(m, nb);
    memcpy(m->x, x, NB * m->xs * 4);
    free(x);
    double ee = maxrel(m->out, m->os, m->exact, m->rows, nb, k);
    printf("%s %s nbatch %ld inputs x%g: vs exact %.2e\n", pass(ee < 1e-4), m->name, nb, k, ee);
}

static void attn_case(long n, long L, long win) {
    struct {
        uint32_t n, L, win, ks, cs, hg, pad[2];
        float sink[64];
    } a = {n, L, win, n * HEAD_DIM, (L + 1) * HEAD_DIM, ATTN_GROUP_HEADS, {0}, {0}};
    _Static_assert(sizeof a == ATTN_ARGS, "attn args");
    long kvn = N_KV_HEADS * (a.ks + a.cs);
    float *q = gpu_alloc(2 * n * Q_DIM * 4 + 2 * kvn * 2), *out = q + n * Q_DIM;
    _Float16 *kb = (_Float16 *)(out + n * Q_DIM), *vb = kb + N_KV_HEADS * a.ks, *kc = vb + N_KV_HEADS * a.ks, *vc = kc + N_KV_HEADS * a.cs;
    double *ref = malloc(n * Q_DIM * 8), *s = malloc((L + n) * 8);
    for (long i = 0; i < n * Q_DIM; i++) q[i] = (float)(0.5 * frand());
    for (long i = 0; i < kvn; i++) kb[i] = (_Float16)frand(), vb[i] = (_Float16)frand();
    for (long h = 0; h < N_HEADS; h++) a.sink[h] = (float)(3 * frand());
    for (long t = 0; t < n; t++)
        for (long h = 0; h < N_HEADS; h++) {
            long g = h / 8, hi = L + t, lo = win && hi > win ? hi - win : 0;
            const float *qh = q + t * Q_DIM + h * HEAD_DIM;
            double m = a.sink[h], den = 0;
            for (long j = lo; j <= hi; j++) {
                const _Float16 *k = j < L ? kc + g * a.cs + j * HEAD_DIM : kb + g * a.ks + (j - L) * HEAD_DIM;
                s[j] = 0;
                for (long d = 0; d < HEAD_DIM; d++) s[j] += (double)qh[d] * k[d];
                m = fmax(m, s[j]);
            }
            double *o = ref + t * Q_DIM + h * HEAD_DIM;
            for (long d = 0; d < HEAD_DIM; d++) o[d] = 0;
            for (long j = lo; j <= hi; j++) {
                const _Float16 *v = j < L ? vc + g * a.cs + j * HEAD_DIM : vb + g * a.ks + (j - L) * HEAD_DIM;
                double p = exp(s[j] - m);
                den += p;
                for (long d = 0; d < HEAD_DIM; d++) o[d] += p * v[d];
            }
            den += exp(a.sink[h] - m);
            for (long d = 0; d < HEAD_DIM; d++) o[d] /= den;
        }
    memset(out, 0xff, n * Q_DIM * 4);
    double t0 = now();
    gpu_begin();
    gpu_attn(q, kb, vb, kc, vc, out, &a, N_KV_HEADS);
    gpu_commit_wait();
    double t = now() - t0, e = maxrel(out, Q_DIM, ref, Q_DIM, n, 1);
    printf("%s attention n %ld prefix %ld window %ld, %.2f ms: vs exact %.2e\n", pass(e < 1e-4), n, L, win, t * 1e3, e);
    free(ref), free(s);
}

static void router_case(long layer, long n) {
    const uint16_t *w = ctxp(CTX_LAYERS + layer * LR_SIZE + LR_ROUTER);
    float *x = gpu_alloc(n * (DIM + N_EXPERTS) * 4), *out = x + n * DIM, *c = malloc(N_EXPERTS * 4);
    double *ref = malloc(n * N_EXPERTS * 8), *cpu = malloc(n * N_EXPERTS * 8);
    for (long i = 0; i < n * DIM; i++) x[i] = (float)(4 * frand());
    for (long t = 0; t < n; t++) {
        dot_bf16_rows(w, x + t * DIM, c, N_EXPERTS, DIM);
        for (long r = 0; r < N_EXPERTS; r++) {
            double acc = 0;
            for (long i = 0; i < DIM; i++) acc += bf(w[r * DIM + i]) * x[t * DIM + i];
            ref[t * N_EXPERTS + r] = acc, cpu[t * N_EXPERTS + r] = c[r];
        }
    }
    memset(out, 0xff, n * N_EXPERTS * 4);
    double t0 = now();
    gpu_begin();
    gpu_router(w, x, out, n, N_EXPERTS, DIM);
    gpu_commit_wait();
    double t = now() - t0, e = maxrel(out, N_EXPERTS, ref, N_EXPERTS, n, 1), ec = maxrel(out, N_EXPERTS, cpu, N_EXPERTS, n, 1);
    printf("%s L%ld router n %ld, %.2f ms: max|d|/max|ref| vs exact %.2e vs cpu %.2e\n", pass(e < 1e-5), layer, n, t * 1e3, e, ec);
    free(c), free(ref), free(cpu);
}

static void three(const mat *q, const mat *d) {
    long n3 = 64;
    memset(q->out, 0xff, 2 * NB * q->os * 4);
    memset(d->out, 0xff, NB * d->os * 4);
    double t0 = now();
    gpu_begin();
    gpu_matmul4(q->w, q->s, q->b, q->x, q->xs, q->out, q->os, q->rows, q->in_dim, NB);
    gpu_matmul4(d->w, d->s, d->b, d->x, d->xs, d->out, d->os, d->rows, d->in_dim, NB);
    gpu_matmul4(q->w, q->s, q->b, q->x + n3 * q->xs, q->xs, q->out + NB * q->os, q->os, q->rows, q->in_dim, 8);
    gpu_commit_wait();
    double t = now() - t0;
    double e1 = maxrel(q->out, q->os, q->exact, q->rows, NB, 1), e2 = maxrel(d->out, d->os, d->exact, d->rows, NB, 1);
    double e3 = maxrel(q->out + NB * q->os, q->os, q->exact + n3 * q->rows, q->rows, 8, 1);
    printf("%s three products in one command buffer (q_proj x256, down_proj x256, q_proj x8), %.2f ms: vs exact %.2e %.2e %.2e\n",
           pass(e1 < 1e-4 && e2 < 1e-4 && e3 < 1e-4), t * 1e3, e1, e2, e3);
}

typedef struct {
    const uint8_t *w;
    const uint16_t *s, *b;
    long rows, in_dim;
} prod;

static float *dx, *dout, *hout;
static uint8_t *hprep;
static prod hp;
static long nd, nall;
static volatile float sink;

static int dcmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double med(double *t, int n) {
    qsort(t, n, sizeof *t, dcmp);
    return t[n / 2];
}

static prod lp(long layer, long wo, long rows, long in_dim, long e) {
    long o = CTX_LAYERS + layer * LR_SIZE + wo, ws = e * rows * in_dim / 2, ss = e * rows * (in_dim / GROUP) * 2;
    prod p = {(const uint8_t *)ctxp(o) + ws, (const void *)((const uint8_t *)ctxp(o + 8) + ss), (const void *)((const uint8_t *)ctxp(o + 16) + ss), rows, in_dim};
    return p;
}

static double gbytes(prod p) {
    return p.rows * p.in_dim * 0.625e-9;
}

static void put(prod p) {
    gpu_matmul4(p.w, p.s, p.b, dx, p.in_dim, dout, p.rows, p.rows, p.in_dim, 1);
    nd++, nall++;
}

static void m1(const char *name, prod p) {
    double t[200];
    for (int i = 0; i < 200; i++) {
        double t0 = now();
        gpu_begin();
        put(p);
        gpu_commit_wait();
        sink = dout[0];
        t[i] = now() - t0;
    }
    double m = med(t, 200);
    printf("M1 %s one mv round trip: median %.1f us, min %.1f us\n", name, m * 1e6, t[0] * 1e6);
}

static void m2(const char *name, long layer, long wo, long rows, long in_dim, long experts) {
    static const int ns[] = {1, 8, 64, 400};
    double tot[4];
    for (int k = 0; k < 4; k++) {
        double t[20], e[20];
        for (int r = 0; r < 20; r++) {
            double t0 = now();
            gpu_begin();
            for (int i = 0; i < ns[k]; i++) put(lp(layer, wo, rows, in_dim, i % experts));
            e[r] = now() - t0;
            gpu_commit_wait();
            t[r] = now() - t0;
        }
        tot[k] = med(t, 20);
        printf("M2 %s N %d: total %.1f us, encode %.1f us\n", name, ns[k], tot[k] * 1e6, med(e, 20) * 1e6);
    }
    printf("M2 %s slope %.2f us/dispatch (N 1..400), %.2f (N 64..400)\n", name, (tot[3] - tot[0]) * 1e6 / 399, (tot[3] - tot[2]) * 1e6 / 336);
}

static double m3(void) {
    double t[20], u[20], g = 0;
    for (int r = 0; r < 20; r++) {
        double t0 = now();
        gpu_begin();
        put(hp);
        gpu_commit_wait();
        t[r] = now() - t0;
        t0 = now();
        gpu_begin();
        for (long l = 0; l < 16; l++) put(lp(l, LR_Q_W, Q_DIM, DIM, 0));
        gpu_commit_wait();
        u[r] = now() - t0;
    }
    for (long l = 0; l < 16; l++) g += gbytes(lp(l, LR_Q_W, Q_DIM, DIM, 0));
    double m = med(t, 20), mu = med(u, 20);
    printf("M3 lm_head one mv %.1f MB: median %.3f ms %.0f GB/s, min %.3f ms %.0f GB/s\n", gbytes(hp) * 1e3, m * 1e3, gbytes(hp) / m, t[0] * 1e3, gbytes(hp) / t[0]);
    printf("M3 16 q_proj chained %.1f MB: median %.3f ms %.0f GB/s, min %.3f ms %.0f GB/s\n", g * 1e3, mu * 1e3, g / mu, u[0] * 1e3, g / u[0]);
    return m;
}

static void stage(int sync) {
    if (sync) gpu_commit_wait(), gpu_begin(), nd = 0;
}

static double token(int sync, double *gb) {
    double t0 = now();
    *gb = 0;
    nd = nall = 0;
    gpu_begin();
    for (long l = 0; l < N_LAYERS; l++) {
        if (nd > 512 - 26) gpu_commit_wait(), gpu_begin(), nd = 0;
        prod q = lp(l, LR_Q_W, Q_DIM, DIM, 0), k = lp(l, LR_K_W, KV_DIM, DIM, 0), v = lp(l, LR_V_W, KV_DIM, DIM, 0), o = lp(l, LR_O_W, DIM, Q_DIM, 0);
        put(q), put(k), put(v);
        stage(sync);
        put(o);
        stage(sync);
        *gb += gbytes(q) + gbytes(k) + gbytes(v) + gbytes(o);
        if (l >= N_DENSE_LAYERS) {
            gpu_router(ctxp(CTX_LAYERS + l * LR_SIZE + LR_ROUTER), dx, dout, 1, N_EXPERTS, DIM);
            nd++, nall++;
            *gb += N_EXPERTS * DIM * 2e-9;
            stage(sync);
            prod sg = lp(l, LR_SH_GATE_W, SHARED_DIM, DIM, 0), su = lp(l, LR_SH_UP_W, SHARED_DIM, DIM, 0), sd = lp(l, LR_SH_DOWN_W, DIM, SHARED_DIM, 0);
            for (long j = 0; j < TOP_EXPERTS; j++) put(lp(l, LR_GATE_W, EXPERT_DIM, DIM, (l * 7 + j * 37) % N_EXPERTS)), put(lp(l, LR_UP_W, EXPERT_DIM, DIM, (l * 7 + j * 37) % N_EXPERTS));
            put(sg), put(su);
            stage(sync);
            for (long j = 0; j < TOP_EXPERTS; j++) put(lp(l, LR_DOWN_W, DIM, EXPERT_DIM, (l * 7 + j * 37) % N_EXPERTS));
            put(sd);
            *gb += TOP_EXPERTS * 3 * gbytes(lp(l, LR_GATE_W, EXPERT_DIM, DIM, 0)) + gbytes(sg) + gbytes(su) + gbytes(sd);
        } else {
            prod g = lp(l, LR_GATE_W, MLP_DIM, DIM, 0), u = lp(l, LR_UP_W, MLP_DIM, DIM, 0), d = lp(l, LR_DOWN_W, DIM, MLP_DIM, 0);
            put(g), put(u);
            stage(sync);
            put(d);
            *gb += gbytes(g) + gbytes(u) + gbytes(d);
        }
        stage(sync);
    }
    put(hp);
    *gb += gbytes(hp);
    gpu_commit_wait();
    sink = dout[0];
    return now() - t0;
}

static void m4(void) {
    for (int sync = 0; sync < 2; sync++) {
        double t[20], gb;
        token(sync, &gb);
        for (int r = 0; r < 20; r++) t[r] = token(sync, &gb);
        double m = med(t, 20);
        printf("M4 simulated token %s, %ld dispatches, %.0f MB: median %.3f ms, min %.3f ms, %.0f GB/s\n", sync ? "commit+wait per dependent stage" : "max 512 dispatches per buffer", nall, gb * 1e3, m * 1e3, t[0] * 1e3, gb / m);
    }
}

static void head_rows(void *a, long r0, long r1) {
    (void)a;
    matmul4_rows(hp.w, hp.s, hp.b, hprep, hout, r0, r1, DIM);
}

static double cpu_head(int k) {
    double t0 = now();
    for (int i = 0; i < k; i++) pool_run(head_rows, 0, VOCAB, 8);
    return now() - t0;
}

static void m5(double tg) {
    double tc[20], a[20], w[20], g = gbytes(hp);
    for (int r = 0; r < 20; r++) tc[r] = cpu_head(1);
    double c1 = med(tc, 20);
    int kc = 4, kg = (int)fmin(16, fmax(1, round(kc * c1 / tg)));
    for (int r = 0; r < 20; r++) {
        gpu_begin();
        for (int i = 0; i < kg; i++) put(hp);
        double t0 = now();
        gpu_commit();
        a[r] = cpu_head(kc);
        gpu_wait();
        w[r] = now() - t0;
    }
    double ma = med(a, 20), mw = med(w, 20);
    printf("M5 alone: cpu lm_head %.3f ms %.0f GB/s, gpu lm_head %.3f ms %.0f GB/s\n", c1 * 1e3, g / c1, tg * 1e3, g / tg);
    printf("M5 concurrent: cpu %d heads %.3f ms %.0f GB/s, gpu %d heads done within %.3f ms >= %.0f GB/s, sum >= %.0f GB/s\n", kc, ma * 1e3, kc * g / ma, kg, mw * 1e3, kg * g / mw, kc * g / ma + kg * g / mw);
}

static int decode(void) {
    dx = gpu_alloc(MLP_DIM * 4);
    dout = gpu_alloc(VOCAB * 4);
    hout = malloc(VOCAB * 4);
    hprep = aligned_alloc(64, PREP_SIZE);
    if (!dx || !dout || pool_init(10)) {
        printf("FAIL decode setup\n");
        return 1;
    }
    for (long i = 0; i < MLP_DIM; i++) dx[i] = (float)frand();
    matmul4_prep(dx, DIM, hprep);
    hp = (prod){ctxp(CTX_HEAD_W), ctxp(CTX_HEAD_S), ctxp(CTX_HEAD_B), VOCAB, DIM};
    double gb;
    for (int i = 0; i < 10; i++) token(0, &gb);
    m1("L5 k_proj 512x2048", lp(5, LR_K_W, KV_DIM, DIM, 0));
    m1("L5 q_proj 4096x2048", lp(5, LR_Q_W, Q_DIM, DIM, 0));
    m2("L5 k_proj 512x2048", 5, LR_K_W, KV_DIM, DIM, 1);
    m2("L5 q_proj 4096x2048", 5, LR_Q_W, Q_DIM, DIM, 1);
    m2("L5 gate experts 512x2048, expert i for dispatch i", 5, LR_GATE_W, EXPERT_DIM, DIM, N_EXPERTS);
    double tg = m3();
    m4();
    m5(tg);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2 || model_load(argv[1], 4096, 10)) {
        printf("FAIL model_load\n");
        return 1;
    }
    double t0 = now();
    if (gpu_init((void *const *)(g_ctx + CTX_SHARD), (const long *)(g_ctx + CTX_SHARD_LEN), N_SHARDS, ctxp(CTX_K_FULL), (const char *)ctxp(CTX_ARENA) + (long)ctxp(CTX_ARENA_SIZE))) {
        printf("FAIL gpu_init\n");
        return 1;
    }
    printf("info gpu_init %.1f ms\n", (now() - t0) * 1e3);
    if (argc > 2 && !strcmp(argv[2], "decode")) return decode();
    mat q = setup("L5 q_proj", 5, LR_Q_W, LR_Q_S, LR_Q_B, Q_DIM, DIM);
    mat d = setup("L0 down_proj", 0, LR_DOWN_W, LR_DOWN_S, LR_DOWN_B, DIM, MLP_DIM);
    bench(&q);
    bench(&d);
    overflow(&q, 1, 1e6);
    overflow(&q, 64, 1e6);
    overflow(&q, 64, 1e-6);
    overflow(&d, 256, 1e6);
    overflow(&d, 256, 1e-6);
    three(&q, &d);
    attn_case(64, 700, 0);
    attn_case(64, WINDOW - 1, WINDOW - 1);
    attn_case(600, 0, 0);
    attn_case(600, 300, WINDOW - 1);
    router_case(5, 300);
    router_case(40, 2048);
    if (fails) return 1;
    printf("gpu-driver ok\n");
    return 0;
}
