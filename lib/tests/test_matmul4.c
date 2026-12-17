#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void matmul4_prep(const float *x, long in_dim, void *prep);
void matmul4_rows(const uint8_t *w, const uint16_t *scales, const uint16_t *biases, const void *prep, float *out, long row0, long row1, long in_dim);
void matmul4_rows_batch(const uint8_t *w, const uint16_t *scales, const uint16_t *biases, const void *preps, long prep_stride, float *out, long out_stride, long row0, long row1, long in_dim, long nbatch);
void embed_row8(const uint8_t *w_row, const uint16_t *s_row, const uint16_t *b_row, float *out, long dim);
void matmul4_rows64(const uint8_t *w, const uint16_t *scales, const uint16_t *biases, const void *prep, float *out, long row0, long row1, long in_dim);
void matmul4_rows_batch64(const uint8_t *w, const uint16_t *scales, const uint16_t *biases, const void *preps, long prep_stride, float *out, long out_stride, long row0, long row1, long in_dim, long nbatch);
void embed_row4(const uint8_t *w_row, const uint16_t *s_row, const uint16_t *b_row, float *out, long dim, long group);
void dot_bf16_rows(const uint16_t *w, const float *x, float *out, long rows, long dim);
void f32_to_f16(const float *src, uint16_t *dst, long n);

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static int failed;

static uint32_t rnd(void) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}

static float uni(float lo, float hi) { return lo + (hi - lo) * (rnd() >> 8) / 16777216.0f; }

static uint16_t to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u >> 16;
}

static double bf(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void check(const char *name, int ok) {
    if (ok) {
        printf("ok %s\n", name);
    } else {
        printf("FAIL %s\n", name);
        failed = 1;
    }
}

static int close_to(double got, double want, double mag) { return fabs(got - want) <= 1e-5 * mag; }

static float gauss(void) {
    float u = uni(1e-7f, 1.0f), v = uni(0.0f, 1.0f);
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}

static void quantize(const float *x, long in_dim, int16_t *q, float *xs, double *xsum) {
    for (long g = 0; g < in_dim / 32; g++) {
        const float *xg = x + g * 32;
        float m = 0;
        xsum[g] = 0;
        for (int i = 0; i < 32; i++) {
            m = fmaxf(m, fabsf(xg[i]));
            xsum[g] += xg[i];
        }
        float inv = 127.0f / m;
        xs[g] = m / 127.0f / 254.0f;
        for (int i = 0; i < 32; i++) {
            float t = xg[i] * inv, hi = rintf(t);
            q[g * 32 + i] = m == 0 ? 0 : (int16_t)(hi * 254 + rintf((t - hi) * 254.0f));
        }
    }
}

static int test_matmul4(long in_dim, int gaussian) {
    long rows = 37, groups = in_dim / 32;
    uint8_t *w = malloc(rows * in_dim / 2);
    uint16_t *s = malloc(rows * groups * 2), *b = malloc(rows * groups * 2);
    float *x = malloc(in_dim * 4), *o1 = calloc(rows, 4), *o2 = calloc(rows, 4), *xs = malloc(groups * 4);
    double *xsum = malloc(groups * 8);
    int16_t *q = malloc(in_dim * 2);
    void *prep = aligned_alloc(64, (in_dim * 2 + in_dim / 4 + 63) & ~63L);
    for (long i = 0; i < rows * in_dim / 2; i++) w[i] = rnd();
    for (long i = 0; i < rows * groups; i++) {
        float sc = uni(0.001f, 0.05f);
        s[i] = to_bf16(sc);
        b[i] = to_bf16(-sc * uni(4.0f, 12.0f));
    }
    for (long i = 0; i < in_dim; i++) x[i] = gaussian ? gauss() : uni(-1.0f, 1.0f);
    memset(x + 64, 0, 64 * 4);
    quantize(x, in_dim, q, xs, xsum);
    matmul4_prep(x, in_dim, prep);
    matmul4_rows(w, s, b, prep, o1, 0, rows, in_dim);
    long cuts[] = {0, 5, 5, 20, rows};
    for (int c = 0; c < 4; c++) matmul4_rows(w, s, b, prep, o2, cuts[c], cuts[c + 1], in_dim);
    int ok = memcmp(o1, o2, rows * 4) == 0;
    double err2 = 0, ref2 = 0, maxerr = 0;
    for (long r = 0; r < rows; r++) {
        double sum = 0, mag = 0, exact = 0;
        for (long g = 0; g < groups; g++) {
            double sc = bf(s[r * groups + g]), bi = bf(b[r * groups + g]), xa = 0;
            long dot = 0;
            for (long i = g * 32; i < g * 32 + 32; i++) {
                uint8_t byte = w[r * in_dim / 2 + i / 2];
                int qw = (i & 1) ? byte >> 4 : byte & 15;
                dot += qw * q[i];
                xa += fabs(x[i]);
                exact += (qw * sc + bi) * x[i];
            }
            sum += sc * xs[g] * dot + bi * xsum[g];
            mag += fabs(sc * xs[g] * dot) + fabs(bi) * xa;
        }
        ok &= close_to(o1[r], sum, mag);
        err2 += (o1[r] - exact) * (o1[r] - exact);
        ref2 += exact * exact;
        maxerr = fmax(maxerr, fabs(o1[r] - exact));
    }
    if (gaussian)
        printf("info gaussian in_dim %ld rel_l2 %.3e max_err/rms %.3e\n", in_dim, sqrt(err2 / ref2), maxerr / sqrt(ref2 / rows));
    free(w), free(s), free(b), free(x), free(o1), free(o2), free(xs), free(xsum), free(q), free(prep);
    return ok;
}

static void bench(long in_dim) {
    long rows = (1L << 29) / in_dim, groups = in_dim / 32;
    size_t wbytes = rows * in_dim / 2;
    uint64_t *w = malloc(wbytes);
    uint16_t *s = malloc(rows * groups * 2), *b = malloc(rows * groups * 2);
    float *x = malloc(in_dim * 4), *out = malloc(rows * 4);
    void *prep = aligned_alloc(64, 32768);
    for (size_t i = 0; i < wbytes / 8; i++) w[i] = (uint64_t)rnd() << 32 | rnd();
    for (long i = 0; i < rows * groups; i++) s[i] = to_bf16(0.01f), b[i] = to_bf16(-0.08f);
    for (long i = 0; i < in_dim; i++) x[i] = uni(-1.0f, 1.0f);
    matmul4_prep(x, in_dim, prep);
    double best = 1e9;
    for (int k = 0; k < 4; k++) {
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        matmul4_rows((uint8_t *)w, s, b, prep, out, 0, rows, in_dim);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double t = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
        if (k && t < best) best = t;
    }
    printf("info matmul4_rows 1 thread in_dim %ld %.1f MB weights %.1f GB/s\n", in_dim, wbytes / 1e6, wbytes / best / 1e9);
    free(w), free(s), free(b), free(x), free(out), free(prep);
}

static long prep_stride(long in_dim) { return (in_dim * 2 + in_dim / 4 + 63) & ~63L; }

static int test_batch(long in_dim) {
    long rows = 37, groups = in_dim / 32, ps = prep_stride(in_dim), ostride = rows + 3;
    uint8_t *w = malloc(rows * in_dim / 2);
    uint16_t *s = malloc(rows * groups * 2), *b = malloc(rows * groups * 2);
    float *x = malloc(in_dim * 4), *ref = malloc(64 * rows * 4), *out = malloc(64 * ostride * 4);
    uint8_t *preps = aligned_alloc(64, 64 * ps);
    for (long i = 0; i < rows * in_dim / 2; i++) w[i] = rnd();
    for (long i = 0; i < rows * groups; i++) {
        float sc = uni(0.001f, 0.05f);
        s[i] = to_bf16(sc);
        b[i] = to_bf16(-sc * uni(4.0f, 12.0f));
    }
    for (long k = 0; k < 64; k++) {
        for (long i = 0; i < in_dim; i++) x[i] = k & 1 ? gauss() : uni(-1.0f, 1.0f);
        if (k % 5 == 0) memset(x + 64, 0, 64 * 4);
        matmul4_prep(x, in_dim, preps + k * ps);
        matmul4_rows(w, s, b, preps + k * ps, ref + k * rows, 0, rows, in_dim);
    }
    long nbs[] = {1, 3, 8, 64}, cuts[] = {0, 5, 5, 20, 37};
    int ok = 1;
    for (int n = 0; n < 4; n++) {
        memset(out, 0xff, 64 * ostride * 4);
        for (int c = 0; c < 4; c++) matmul4_rows_batch(w, s, b, preps, ps, out, ostride, cuts[c], cuts[c + 1], in_dim, nbs[n]);
        for (long k = 0; k < nbs[n]; k++) ok &= memcmp(out + k * ostride, ref + k * rows, rows * 4) == 0;
    }
    free(w), free(s), free(b), free(x), free(ref), free(out), free(preps);
    return ok;
}

struct job {
    const uint8_t *w;
    const uint16_t *s, *b;
    const uint8_t *preps;
    float *out;
    long rows, in_dim, nb, r0, r1;
};

static void *work(void *p) {
    struct job *j = p;
    long ps = prep_stride(j->in_dim);
    if (j->nb)
        matmul4_rows_batch(j->w, j->s, j->b, j->preps, ps, j->out, j->rows, j->r0, j->r1, j->in_dim, j->nb);
    else
        matmul4_rows(j->w, j->s, j->b, j->preps, j->out, j->r0, j->r1, j->in_dim);
    return NULL;
}

static double run(struct job job, int nth) {
    double best = 1e9;
    for (int k = 0; k < 3; k++) {
        pthread_t th[10];
        struct job jobs[10];
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int t = 0; t < nth; t++) {
            jobs[t] = job;
            jobs[t].r0 = job.rows * t / nth;
            jobs[t].r1 = job.rows * (t + 1) / nth;
            pthread_create(&th[t], NULL, work, &jobs[t]);
        }
        for (int t = 0; t < nth; t++) pthread_join(th[t], NULL);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double t = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
        if (t < best) best = t;
    }
    return best;
}

static void bench_batch(long in_dim) {
    long rows = (1L << 29) / in_dim, groups = in_dim / 32, ps = prep_stride(in_dim);
    size_t wbytes = rows * in_dim / 2;
    uint64_t *w = malloc(wbytes);
    uint16_t *s = malloc(rows * groups * 2), *b = malloc(rows * groups * 2);
    float *x = malloc(in_dim * 4), *out = malloc(32 * rows * 4);
    uint8_t *preps = aligned_alloc(64, 32 * ps);
    for (size_t i = 0; i < wbytes / 8; i++) w[i] = (uint64_t)rnd() << 32 | rnd();
    for (long i = 0; i < rows * groups; i++) s[i] = to_bf16(0.01f), b[i] = to_bf16(-0.08f);
    for (long k = 0; k < 32; k++) {
        for (long i = 0; i < in_dim; i++) x[i] = uni(-1.0f, 1.0f);
        matmul4_prep(x, in_dim, preps + k * ps);
    }
    struct job job = {(uint8_t *)w, s, b, preps, out, rows, in_dim, 0, 0, 0};
    int nths[] = {1, 10};
    for (int t = 0; t < 2; t++) {
        job.nb = 0;
        double base = run(job, nths[t]) / rows * 1e9;
        for (long nb = 1; nb <= 32; nb *= 2) {
            job.nb = nb;
            double ns = run(job, nths[t]) / (rows * nb) * 1e9;
            printf("info batch in_dim %ld threads %d nbatch %ld: %.3f ns/(row x input), rows %.3f, speed-up %.2fx\n", in_dim, nths[t], nb, ns, base, base / ns);
        }
    }
    free(w), free(s), free(b), free(x), free(out), free(preps);
}

static int test_embed(void) {
    long dim = 2048, groups = dim / 32;
    uint8_t w[2048];
    uint16_t s[64], b[64];
    float out[2048];
    for (long i = 0; i < dim; i++) w[i] = rnd();
    for (long g = 0; g < groups; g++) {
        s[g] = to_bf16(uni(0.001f, 0.05f));
        b[g] = to_bf16(uni(-5.0f, 5.0f));
    }
    embed_row8(w, s, b, out, dim);
    int ok = 1;
    for (long i = 0; i < dim; i++) {
        double q = w[i] * bf(s[i / 32]), bi = bf(b[i / 32]);
        ok &= close_to(out[i], q + bi, fabs(q) + fabs(bi));
    }
    return ok;
}

static int test_group64(long in_dim) {
    long rows = 37, groups = in_dim / 64, ps = prep_stride(in_dim), cuts[] = {0, 5, 5, 20, 37}, nbs[] = {1, 3, 8};
    uint8_t *w = malloc(rows * in_dim / 2), *preps = aligned_alloc(64, 8 * ps);
    uint16_t *s = malloc(rows * groups * 2), *b = malloc(rows * groups * 2), *s2 = malloc(rows * groups * 4), *b2 = malloc(rows * groups * 4);
    float *x = malloc(in_dim * 4), *ref = malloc(8 * rows * 4), *out = malloc(8 * rows * 4);
    for (long i = 0; i < rows * in_dim / 2; i++) w[i] = rnd();
    for (long i = 0; i < rows * groups; i++) {
        float sc = uni(0.001f, 0.05f);
        s2[2 * i] = s2[2 * i + 1] = s[i] = to_bf16(sc);
        b2[2 * i] = b2[2 * i + 1] = b[i] = to_bf16(-sc * uni(4.0f, 12.0f));
    }
    for (long k = 0; k < 8; k++) {
        for (long i = 0; i < in_dim; i++) x[i] = gauss();
        matmul4_prep(x, in_dim, preps + k * ps);
        matmul4_rows(w, s2, b2, preps + k * ps, ref + k * rows, 0, rows, in_dim);
    }
    int ok = 1;
    for (int c = 0; c < 4; c++) matmul4_rows64(w, s, b, preps, out, cuts[c], cuts[c + 1], in_dim);
    ok &= memcmp(out, ref, rows * 4) == 0;
    for (int n = 0; n < 3; n++) {
        memset(out, 0xff, 8 * rows * 4);
        for (int c = 0; c < 4; c++) matmul4_rows_batch64(w, s, b, preps, ps, out, rows, cuts[c], cuts[c + 1], in_dim, nbs[n]);
        ok &= memcmp(out, ref, nbs[n] * rows * 4) == 0;
    }
    float e[1024];
    embed_row4(w, s, b, e, 1024, 64);
    for (long i = 0; i < 1024; i++) {
        double q = ((i & 1) ? w[i / 2] >> 4 : w[i / 2] & 15) * bf(s[i / 64]), bi = bf(b[i / 64]);
        ok &= close_to(e[i], q + bi, fabs(q) + fabs(bi));
    }
    free(w), free(preps), free(s), free(b), free(s2), free(b2), free(x), free(ref), free(out);
    return ok;
}

static int test_dot_bf16(void) {
    long rows = 9, dim = 2051;
    uint16_t *w = malloc(rows * dim * 2);
    float *x = malloc(dim * 4), out[9];
    for (long i = 0; i < rows * dim; i++) w[i] = to_bf16(uni(-0.1f, 0.1f));
    for (long i = 0; i < dim; i++) x[i] = uni(-1.0f, 1.0f);
    dot_bf16_rows(w, x, out, rows, dim);
    int ok = 1;
    for (long r = 0; r < rows; r++) {
        double sum = 0, mag = 0;
        for (long i = 0; i < dim; i++) {
            sum += bf(w[r * dim + i]) * x[i];
            mag += fabs(bf(w[r * dim + i]) * x[i]);
        }
        ok &= close_to(out[r], sum, mag);
    }
    free(w), free(x);
    return ok;
}

static int test_f32_to_f16(void) {
    enum { N = 1003 };
    float src[N];
    uint16_t dst[N];
    for (int i = 0; i < N; i++) src[i] = ldexpf(uni(-1.0f, 1.0f), (int)(rnd() % 48) - 30);
    src[0] = 65520.0f, src[1] = -1e9f, src[2] = 0.0f, src[3] = -0.0f;
    f32_to_f16(src, dst, N);
    int ok = 1;
    for (int i = 0; i < N; i++) {
        _Float16 h = (_Float16)src[i];
        uint16_t want;
        memcpy(&want, &h, 2);
        ok &= dst[i] == want;
    }
    return ok;
}

int main(void) {
    check("matmul4_rows 512", test_matmul4(512, 0));
    check("matmul4_rows 2048", test_matmul4(2048, 0));
    check("matmul4_rows gaussian 2048", test_matmul4(2048, 1));
    check("matmul4_rows gaussian 6144", test_matmul4(6144, 1));
    check("matmul4_rows 6144", test_matmul4(6144, 0));
    check("matmul4_rows_batch 512", test_batch(512));
    check("matmul4_rows_batch 2048", test_batch(2048));
    check("matmul4_rows_batch 6144", test_batch(6144));
    check("group64 2048", test_group64(2048));
    check("group64 22016", test_group64(22016));
    check("embed_row8", test_embed());
    check("dot_bf16_rows", test_dot_bf16());
    check("f32_to_f16", test_f32_to_f16());
    bench(2048);
    bench(512);
    bench_batch(2048);
    bench_batch(512);
    return failed;
}
