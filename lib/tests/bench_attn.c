#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>

int gpu_init(void *const *bases, const long *lens, long n, const void *cache_lo, const void *cache_hi);
void gpu_begin(void);
void gpu_barrier(void);
void gpu_commit_wait(void);
int gpu_attn(const float *q, const void *kb, const void *vb, const void *kc, const void *vc, float *o, const void *args, long groups);
int gpu_attn_split(void *const *bufs, const void *args, long groups);
int gpu_attn_join(void *const *bufs, const void *args, long groups);

#define NK 8
#define HG 7
#define NH (NK * HG)
#define HD 128
#define QD (NH * HD)
#define MAXNB 1024

typedef _Float16 f16;

static uint64_t rng = 0x9E3779B97F4A7C15ull;

static float uni(float lo, float hi) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return lo + (hi - lo) * (rng >> 40) / 16777216.0f;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static f16 *KC, *VC;
static long ctx;

static int check(const char *name, const float *q, const float *o, long h, long keys) {
    static double ref[HD];
    const f16 *k = KC + h / HG * ctx * HD, *v = VC + h / HG * ctx * HD;
    double m = -1e30, l = 0, err = 0;
    for (long d = 0; d < HD; d++) ref[d] = 0;
    for (long j = 0; j < keys; j++) {
        double s = 0;
        for (long d = 0; d < HD; d++) s += (double)q[h * HD + d] * (double)k[j * HD + d];
        double mx = s > m ? s : m, f = exp(m - mx), e = exp(s - mx);
        m = mx, l = l * f + e;
        for (long d = 0; d < HD; d++) ref[d] = ref[d] * f + e * (double)v[j * HD + d];
    }
    for (long d = 0; d < HD; d++) err = fmax(err, fabs(o[h * HD + d] - ref[d] / l));
    if (err < 1e-4) return 0;
    printf("FAIL %s head %ld keys %ld: error %g\n", name, h, keys, err);
    return 1;
}

int main(int argc, char **argv) {
    ctx = argc > 1 ? atol(argv[1]) : 10403;
    long L = ctx - 1, kvb = NK * ctx * HD * 2, total = 2 * kvb + (MAXNB + 19) * QD * 4L;
    uint8_t *pool = mmap(0, total, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    KC = (f16 *)pool, VC = (f16 *)(pool + kvb);
    float *Q = (float *)(pool + 2 * kvb), *O = Q + QD, *R = O + QD, *P = R + QD, *SM = P + MAXNB * QD;
    for (long i = 0; i < NK * ctx * HD; i++) KC[i] = uni(-2, 2), VC[i] = uni(-2, 2);
    for (long i = 0; i < QD; i++) Q[i] = uni(-0.3f, 0.3f);
    if (gpu_init(0, 0, 0, pool, pool + total)) return 1;
    struct { uint32_t n, L, win, ks, cs, hg, pad[2]; float sink[64]; } a = {1, L, 0, ctx * HD, ctx * HD, HG, {0, 0}, {0}};
    for (int i = 0; i < 64; i++) a.sink[i] = -INFINITY;
    static const long heads[] = {0, 13, 30, NH - 1};
    for (int mode = 0; mode < 8; mode++) {
        long nb = 2L << mode, iters = 1 + 2000000000 / (ctx * NK * HD * 4);
        uint32_t as[] = {ctx, nb, ctx * HD, NK};
        void *sb[] = {Q, KC, VC, P, SM}, *jb[] = {P, SM, O};
        if (mode && (ctx + nb - 1) / nb > 8192) continue;
        double best = 1e9;
        for (int run = 0; run < 4; run++) {
            double t0 = now();
            gpu_begin();
            for (long i = 0; i < iters; i++) {
                if (!mode) {
                    if (gpu_attn(Q, KC + L * HD, VC + L * HD, KC, VC, R, &a, NK)) return 1;
                } else {
                    if (gpu_attn_split(sb, as, nb * NK)) return 1;
                    gpu_barrier();
                    if (gpu_attn_join(jb, as, NH)) return 1;
                }
                gpu_barrier();
            }
            gpu_commit_wait();
            double t = now() - t0;
            if (run && t < best) best = t;
        }
        for (int c = 0; c < 4; c++)
            if (check(mode ? "split" : "attn", Q, mode ? O : R, heads[c], ctx)) return 1;
        if (mode)
            printf("keys %ld split %4ld + join %7.1f us\n", ctx, nb, best / iters * 1e6);
        else
            printf("keys %ld attn %21.1f us\n", ctx, best / iters * 1e6);
    }
    return 0;
}
