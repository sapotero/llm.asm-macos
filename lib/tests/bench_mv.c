#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

int gpu_init(void *const *bases, const long *lens, long n, const void *cache_lo, const void *cache_hi);
void gpu_begin(void);
void gpu_barrier(void);
void gpu_commit_wait(void);
int gpu_matmul4(const uint8_t *w, const uint16_t *s, const uint16_t *b, const float *x, long xs, float *out, long os, long rows, long in_dim, long nb);
int gpu_matmul4_64(const uint8_t *w, const uint16_t *s, const uint16_t *b, const float *x, long xs, float *out, long os, long rows, long in_dim, long nb);
int gpu_matmul4_64h(const uint8_t *w, const uint16_t *s, const uint16_t *b, const float *x, long xs, float *out, long os, long rows, long in_dim, long nb);
int gpu_matmul4_64q(const uint8_t *w, const uint16_t *s, const uint16_t *b, const float *x, long xs, float *out, long os, long rows, long in_dim, long nb);

#define WPOOL (1L << 30)
#define MAXD 22016

static uint64_t rng = 0x9E3779B97F4A7C15ull;

static uint64_t rnd(void) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
}

static float uni(float lo, float hi) { return lo + (hi - lo) * (rnd() >> 40) / 16777216.0f; }
static uint16_t tobf(float f) { uint32_t u; memcpy(&u, &f, 4); return u >> 16; }
static float bf(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    long gs = argc > 1 ? atol(argv[1]) : 64, nb = argc > 2 ? atol(argv[2]) : 1, q = argc > 3 && argv[3][0] == 'q', h = argc > 3 && !q;
    int (*mm)(const uint8_t *, const uint16_t *, const uint16_t *, const float *, long, float *, long, long, long, long) = gs == 32 ? gpu_matmul4 : q ? gpu_matmul4_64q : h ? gpu_matmul4_64h : gpu_matmul4_64;
    long sp = WPOOL * 4 / gs, total = WPOOL + 2 * sp + 3 * nb * MAXD * 4;
    uint8_t *pool = mmap(0, total, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    uint8_t *W = pool;
    uint16_t *S = (uint16_t *)(pool + WPOOL), *B = (uint16_t *)(pool + WPOOL + sp);
    float *X = (float *)(pool + WPOOL + 2 * sp), *O = X + nb * MAXD;
    for (long i = 0; i < WPOOL / 8; i++) ((uint64_t *)W)[i] = rnd();
    for (long i = 0; i < sp / 2; i++) S[i] = tobf(uni(0.002f, 0.02f)), B[i] = tobf(uni(-0.1f, 0.1f));
    for (long i = 0; i < nb * MAXD; i++) X[i] = uni(-1, 1) * (i % 61 ? 1 : 1e6f);
    if (gpu_init(0, 0, 0, pool, pool + total)) return 1;
    static const struct { const char *name; long in_dim, rows[3]; } sh[] = {
        {"qkv 7168->7168+2x1024", 7168, {7168, 1024, 1024}}, {"o 7168->7168", 7168, {7168}}, {"gate_up 7168->2x22016", 7168, {22016, 22016}},
        {"down 22016->7168", 22016, {7168}}, {"k 7168->1024", 7168, {1024}}, {"expert 512->2048", 512, {2048}}};
    for (int k = 0; k < 6; k++) {
        long in = sh[k].in_dim, ng = in / gs, rows = 0, np = 0;
        while (np < 3 && sh[k].rows[np]) rows += sh[k].rows[np++];
        long wb = rows * in / 2, copies = WPOOL / wb;
        double bytes = wb + rows * ng * 4.0, flops = 2.0 * nb * rows * in;
        gpu_begin();
        if (mm(W, S, B, X, in, O, rows, rows, in, nb)) return 1;
        gpu_commit_wait();
        long check[] = {0, 1, 7, rows / 2, rows - 1};
        for (int c = 0; c < 15; c++) {
            long r = check[c % 5], n = c / 5 * (nb - 1) / 2;
            double ref = 0, mag = 0;
            for (long i = 0; i < in; i++) {
                double q = (W[r * in / 2 + i / 2] >> (i % 2 * 4)) & 15, t = (bf(S[r * ng + i / gs]) * q + bf(B[r * ng + i / gs])) * X[n * in + i];
                ref += t, mag += fabs(t);
            }
            if (fabs(O[n * rows + r] - ref) > (h ? 2.2e-3 : 1e-5) * mag + 1e-6) {
                printf("FAIL %s token %ld row %ld: %g vs %g\n", sh[k].name, n, r, O[n * rows + r], ref);
                return 1;
            }
        }
        long iters = nb > 16 ? 1 + (long)(2e12 / flops) : 4e9 / bytes < 8 ? 8 : (long)(4e9 / bytes);
        double best = 1e9;
        for (int run = 0; run < 4; run++) {
            double t0 = now();
            gpu_begin();
            for (long i = 0; i < iters; i++) {
                long c = i % copies, r = 0;
                for (long j = 0; j < np; r += sh[k].rows[j++])
                    mm(W + c * wb + r * in / 2, S + (c * rows + r) * ng, B + (c * rows + r) * ng, X, in, O + r, rows, sh[k].rows[j], in, nb);
                gpu_barrier();
            }
            gpu_commit_wait();
            double t = now() - t0;
            if (run && t < best) best = t;
        }
        if (nb > 1 || q)
            printf("gs %ld%s nb %ld %-22s %8.1f us %6.2f TFLOPS %6.1f GB/s\n", gs, q ? "q" : h ? "h" : "", nb, sh[k].name, best / iters * 1e6, flops * iters / best * 1e-12, bytes * iters / best * 1e-9);
        else
            printf("gs %ld %-22s %6.1f us %6.1f GB/s\n", gs, sh[k].name, best / iters * 1e6, bytes * iters / best * 1e-9);
    }
    return 0;
}
