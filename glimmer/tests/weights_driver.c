#include <math.h>

#include "../tools/gguf.h"

#define THREADS 8
#define TEST_CTX 16
#define SAMPLE_ROWS 8
#define GPU_TOL 1e-5

extern uint8_t g_ctx[];
int model_load(const char *dir, long ctx, long threads);
int pool_init(long threads);
int load_gpu_init(void);
void *gpu_alloc(long bytes);
void gpu_begin(void);
int gpu_commit_wait(void);
int gpu_matmul4_64(const uint8_t *w, const uint16_t *s, const uint16_t *b, const float *x, long xs, float *out, long os, long rows, long in_dim, long nb);
int gpu_matvec4_256(const uint8_t *w, const uint16_t *c, const float *x, float *out, long rows, long in_dim);

static uint64_t weights, matrices, vectors, code_bad, tol_bad[2], vec_bad, gpu_bad;
static double max_abs[2], max_steps[2], max_rel[2], sum_sq_steps[2], gpu_rel[2], gpu_q4k_rel[2];
static float *X, *O[2];

static void *slot(long off) { void *p; memcpy(&p, g_ctx + off, 8); return p; }

static void vector(const char *name, const tspec *t, long off) {
    vec_bad += memcmp(tensor(name, GGUF_F32, t->cols, 0), slot(off), t->cols * 4) != 0;
    vectors++;
}

static void matrix(const char *name, const tspec *t, long off) {
    const uint8_t *src = tensor(name, GGUF_Q4_K, t->cols, t->rows), *W = slot(off);
    const uint16_t *S = slot(off + 8), *B = slot(off + 16), *C = slot(off + 24);
    uint64_t nb = t->cols / Q4K_WEIGHTS;
    uint64_t rows[SAMPLE_ROWS] = {0, 1, t->rows / 3, t->rows / 2, 2 * t->rows / 3, 12345 % t->rows, t->rows - 2, t->rows - 1};
    gpu_begin();
    if (gpu_matmul4_64(W, S, B, X, t->cols, O[0], t->rows, t->rows, t->cols, 1) || gpu_matvec4_256(W, C, X, O[1], t->rows, t->cols) ||
        gpu_commit_wait())
        die("GPU matmul of %s failed", name);
    for (int i = 0; i < SAMPLE_ROWS; i++) {
        uint64_t r = rows[i];
        double dot[2] = {0, 0}, q4k_dot = 0, mag = 0;
        for (uint64_t c = 0; c < t->cols; c++) {
            const uint8_t *x = src + (r * nb + c / Q4K_WEIGHTS) * Q4K_BYTES;
            uint64_t k = c % Q4K_WEIGHTS, group = (r * t->cols + c) / WEIGHT_GROUP, pair = (r * t->cols + c) / Q4K_WEIGHTS * 2;
            uint8_t sc, m;
            q4k_scale_min((int)(k / 32), x + Q4K_SCALES, &sc, &m);
            float scale = q4k_half(x) * sc, bias = q4k_half(x + 2) * m;
            int code = (x[Q4K_QS + k / 64 * 32 + k % 32] >> (k % 64 / 32 * 4)) & 15;
            int q = (W[(r * t->cols + c) / 2] >> (c % 2 * 4)) & 15;
            float ref = scale * (float)code - bias;
            float v[2] = {bf16(S[group]) * (float)q + bf16(B[group]), f16(C[pair]) * (float)q + f16(C[pair + 1])};
            double top = fmax(fabs(bias), fabs(15 * scale - bias));
            code_bad += q != code;
            for (int f = 0; f < 2; f++) {
                double d = fabs((double)v[f] - ref);
                tol_bad[f] += d > (7.53 * scale + fabs(bias)) / (f ? 2048 : 256) + 1e-6 * fabs(ref);
                if (d > max_abs[f]) max_abs[f] = d;
                if (scale > 0 && d / scale > max_steps[f]) max_steps[f] = d / scale;
                if (top > 0 && d / top > max_rel[f]) max_rel[f] = d / top;
                if (scale > 0) sum_sq_steps[f] += d / scale * (d / scale);
                dot[f] += (double)v[f] * X[c];
            }
            q4k_dot += (double)ref * X[c];
            mag += fabs((double)ref * X[c]);
        }
        weights += t->cols;
        for (int f = 0; f < 2; f++) {
            gpu_bad += !(fabs(O[f][r] - dot[f]) <= GPU_TOL * mag + 1e-6);
            if (fabs(O[f][r] - dot[f]) / mag > gpu_rel[f]) gpu_rel[f] = fabs(O[f][r] - dot[f]) / mag;
            if (fabs(O[f][r] - q4k_dot) / mag > gpu_q4k_rel[f]) gpu_q4k_rel[f] = fabs(O[f][r] - q4k_dot) / mag;
        }
    }
    matrices++;
}

static void walk(const char *prefix, const tspec *spec, int n, long off) {
    char name[96];
    for (int i = 0; i < n; i++) {
        snprintf(name, sizeof name, "%s%s.weight", prefix, spec[i].name);
        if (spec[i].rows) matrix(name, &spec[i], off);
        else vector(name, &spec[i], off);
        off += spec[i].rows ? 32 : 8;
    }
}

int main(int argc, char **argv) {
    if (argc != 3) die("usage: weights_driver <model dir> <model.gguf>");
    gguf_open(argv[2]);
    if (model_load(argv[1], TEST_CTX, THREADS) || pool_init(THREADS) || load_gpu_init()) return 1;
    X = gpu_alloc(MLP_DIM * 4);
    O[0] = gpu_alloc(VOCAB * 4);
    O[1] = gpu_alloc(VOCAB * 4);
    if (!X || !O[0] || !O[1]) die("cannot allocate the GPU test buffers");
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < MLP_DIM; i++) {
        rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
        X[i] = (float)(rng >> 40) / 8388608.0f - 1.0f;
    }
    static const int layers[3] = {0, N_LAYERS / 2, N_LAYERS - 1};
    char prefix[32];
    walk("", global_spec, 3, CTX_EMB_W);
    for (int i = 0; i < 3; i++) {
        snprintf(prefix, sizeof prefix, "blk.%d.", layers[i]);
        walk(prefix, layer_spec, 14, CTX_LAYERS + layers[i] * LR_SIZE);
    }
    printf("%llu weights in %d rows of each of %llu matrices: %llu codes differ\n", (unsigned long long)weights, SAMPLE_ROWS,
           (unsigned long long)matrices, (unsigned long long)code_bad);
    printf("%llu norm vectors, %llu differ from the GGUF bytes\n", (unsigned long long)vectors, (unsigned long long)vec_bad);
    for (int f = 0; f < 2; f++) {
        printf("%s: largest difference from Q4_K %.3g absolute, %.4f of a step, %.5f of the largest weight of its block; rms %.4f of a step; %llu "
               "weights over the tolerance (7.53 d sc + dmin m) / %d\n",
               f ? "fp16 pairs per 256 weights" : "bf16 scale and bias per 64 weights", max_abs[f], max_steps[f], max_rel[f],
               sqrt(sum_sq_steps[f] / (double)weights), (unsigned long long)tol_bad[f], f ? 2048 : 256);
        printf("GPU %s kernel on the mapped file: largest error %.2g of sum |w x| against the repacked weights (limit %.0e), %.2g against Q4_K\n",
               f ? "mv256" : "mv", gpu_rel[f], GPU_TOL, gpu_q4k_rel[f]);
    }
    if (code_bad || tol_bad[0] || tol_bad[1] || vec_bad || gpu_bad) {
        printf("weightstest FAIL\n");
        return 1;
    }
    printf("weightstest ok\n");
    return 0;
}
