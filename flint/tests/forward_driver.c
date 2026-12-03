#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/defs.h"

extern unsigned char g_ctx[];
extern void (*g_tap)(long stage, const float *x);
int model_load(const char *dir, long ctx_tokens, long threads);
int pool_init(long threads);
void model_forward_block(const int *tokens, long n, long pos, long want_logits);
int model_gpu_init(void);
long model_block_len(long remaining);
extern long g_gpu_prof[16];

#define GP_SPLIT 14

static float taps[N_LAYERS + 2][DIM];
static int write_layers;

static void capture(long stage, const float *x)
{
    memcpy(taps[stage + 1], x, sizeof taps[0]);
}

static float *read_file(const char *path, long n)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    float *buf = malloc(n * sizeof(float));
    long got = (long)fread(buf, sizeof(float), n, f);
    fclose(f);
    if (got != n) {
        free(buf);
        return NULL;
    }
    return buf;
}

static void compare_layer(const char *fix, const char *nn, const char *name, long stage)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/layers/%s-%s.x", fix, nn, name);
    if (write_layers) {
        FILE *o = fopen(path, "r+b");
        if (o && (fwrite(taps[stage + 1], sizeof(float), DIM, o) != DIM || fclose(o)))
            fprintf(stderr, "error: %s\n", path);
        return;
    }
    float *ref = read_file(path, DIM);
    if (!ref)
        return;
    double err = 0, norm = 0;
    for (long i = 0; i < DIM; i++) {
        double d = taps[stage + 1][i] - ref[i];
        err += d * d;
        norm += (double)ref[i] * ref[i];
    }
    printf("%-5s rel_l2 %.3e\n", name, sqrt(err / norm));
    free(ref);
}

static long argmax(const float *v, long n)
{
    long best = 0;
    for (long i = 1; i < n; i++)
        if (v[i] > v[best])
            best = i;
    return best;
}

int main(int argc, char **argv)
{
    const char *ids_path = NULL, *dump = NULL;
    int gpu = 1;
    while (argc > 1 && !strncmp(argv[1], "--", 2)) {
        if (!strcmp(argv[1], "--no-gpu"))
            gpu = 0;
        else if (!strcmp(argv[1], "--write-layers"))
            write_layers = 1;
        else if (argc > 2 && !strcmp(argv[1], "--ids"))
            ids_path = argv[2], argv++, argc--;
        else if (argc > 2 && !strcmp(argv[1], "--dump"))
            dump = argv[2], argv++, argc--;
        else
            break;
        argv++, argc--;
    }
    if (argc < 4) {
        fprintf(stderr, "usage: %s [--no-gpu] [--write-layers] [--ids <file>] [--dump <file>] <model dir> <fixtures dir> <NN> [threads] [ctx]\n", argv[0]);
        return 2;
    }
    const char *fix = argv[2], *nn = argv[3];
    long threads = argc > 4 ? atol(argv[4]) : 10;
    long ctx = argc > 5 ? atol(argv[5]) : 4096;
    char path[1024];

    snprintf(path, sizeof path, "%s/gen/%s.ids", fix, nn);
    if (ids_path)
        snprintf(path, sizeof path, "%s", ids_path);
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "error: %s\n", path);
        return 1;
    }
    static char line[1 << 20];
    if (!fgets(line, sizeof line, f))
        line[0] = 0;
    fclose(f);
    int *ids = malloc(sizeof(int) * (strlen(line) / 2 + 1));
    long n = 0;
    for (char *p = line, *end; *p; p = end) {
        long v = strtol(p, &end, 10);
        if (end == p)
            break;
        ids[n++] = v;
        if (*end == ',')
            end++;
    }
    if (n == 0 || n > ctx) {
        fprintf(stderr, "error: %ld tokens, ctx %ld\n", n, ctx);
        return 1;
    }

    if (model_load(argv[1], ctx, threads))
        return 1;
    if (pool_init(threads)) {
        fprintf(stderr, "error: pool_init\n");
        return 1;
    }
    if (gpu)
        model_gpu_init();

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (long i = 0, b; i < n; i += b) {
        b = model_block_len(n - i);
        if (i + b == n)
            g_tap = capture;
        model_forward_block(ids + i, b, i, i + b == n);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    printf("tokens %ld time %.2f s %.2f tok/s\n", n, secs, n / secs);
    static const char *split[] = {"embed", "attn_norm", "qkv_gpu", "qk_rope", "attention", "kv_store", "o_gpu", "ffn_router", "group", "gate_up_gpu", "silu", "down_gpu", "residual", "encode"};
    if (g_gpu_prof[GP_SPLIT - 1]) {
        printf("gpu split ms:");
        for (int i = 0; i < GP_SPLIT; i++)
            printf(" %s %.0f", split[i], g_gpu_prof[i] * 1e-6);
        printf("\n");
    }
    const float *logits = *(float **)(g_ctx + CTX_LOGITS);
    if (dump) {
        FILE *o = fopen(dump, "wb");
        if (!o || fwrite(logits, sizeof(float), VOCAB, o) != VOCAB || fclose(o)) {
            fprintf(stderr, "error: %s\n", dump);
            return 1;
        }
    }
    if (ids_path) {
        printf("argmax %ld\n", argmax(logits, VOCAB));
        return 0;
    }

    compare_layer(fix, nn, "emb", -1);
    static const int layers[] = {0, 1, 2, 5, 48};
    for (int i = 0; i < 5; i++) {
        char name[8];
        snprintf(name, sizeof name, "l%02d", layers[i]);
        compare_layer(fix, nn, name, layers[i]);
    }
    compare_layer(fix, nn, "norm", N_LAYERS);

    snprintf(path, sizeof path, "%s/gen/%s.logits", fix, nn);
    float *ref = read_file(path, VOCAB);
    if (!ref) {
        fprintf(stderr, "error: %s\n", path);
        return 1;
    }
    double dot = 0, na = 0, nb = 0, maxdiff = 0;
    for (long i = 0; i < VOCAB; i++) {
        dot += (double)logits[i] * ref[i];
        na += (double)logits[i] * logits[i];
        nb += (double)ref[i] * ref[i];
        double d = fabs((double)logits[i] - ref[i]);
        if (d > maxdiff)
            maxdiff = d;
    }
    double cosine = dot / sqrt(na * nb);
    long a = argmax(logits, VOCAB), b = argmax(ref, VOCAB);
    printf("logits cos %.6f argmax %ld ref %ld maxdiff %.4f\n", cosine, a, b, maxdiff);
    int ok = cosine >= 0.999 && a == b;
    printf("forward %s\n", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
