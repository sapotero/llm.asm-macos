#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/defs.h"

extern unsigned char g_ctx[];
int model_load(const char *dir, long ctx_tokens, long threads);
int pool_init(long threads);
void model_forward_block(const int *tokens, long n, long pos, long want_logits);
int model_gpu_init(void);
long model_block_len(long remaining);
extern long g_gpu_prof[14];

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

static int *read_ids(const char *fix, const char *nn, const char *ext, long *n)
{
    static char line[1 << 20];
    char path[1024];
    snprintf(path, sizeof path, "%s/gen/%s.%s", fix, nn, ext);
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "error: %s\n", path);
        return NULL;
    }
    if (!fgets(line, sizeof line, f))
        line[0] = 0;
    fclose(f);
    int *ids = malloc(sizeof(int) * (strlen(line) / 2 + 1));
    *n = 0;
    for (char *p = line, *end; *p; p = end) {
        long v = strtol(p, &end, 10);
        if (end == p)
            break;
        ids[(*n)++] = v;
        if (*end == ',')
            end++;
    }
    return ids;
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
    const char *dump = NULL;
    int gpu = 1;
    while (argc > 1 && !strncmp(argv[1], "--", 2)) {
        if (!strcmp(argv[1], "--no-gpu"))
            gpu = 0;
        else if (argc > 2 && !strcmp(argv[1], "--dump"))
            dump = argv[2], argv++, argc--;
        else
            break;
        argv++, argc--;
    }
    if (argc < 4) {
        fprintf(stderr, "usage: %s [--no-gpu] [--dump <file>] <model dir> <fixtures dir> <NN> [threads] [ctx]\n", argv[0]);
        return 2;
    }
    const char *fix = argv[2], *nn = argv[3];
    long threads = argc > 4 ? atol(argv[4]) : 10;
    long ctx = argc > 5 ? atol(argv[5]) : 4096;
    char path[1024];

    long n, m;
    int *ids = read_ids(fix, nn, "ids", &n), *greedy = read_ids(fix, nn, "greedy", &m);
    if (!ids || !greedy)
        return 1;
    if (n == 0 || n + m > ctx) {
        fprintf(stderr, "error: %ld tokens, ctx %ld\n", n + m, ctx);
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
        model_forward_block(ids + i, b, i, i + b == n);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    printf("tokens %ld time %.2f s %.2f tok/s\n", n, secs, n / secs);
    static const char *split[] = {"embed", "attn_norm", "qkv_gpu", "rope", "attention", NULL, "o_gpu", "ffn_norm", "gate_up_gpu", "silu", "down_gpu", "residual", "encode"};
    if (g_gpu_prof[12]) {
        printf("gpu split ms:");
        for (int i = 0; i < 13; i++)
            if (split[i])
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
    printf("logits cos %.6f argmax %ld ref %ld maxdiff %.4f top %.4f ref %.4f\n", cosine, a, b, maxdiff, logits[a], ref[b]);

    long same = 0;
    double gap = 0;
    for (long i = 0; i < m; i++) {
        long top = argmax(logits, VOCAB);
        if (top == greedy[i])
            same++;
        else
            gap = fmax(gap, logits[top] - logits[greedy[i]]);
        if (i + 1 < m)
            model_forward_block(greedy + i, 1, n + i, 1);
    }
    printf("greedy %ld of %ld tokens equal to MLX after the MLX tokens before them, largest logit gap where they differ %.3f\n", same, m, gap);

    int ok = cosine >= 0.999 && a == b && same * 4 >= m * 3;
    printf("forward %s\n", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
