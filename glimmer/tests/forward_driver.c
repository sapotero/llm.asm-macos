#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/defs.h"

#define THREADS 10
#define TEST_CTX 8192
#define GREEDY 32
#define MIN_COS 0.9995
#define MAX_GAP 0.3
#define MAX_IDS 8192
#define SLIDE_HEAD (SLIDE_CAP * HEAD_DIM * 2)
#define SLOT (HEAD_DIM * 2)
#define N_SLIDE_HEADS (N_SLIDE_LAYERS * N_KV_HEADS)
#define POISON 0x4400
#define UNIT_KEYS 2100
#define UNIT_MAX 40
#define UNIT_SPLITS 16
#define UNIT_TOL 0.01
#define UNIT_SHIFT 0.5

extern unsigned char g_ctx[];
int model_load(const char *dir, long ctx, long threads);
int pool_init(long threads);
int model_gpu_init(void);
long model_block_len(long remaining);
int model_forward_block(const int *tokens, long n, long pos, long want);
void *gpu_alloc(long bytes);
void gpu_begin(void);
void gpu_barrier(void);
int gpu_commit_wait(void);
int gpu_attn_rows16(void *const *bufs, const void *args, long groups, long heads);
int gpu_attn_join(void *const *bufs, const void *args, long groups);
int gpu_attn_prompt_win(void *const *bufs, const void *args, long blocks, long heads);

static void *slot(long off) { void *p; memcpy(&p, g_ctx + off, 8); return p; }
static float *logits(void) { return slot(CTX_LOGITS); }
static uint16_t *slide(int v, long i) { return (uint16_t *)((char *)slot(v ? CTX_V_SLIDE : CTX_K_SLIDE) + SLIDE_HDR + i * SLIDE_HEAD); }
static long base(void) { return *(long *)slot(CTX_K_SLIDE); }

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static long read_ids(const char *fix, const char *nn, const char *ext, int *ids) {
    static char line[1 << 20];
    char path[1024];
    snprintf(path, sizeof path, "%s/gen/%s.%s", fix, nn, ext);
    FILE *f = fopen(path, "r");
    if (!f || !fgets(line, sizeof line, f)) {
        fprintf(stderr, "error: %s\n", path);
        exit(1);
    }
    fclose(f);
    long n = 0;
    for (char *p = line, *end; n < MAX_IDS; p = end + (*end == ',')) {
        long v = strtol(p, &end, 10);
        if (end == p) break;
        ids[n++] = (int)v;
    }
    return n;
}

static long argmax(const float *v) {
    long best = 0;
    for (long i = 1; i < VOCAB; i++)
        if (v[i] > v[best]) best = i;
    return best;
}

static void run(const int *ids, long from, long to) {
    for (long i = from, b; i < to; i += b) {
        b = model_block_len(to - i);
        model_forward_block(ids + i, b, i, i + b == to);
    }
}

static int fixture(const char *fix, const char *nn) {
    static int ids[MAX_IDS], want[MAX_IDS];
    static float ref[VOCAB];
    char path[1024];
    long n = read_ids(fix, nn, "ids", ids);
    if (read_ids(fix, nn, "greedy", want) != GREEDY) return 1;
    snprintf(path, sizeof path, "%s/gen/%s.logits", fix, nn);
    FILE *f = fopen(path, "rb");
    if (!f || fread(ref, 4, VOCAB, f) != VOCAB) {
        fprintf(stderr, "error: %s\n", path);
        return 1;
    }
    fclose(f);
    double t0 = now();
    run(ids, 0, n);
    double secs = now() - t0, dot = 0, na = 0, nb = 0, maxdiff = 0, gap = 0;
    const float *l = logits();
    for (long i = 0; i < VOCAB; i++) {
        dot += (double)l[i] * ref[i], na += (double)l[i] * l[i], nb += (double)ref[i] * ref[i];
        maxdiff = fmax(maxdiff, fabs((double)l[i] - ref[i]));
    }
    double cosine = dot / sqrt(na * nb);
    long a = argmax(l), b = argmax(ref), free_run = GREEDY, forced = 0;
    printf("logits %s: %ld tokens %.2f tok/s, cos %.6f maxdiff %.4f argmax %ld ref %ld top %.4f ref %.4f\n", nn, n, n / secs, cosine,
           maxdiff, a, b, l[a], ref[b]);
    t0 = now();
    for (long i = 0; i < GREEDY; i++) {
        long top = argmax(l);
        if (top == want[i])
            forced++;
        else {
            if (free_run == GREEDY) free_run = i;
            gap = fmax(gap, l[top] - l[want[i]]);
        }
        if (i + 1 < GREEDY) model_forward_block(&want[i], 1, n + i, 1);
    }
    printf("greedy %s: free-running %ld of %d, teacher-forced %ld of %d, largest logit gap at a difference %.4f, decode %.2f tok/s\n", nn,
           free_run, GREEDY, forced, GREEDY, gap, (GREEDY - 1) / (now() - t0));
    return !(cosine >= MIN_COS && a == b && gap <= MAX_GAP);
}

static void fill(long lo, long hi) {
    for (int v = 0; v < 2; v++)
        for (long i = 0; i < N_SLIDE_HEADS; i++)
            for (long k = lo * HEAD_DIM; k < hi * HEAD_DIM; k++) slide(v, i)[k] = POISON;
}

static void swap(long s, uint16_t *buf) {
    uint16_t tmp[HEAD_DIM];
    for (int v = 0; v < 2; v++)
        for (long i = 0; i < N_SLIDE_HEADS; i++, buf += HEAD_DIM) {
            memcpy(tmp, slide(v, i) + s * HEAD_DIM, SLOT);
            memcpy(slide(v, i) + s * HEAD_DIM, buf, SLOT);
            memcpy(buf, tmp, SLOT);
        }
}

static double block(const int *ids, long n, long pos, float *keep) {
    model_forward_block(ids + pos, n, pos, 1);
    double d = 0;
    const float *l = logits();
    for (long i = 0; i < VOCAB; i++) {
        double e = fabs((double)keep[i] - l[i]);
        if (!(e <= d)) d = e;
    }
    return d;
}

static int window(const char *fix) {
    static int ids[2 * MAX_IDS];
    static float first[VOCAB];
    static uint16_t edge[2 * N_SLIDE_HEADS * HEAD_DIM];
    static const long sizes[3] = {1, GPU_SMALL_BLOCK, UNIT_MAX};
    long n = read_ids(fix, "03", "ids", ids), pos = SLIDE_CAP, fail = 0;
    for (long i = n; i < 2 * MAX_IDS; i++) ids[i] = ids[1 + (i - 1) % (n - 1)];
    run(ids, 0, pos);
    char *old = malloc(2 * SLIDE_REGION);
    if (!old) return 1;
    memcpy(old, slot(CTX_K_SLIDE), SLIDE_REGION);
    memcpy(old + SLIDE_REGION, slot(CTX_V_SLIDE), SLIDE_REGION);
    model_forward_block(ids + pos, 1, pos, 1);
    long kept = SLIDING_WINDOW - 1, moved = base() == pos - kept;
    for (int v = 0; v < 2; v++)
        for (long i = 0; i < N_SLIDE_HEADS; i++)
            moved &= !memcmp(slide(v, i), old + v * SLIDE_REGION + SLIDE_HDR + i * SLIDE_HEAD + (SLIDE_CAP - kept) * SLOT, kept * SLOT);
    free(old);
    printf("slide at position %ld: base %ld, the %ld kept keys and values of %d sliding layers %s\n", pos, base(), kept, N_SLIDE_LAYERS,
           moved ? "moved intact" : "DIFFER");
    fail |= !moved;
    pos++;
    for (int t = 0; t < 3; t++) {
        long b = sizes[t], s = pos - base();
        model_forward_block(ids + pos, b, pos, 1);
        memcpy(first, logits(), sizeof first);
        fill(0, s - kept);
        fill(s + b, SLIDE_CAP);
        double same = block(ids, b, pos, first);
        for (long k = 0; k < 2 * N_SLIDE_HEADS * HEAD_DIM; k++) edge[k] = POISON;
        swap(s - kept, edge);
        double differ = block(ids, b, pos, first);
        swap(s - kept, edge);
        int ok = same == 0 && differ > 1e-3;
        printf("window %2ld tokens at %ld: positions up to %ld overwritten in the sliding layers change the logits by %g, position %ld by %g: %s\n",
               b, pos, pos - SLIDING_WINDOW, same, pos - kept, differ, ok ? "ok" : "FAIL");
        fail |= !ok;
        pos += b;
    }
    return (int)fail;
}

static int unit(void) {
    long L = UNIT_KEYS, keys = L + UNIT_MAX, cs = keys * HEAD_DIM, qf = UNIT_MAX * Q_DIM, fail = 0;
    float *Q = gpu_alloc((qf * 2 + qf * UNIT_SPLITS + qf) * 4 + 2 * N_KV_HEADS * cs * 2);
    if (!Q) return 1;
    float *O = Q + qf, *P = O + qf, *SM = P + qf * UNIT_SPLITS;
    _Float16 *KC = (_Float16 *)(SM + qf), *VC = KC + N_KV_HEADS * cs;
    for (long g = 0; g < N_KV_HEADS; g++)
        for (long c = 0; c < keys; c++) VC[g * cs + c * HEAD_DIM] = (_Float16)((g + 1) * c);
    for (int mode = 0; mode < 2; mode++) {
        long n = mode ? UNIT_MAX : GPU_SMALL_BLOCK, hg = N_HEADS / N_KV_HEADS, rbs = (hg * n + 31) / 32, kn = (L + n + 15) / 16;
        long sb = (kn + UNIT_SPLITS - 1) / UNIT_SPLITS, nb = (kn + sb - 1) / sb;
        uint32_t rows[7] = {n, nb, cs, N_KV_HEADS, L, sb, SLIDING_WINDOW}, prompt[5] = {n, L, cs, hg, SLIDING_WINDOW};
        void *rb[5] = {Q, KC, VC, P, SM}, *jb[3] = {P, SM, O}, *pb[4] = {Q, KC, VC, O};
        memset(O, 0, qf * 4);
        gpu_begin();
        if (mode ? gpu_attn_prompt_win(pb, prompt, (n + 31) / 32, N_HEADS)
                 : gpu_attn_rows16(rb, rows, rbs * nb, N_KV_HEADS) || (gpu_barrier(), gpu_attn_join(jb, rows, n * N_HEADS)))
            return 1;
        if (gpu_commit_wait()) return 1;
        double err = 0;
        for (long r = 0; r < n; r++)
            for (long h = 0; h < N_HEADS; h++) {
                long hi = L + r, lo = hi - SLIDING_WINDOW + 1;
                double sum = 0;
                for (long c = lo; c <= hi; c++) sum += (double)VC[h / hg * cs + c * HEAD_DIM];
                err = fmax(err, fabs(O[(r * N_HEADS + h) * HEAD_DIM] - sum / SLIDING_WINDOW));
            }
        printf("%s kernel, %ld queries after %ld keys, uniform attention over the last %d keys: largest error %.2g (one key more or less: %.1f)\n",
               mode ? "apw" : "ar16", n, L, SLIDING_WINDOW, err, UNIT_SHIFT);
        fail |= !(err < UNIT_TOL);
    }
    return (int)fail;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model dir> <fixtures dir> [fixture ...]\n", argv[0]);
        return 2;
    }
    if (model_load(argv[1], TEST_CTX, THREADS) || pool_init(THREADS) || model_gpu_init()) return 1;
    int fail = 0;
    for (int i = 3; i < argc; i++) fail |= fixture(argv[2], argv[i]);
    if (argc == 3) {
        fail = unit();
        fail |= fixture(argv[2], "01");
        fail |= fixture(argv[2], "02");
        fail |= fixture(argv[2], "03");
        fail |= window(argv[2]);
    }
    printf("%s %s\n", argc == 3 ? "forward" : "longtest", fail ? "FAIL" : "ok");
    return fail;
}
