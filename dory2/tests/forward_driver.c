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
#define MAX_IDS 8192
#define REPLAY 4
#define SPLIT 77
#define SPLIT_TOL 0.05
#define SHARED 100
#define DRAFT 12

extern unsigned char g_ctx[];
int model_load(const char *dir, long ctx, long threads);
int pool_init(long threads);
int model_gpu_init(void);
long model_block_len(long remaining);
int model_forward_block(const int *tokens, long n, long pos, long want);
float *model_block_logits(void);

static void *slot(long off) { void *p; memcpy(&p, g_ctx + off, 8); return p; }
static float *logits(void) { return slot(CTX_LOGITS); }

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

static double maxdiff(const float *a, const float *b) {
    double d = 0;
    for (long i = 0; i < VOCAB; i++) {
        double e = fabs((double)a[i] - b[i]);
        if (!(e <= d)) d = e;
    }
    return d;
}

static void run(const int *ids, long from, long to, long block) {
    for (long i = from, b; i < to; i += b) {
        b = model_block_len(to - i);
        if (block && b > block) b = block;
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
    run(ids, 0, n, 0);
    double secs = now() - t0, dot = 0, na = 0, nb = 0;
    const float *l = logits();
    for (long i = 0; i < VOCAB; i++) dot += (double)l[i] * ref[i], na += (double)l[i] * l[i], nb += (double)ref[i] * ref[i];
    double cosine = dot / sqrt(na * nb);
    long a = argmax(l), b = argmax(ref), free_run = GREEDY, forced = 0;
    printf("logits %s: %ld tokens %.2f tok/s, cos %.6f maxdiff %.4f argmax %ld ref %ld top %.4f ref %.4f\n", nn, n, n / secs, cosine,
           maxdiff(l, ref), a, b, l[a], ref[b]);
    t0 = now();
    for (long i = 0; i < GREEDY; i++) {
        if (argmax(l) == want[i])
            forced++;
        else if (free_run == GREEDY)
            free_run = i;
        if (i + 1 < GREEDY) model_forward_block(&want[i], 1, n + i, 1);
    }
    printf("greedy %s: free-running %ld of %d, teacher-forced %ld of %d, decode %.2f tok/s\n", nn, free_run, GREEDY, forced, GREEDY,
           (GREEDY - 1) / (now() - t0));
    return !getenv("REPORT") && !(cosine >= MIN_COS && a == b && free_run == GREEDY && forced == GREEDY);
}

static void restore(const char *snap) {
    memcpy(slot(CTX_K_SLIDE), snap, SLIDE_REGION);
    memcpy(slot(CTX_V_SLIDE), snap + SLIDE_REGION, SLIDE_REGION);
}

static double draft(const int *want, long n, const char *snap, long blocks, long keep, double *rows) {
    static float row[VOCAB], next[2][VOCAB];
    const int *tail = want + GREEDY - 2;
    long at = n + (blocks - 1) * DRAFT + keep;
    restore(snap);
    for (long b = 0; b < blocks; b++) model_forward_block(want + b * DRAFT, DRAFT, n + b * DRAFT, 2);
    if (keep) memcpy(row, model_block_logits() + (keep - 1) * VOCAB, sizeof row);
    for (long i = 0; i < 2; i++) {
        model_forward_block(tail + i, 1, at + i, 1);
        memcpy(next[i], logits(), sizeof next[i]);
    }
    restore(snap);
    double d = 0;
    if (at > n) model_forward_block(want, at - n, n, 1);
    if (keep) *rows = fmax(*rows, maxdiff(row, logits()));
    for (long i = 0; i < 2; i++) {
        model_forward_block(tail + i, 1, at + i, 1);
        d = fmax(d, maxdiff(next[i], logits()));
    }
    return d;
}

static int state(const char *fix) {

    static int ids[MAX_IDS], want[MAX_IDS], other[SHARED + GREEDY];
    static float whole[VOCAB], step[REPLAY][VOCAB];
    long n = read_ids(fix, "03", "ids", ids);
    if (read_ids(fix, "03", "greedy", want) != GREEDY) return 1;
    char *snap = malloc(2 * SLIDE_REGION);
    if (!snap) return 1;
    run(ids, 0, n, 0);
    memcpy(whole, logits(), sizeof whole);
    run(ids, 0, n, SPLIT);
    double split = maxdiff(whole, logits());
    memcpy(whole, logits(), sizeof whole);
    memcpy(snap, slot(CTX_K_SLIDE), SLIDE_REGION);
    memcpy(snap + SLIDE_REGION, slot(CTX_V_SLIDE), SLIDE_REGION);
    for (long i = 0; i < REPLAY; i++) {
        model_forward_block(&want[i], 1, n + i, 1);
        memcpy(step[i], logits(), sizeof step[i]);
    }
    restore(snap);
    memset(logits(), 0, sizeof whole);    model_forward_block(&ids[n - 1], 1, n - 1, 1);
    double again = maxdiff(whole, logits());
    for (long i = 0; i < REPLAY; i++) {
        model_forward_block(&want[i], 1, n + i, 1);
        again = fmax(again, maxdiff(step[i], logits()));
    }
    double drafts = 0, rows = 0;
    for (long keep = 0; keep <= DRAFT; keep += 3)
        drafts = fmax(drafts, fmax(draft(want, n, snap, 1, keep, &rows), draft(want, n, snap, 2, keep, &rows)));
    memcpy(other, ids, SHARED * sizeof *ids);
    memcpy(other + SHARED, want, GREEDY * sizeof *want);
    run(other, 0, SHARED, 0);
    run(other, SHARED, SHARED + GREEDY, 0);
    memcpy(whole, logits(), sizeof whole);
    run(ids, 0, SHARED, 0);
    memcpy(snap, slot(CTX_K_SLIDE), SLIDE_REGION);
    memcpy(snap + SLIDE_REGION, slot(CTX_V_SLIDE), SLIDE_REGION);
    run(ids, SHARED, n, 0);
    restore(snap);
    free(snap);    run(other, SHARED, SHARED + GREEDY, 0);
    double shared = maxdiff(whole, logits());
    printf("state: %ld tokens in blocks of %d against one block, largest logit difference %.4g; snapshot after the prompt restored, "
           "last prompt token and %d tokens run again, largest logit difference %g; snapshot after %d shared tokens restored under "
           "another prompt's caches, %d other tokens against a cold run, largest logit difference %g; one and two draft blocks of %d with 0 "
           "to %d rows kept against one block, largest logit difference %.2g in the last kept row and %g in the 2 tokens after it\n",
           n, SPLIT, split, REPLAY, again, SHARED, GREEDY, shared, DRAFT, DRAFT, rows, drafts);
    return !(split <= SPLIT_TOL && again == 0 && shared == 0 && rows <= SPLIT_TOL && drafts == 0);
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
        fail |= fixture(argv[2], "01");
        fail |= fixture(argv[2], "02");
        fail |= fixture(argv[2], "03");
        fail |= state(argv[2]);
    }
    printf("forward loops %ld %s\n", *(long *)(g_ctx + CTX_LOOPS), fail ? "FAIL" : "ok");
    return fail;
}
