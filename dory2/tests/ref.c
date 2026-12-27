#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <time.h>

#include "../../glimmer/tools/gguf.h"

enum {
    GGUF_BF16 = 30, H = 3072, NVOC = 131072, FF = 12288, N_IN = 14, N_REC = 24, N_OUT = 14, NL = N_IN + N_REC + N_OUT, MAXK = 4,
    NH = 24, NKV = 8, HD = 128, KVD = NKV * HD, SK = 64, HK = 8, HV = 96, SV = 32, M = 3, KD = SK * HK, VD = SV * HV,
    CD = M * VD + (M + 1) * KD, CK = 4, NC = 256
};
#define EPS 1e-5f

typedef struct { const uint16_t *w; const float *b; } lin;
typedef struct {
    const float *norm, *A, *dt, *conv, *gnorm;
    lin gamma, beta, gate, ag, ad, au, up, down, q, k, v, o, z, a, b;
} layer;
typedef struct { float *kc, *vc, *conv, *S; } vstate;

static uint64_t n_used;
static char pattern[NL + 1];
static layer layers[NL];
static vstate vs[N_IN + MAXK * N_REC + N_OUT];
static lin embd, head, cond_up, cond_down, entry_gamma, entry_beta, exit_gate, input_mix, state_update;
static const float *norm_f, *entry_norm;
static float alpha[H], cond[MAXK][NC], *scores;
static int K = 2;

static const void *get(uint32_t type, uint64_t cols, uint64_t rows, int p, const char *name) {
    char full[64];
    if (p < 0) snprintf(full, sizeof full, "%s", name);
    else snprintf(full, sizeof full, "blk.%d.%s", p, name);
    const uint8_t *d = tensor(full, type, cols, rows);
    if (cols * (rows ? rows : 1) * (type == GGUF_BF16 ? 2 : 4) > (uint64_t)(gend - d))
        die("tensor %s data is outside the file, is the download complete?", full);
    n_used++;
    return d;
}

static lin mat(uint64_t in, uint64_t out, int p, const char *name) {
    char w[48];
    snprintf(w, sizeof w, "%s.weight", name);
    return (lin){get(GGUF_BF16, in, out, p, w), NULL};
}

static lin linear(uint64_t in, uint64_t out, int p, const char *name) {
    char b[48];
    snprintf(b, sizeof b, "%s.bias", name);
    lin l = mat(in, out, p, name);
    l.b = get(GGUF_F32, out, 0, p, b);
    return l;
}

static float silu(float x) { return x / (1.0f + expf(-x)); }
static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static float softplus(float x) { return x > 20.0f ? x : logf(1.0f + expf(x)); }

static float dot16(const uint16_t *w, const float *x, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    for (int i = 0; i < n; i += 16) {
        uint16x8_t a = vld1q_u16(w + i), b = vld1q_u16(w + i + 8);
        s0 = vfmaq_f32(s0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a), 16)), vld1q_f32(x + i));
        s1 = vfmaq_f32(s1, vreinterpretq_f32_u32(vshll_high_n_u16(a, 16)), vld1q_f32(x + i + 4));
        s2 = vfmaq_f32(s2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16)), vld1q_f32(x + i + 8));
        s3 = vfmaq_f32(s3, vreinterpretq_f32_u32(vshll_high_n_u16(b, 16)), vld1q_f32(x + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

static float dot(const float *a, const float *b, int n) {
    float s = 0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static void mv(float *y, lin l, const float *x, size_t in, size_t out) {
    size_t chunks = in * out >= 1 << 20 ? 64 : 1;
    dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        for (size_t r = c * out / chunks; r < (c + 1) * out / chunks; r++) y[r] = dot16(l.w + r * in, x, (int)in) + (l.b ? l.b[r] : 0.0f);
    });
}

static void rms(float *y, const float *x, const float *w, int n) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += (double)(x[i] * x[i]);
    float scale = 1.0f / sqrtf((float)(sum / n) + EPS);
    for (int i = 0; i < n; i++) y[i] = x[i] * scale * w[i];
}

static void load(void) {
    if (kv_u32("dory2.block_count") != NL || kv_u32("dory2.input_layer_count") != N_IN || kv_u32("dory2.recurrent_layer_count") != N_REC ||
        kv_u32("dory2.output_layer_count") != N_OUT || kv_u32("dory2.embedding_length") != H || kv_u32("dory2.ssm.householder_count") != M)
        die("GGUF metadata does not describe Dory2.0-4B");
    str pat = kv_str("dory2.layer_pattern");
    if (pat.n != NL) die("layer pattern has %llu layers, expected %d", (unsigned long long)pat.n, NL);
    memcpy(pattern, pat.p, NL);
    embd = mat(H, NVOC, -1, "token_embd");
    head = mat(H, NVOC, -1, "output");
    norm_f = get(GGUF_F32, H, 0, -1, "output_norm.weight");
    cond_up = linear(2 * NC, NC, -1, "loop_cond_up");
    cond_down = linear(NC, NC, -1, "loop_cond_down");
    entry_gamma = linear(NC, H, -1, "loop_entry_gamma");
    entry_beta = linear(NC, H, -1, "loop_entry_beta");
    exit_gate = linear(NC, H, -1, "loop_exit_gate");
    input_mix = linear(NC, H, -1, "loop_input_mix");
    state_update = linear(H, H, -1, "state_update");
    entry_norm = get(GGUF_F32, H, 0, -1, "loop_entry_norm.weight");
    const float *alpha_raw = get(GGUF_F32, H, 0, -1, "state_alpha.weight");
    for (int i = 0; i < H; i++) alpha[i] = softplus(alpha_raw[i]);
    for (int p = 0; p < NL; p++) {
        layer *L = &layers[p];
        L->norm = get(GGUF_F32, H, 0, p, "attn_norm.weight");
        if (p >= N_IN) {
            L->gamma = linear(NC, H, p, "loop_gamma");
            L->beta = linear(NC, H, p, "loop_beta");
            L->gate = linear(NC, H, p, "loop_gate");
            L->ag = linear(NC, NC, p, "loop_adapter_gate");
            L->ad = mat(H, NC, p, "loop_adapter_down");
            L->au = mat(NC, H, p, "loop_adapter_up");
        }
        if (pattern[p] == '-') {
            L->up = mat(H, FF, p, "ffn_up");
            L->down = mat(FF, H, p, "ffn_down");
        } else if (pattern[p] == '*') {
            L->q = mat(H, NH * HD, p, "attn_q");
            L->k = mat(H, KVD, p, "attn_k");
            L->v = mat(H, KVD, p, "attn_v");
            L->o = mat(NH * HD, H, p, "attn_output");
        } else if (pattern[p] == 'M') {
            L->q = mat(H, KD, p, "attn_q");
            L->k = mat(H, M * KD, p, "attn_k");
            L->v = mat(H, M * VD, p, "attn_v");
            L->z = mat(H, VD, p, "attn_gate");
            L->a = mat(H, HV, p, "ssm_alpha");
            L->b = mat(H, M * HV, p, "ssm_beta");
            L->A = get(GGUF_F32, HV, 0, p, "ssm_a");
            L->dt = get(GGUF_F32, HV, 0, p, "ssm_dt.bias");
            L->conv = get(GGUF_F32, CK, CD, p, "ssm_conv1d.weight");
            L->gnorm = get(GGUF_F32, VD, 0, p, "ssm_norm.weight");
            L->o = mat(VD, H, p, "ssm_out");
        } else {
            die("layer %d has unknown kind %c", p, pattern[p]);
        }
    }
    if (n_used != n_ti) die("GGUF has %llu tensors, the model uses %llu", (unsigned long long)n_ti, (unsigned long long)n_used);
    fprintf(stderr, "%llu tensors verified, pattern %s\n", (unsigned long long)n_used, pattern);
}

static void conditions(void) {
    for (int k = 0; k < K; k++) {
        float e[2 * NC], m[NC], val[2] = {(float)(k + 1) / K, (float)K / MAXK};
        for (int j = 0; j < 2; j++)
            for (int i = 0; i < NC / 2; i++) {
                float arg = 100.0f * val[j] * expf(-logf(100.0f) / (NC / 2) * i);
                e[j * NC + i] = cosf(arg);
                e[j * NC + NC / 2 + i] = sinf(arg);
            }
        mv(m, cond_up, e, 2 * NC, NC);
        for (int i = 0; i < NC; i++) m[i] = silu(m[i]);
        mv(cond[k], cond_down, m, NC, NC);
    }
}

static void mlp(float *y, const layer *L, const float *x) {
    float u[FF];
    mv(u, L->up, x, H, FF);
    for (int i = 0; i < FF; i++) u[i] = u[i] > 0 ? u[i] * u[i] : 0;
    mv(y, L->down, u, FF, H);
}

static void attn(float *y, const layer *L, vstate *s, const float *x, long pos) {
    float q[NH * HD], o[NH * HD];
    mv(q, L->q, x, H, NH * HD);
    mv(s->kc + pos * KVD, L->k, x, H, KVD);
    mv(s->vc + pos * KVD, L->v, x, H, KVD);
    memset(o, 0, sizeof o);
    for (int h = 0; h < NH; h++) {
        int off = h / (NH / NKV) * HD;
        float max = -INFINITY, sum = 0;
        for (long t = 0; t <= pos; t++) {
            scores[t] = dot(q + h * HD, s->kc + t * KVD + off, HD) / sqrtf(HD);
            if (scores[t] > max) max = scores[t];
        }
        for (long t = 0; t <= pos; t++) sum += scores[t] = expf(scores[t] - max);
        for (long t = 0; t <= pos; t++)
            for (int d = 0; d < HD; d++) o[h * HD + d] += scores[t] / sum * s->vc[t * KVD + off + d];
    }
    mv(y, L->o, o, NH * HD, H);
}

static void gdp(float *y, const layer *L, vstate *s, const float *x) {
    float mix[CD], z[VD], a[HV], b[M * HV], o[VD];
    float *kq = mix + M * VD, *q = kq + M * KD;
    mv(mix, L->v, x, H, M * VD);
    mv(kq, L->k, x, H, M * KD);
    mv(q, L->q, x, H, KD);
    mv(z, L->z, x, H, VD);
    mv(a, L->a, x, H, HV);
    mv(b, L->b, x, H, M * HV);
    for (int c = 0; c < CD; c++) {
        float *st = s->conv + c * (CK - 1), in = mix[c];
        const float *w = L->conv + c * CK;
        mix[c] = silu(w[0] * st[0] + w[1] * st[1] + w[2] * st[2] + w[3] * in);
        st[0] = st[1];
        st[1] = st[2];
        st[2] = in;
    }
    for (int i = 0; i < (M + 1) * HK; i++) {
        float scale = 1.0f / sqrtf(dot(kq + i * SK, kq + i * SK, SK) + 1e-6f);
        for (int d = 0; d < SK; d++) kq[i * SK + d] *= scale;
    }
    for (int h = 0; h < HV; h++) {
        float *S = s->S + h * SV * SK, decay = expf(softplus(a[h] + L->dt[h]) * L->A[h]);
        int key = h / (HV / HK) * SK;
        for (int i = 0; i < SV * SK; i++) S[i] *= decay;
        for (int j = 0; j < M; j++) {
            const float *k = kq + j * KD + key, *v = mix + j * VD + h * SV;
            float beta = sigmoid(b[j * HV + h]);
            for (int r = 0; r < SV; r++) {
                float d = (v[r] - dot(S + r * SK, k, SK)) * beta;
                for (int i = 0; i < SK; i++) S[r * SK + i] += k[i] * d;
            }
        }
        for (int r = 0; r < SV; r++) o[h * SV + r] = dot(S + r * SK, q + key, SK) / sqrtf(SK) * silu(z[h * SV + r]);
    }
    for (int i = 0; i < HK; i++) rms(o + i * (VD / HK), o + i * (VD / HK), L->gnorm + i * (VD / HK), VD / HK);
    mv(y, L->o, o, VD, H);
}

static void run_layer(float *h, int vl, int p, const float *c, long pos) {
    const layer *L = &layers[p];
    float x[H], y[H], t[H], r[NC], ag[NC];
    rms(x, h, L->norm, H);
    if (c) {
        mv(t, L->gamma, c, NC, H);
        mv(y, L->beta, c, NC, H);
        for (int i = 0; i < H; i++) x[i] = x[i] * (1.0f + t[i]) + y[i];
        mv(r, L->ad, x, H, NC);
        mv(ag, L->ag, c, NC, NC);
        for (int i = 0; i < NC; i++) r[i] *= ag[i];
        mv(t, L->au, r, NC, H);
        for (int i = 0; i < H; i++) x[i] += t[i];
    }
    if (pattern[p] == '-') mlp(y, L, x);
    else if (pattern[p] == '*') attn(y, L, &vs[vl], x, pos);
    else gdp(y, L, &vs[vl], x);
    if (c) {
        mv(t, L->gate, c, NC, H);
        for (int i = 0; i < H; i++) y[i] *= 1.0f + t[i];
    }
    for (int i = 0; i < H; i++) h[i] += y[i];
}

static void forward(int id, long pos, float *logits) {
    float h[H], hin[H], st[H], li[H], t[H], u[H], w[H];
    int vl = 0;
    for (int i = 0; i < H; i++) h[i] = bf16(embd.w[(size_t)id * H + i]);
    for (int p = 0; p < N_IN; p++) run_layer(h, vl++, p, NULL, pos);
    memcpy(hin, h, sizeof h);
    memcpy(st, h, sizeof h);
    for (int k = 0; k < K; k++) {
        const float *c = cond[k];
        for (int i = 0; i < H; i++) h[i] = li[i] = st[i] + hin[i];
        if (k) {
            rms(h, li, entry_norm, H);
            mv(t, entry_gamma, c, NC, H);
            mv(u, entry_beta, c, NC, H);
            mv(w, input_mix, c, NC, H);
            for (int i = 0; i < H; i++) h[i] = h[i] * (1.0f + t[i]) + u[i] + hin[i] * w[i];
        }
        for (int p = N_IN; p < N_IN + N_REC; p++) run_layer(h, vl++, p, c, pos);
        mv(t, state_update, li, H, H);
        mv(u, exit_gate, c, NC, H);
        for (int i = 0; i < H; i++) {
            float new_state = st[i] + sigmoid(t[i]) * alpha[i] * (h[i] - st[i]);
            st[i] += (new_state - st[i]) * (u[i] + (k == 0));
        }
    }
    for (int p = N_IN + N_REC; p < NL; p++) run_layer(st, vl++, p, cond[K - 1], pos);
    if (!logits) return;
    rms(t, st, norm_f, H);
    mv(logits, head, t, H, NVOC);
}

static long read_ids(const char *prefix, const char *ext, int **out) {
    char path[1024];
    snprintf(path, sizeof path, "%s.%s", prefix, ext);
    FILE *f = fopen(path, "r");
    if (!f) die("cannot open %s", path);
    long n = 0, cap = 0;
    int *ids = NULL, id;
    while (fscanf(f, "%d,", &id) == 1) {
        if (id < 0 || id >= NVOC) die("%s: token id %d is outside the vocabulary", path, id);
        if (n == cap && !(ids = realloc(ids, (size_t)(cap = cap * 2 + 256) * sizeof *ids))) die("out of memory");
        ids[n++] = id;
    }
    fclose(f);
    if (!n) die("%s has no token ids", path);
    *out = ids;
    return n;
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int argmax(const float *l) {
    int best = 0;
    for (int i = 1; i < NVOC; i++)
        if (l[i] > l[best]) best = i;
    return best;
}

int main(int argc, char **argv) {
    int n_gen = 32, mode = 0, ch, *ids, *want;
    while ((ch = getopt(argc, argv, "k:n:wc")) != -1) {
        if (ch == 'k') K = atoi(optarg);
        else if (ch == 'n') n_gen = atoi(optarg);
        else mode = ch;
    }
    if (argc - optind != 2 || K < 1 || K > MAXK || n_gen < 1 || mode == '?')
        die("usage: ref [-k loops 1..4] [-n tokens] [-w | -c] model.gguf fixture\n"
            "reads fixture.ids, prints the greedy ids; -w writes fixture.logits and fixture.greedy, -c compares with them");
    const char *prefix = argv[optind + 1];
    char path[1024];
    snprintf(path, sizeof path, "%s.logits", prefix);
    gguf_open(argv[optind]);
    load();
    conditions();
    long n = read_ids(prefix, "ids", &ids), ctx = n + n_gen;
    float *logits = malloc(NVOC * sizeof *logits), *ref = malloc(NVOC * sizeof *ref);
    int *gen = malloc((size_t)n_gen * sizeof *gen);
    scores = malloc((size_t)ctx * sizeof *scores);
    if (!logits || !ref || !gen || !scores) die("out of memory");
    for (int vl = 0; vl < N_IN + K * N_REC + N_OUT; vl++) {
        char kind = pattern[vl < N_IN ? vl : vl < N_IN + K * N_REC ? N_IN + (vl - N_IN) % N_REC : vl - (K - 1) * N_REC];
        vstate *s = &vs[vl];
        if (kind == '*' && (!(s->kc = calloc((size_t)ctx * KVD, 4)) || !(s->vc = calloc((size_t)ctx * KVD, 4)))) die("out of memory");
        if (kind == 'M' && (!(s->conv = calloc(CD * (CK - 1), 4)) || !(s->S = calloc(HV * SV * SK, 4)))) die("out of memory");
    }
    double t0 = now();
    for (long i = 0; i < n; i++) forward(ids[i], i, i == n - 1 ? logits : NULL);
    double t1 = now();
    int fail = 0;
    if (mode == 'w') {
        FILE *f = fopen(path, "wb");
        if (!f || fwrite(logits, sizeof *logits, NVOC, f) != NVOC || fclose(f)) die("cannot write %s", path);
    } else if (mode == 'c') {
        FILE *f = fopen(path, "rb");
        if (!f || fread(ref, sizeof *ref, NVOC, f) != NVOC) die("cannot read %s", path);
        fclose(f);
        float maxdiff = 0;
        double ab = 0, aa = 0, bb = 0;
        for (int i = 0; i < NVOC; i++) {
            maxdiff = fmaxf(maxdiff, fabsf(logits[i] - ref[i]));
            ab += (double)logits[i] * ref[i];
            aa += (double)logits[i] * logits[i];
            bb += (double)ref[i] * ref[i];
        }
        double cosine = ab / sqrt(aa * bb);
        fail = !(cosine >= 0.9995) || argmax(logits) != argmax(ref);
        fprintf(stderr, "logits cos %.6f maxdiff %.4f argmax %d ref %d\n", cosine, maxdiff, argmax(logits), argmax(ref));
    }
    for (int i = 0; i < n_gen; i++) {
        gen[i] = argmax(logits);
        if (i < n_gen - 1) forward(gen[i], n + i, logits);
    }
    double t2 = now();
    for (int i = 0; i < n_gen; i++) printf("%d%c", gen[i], i < n_gen - 1 ? ',' : '\n');
    if (mode == 'w') {
        snprintf(path, sizeof path, "%s.greedy", prefix);
        FILE *f = fopen(path, "w");
        if (!f) die("cannot write %s", path);
        for (int i = 0; i < n_gen; i++) fprintf(f, "%d%c", gen[i], i < n_gen - 1 ? ',' : '\n');
        if (fclose(f)) die("cannot write %s", path);
    } else if (mode == 'c') {
        long same = 0, nw = read_ids(prefix, "greedy", &want);
        for (long i = 0; i < nw && i < n_gen; i++) same += gen[i] == want[i];
        fail |= nw != n_gen || same != n_gen;
        fprintf(stderr, "greedy %ld of %d match\n", same, n_gen);
    }
    fprintf(stderr, "loops %d: prompt %ld tokens %.2f tok/s, decode %.2f tok/s%s\n", K, n, (double)n / (t1 - t0),
            n_gen > 1 ? (n_gen - 1) / (t2 - t1) : 0.0, mode == 'c' ? fail ? ", FAIL" : ", reftest ok" : "");
    return fail;
}
