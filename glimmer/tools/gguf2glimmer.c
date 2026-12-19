#include <math.h>

#include "gguf.h"

static FILE *out;
static uint64_t pos, hdr[HDR_BYTES / 8];
static uint64_t blocks, m_seen, sc_seen, scale_not_f16, bias_not_f16, scale_not_bf16, bias_not_bf16;
static double max_err[2], max_steps[2], sum_steps[2];

static void emit(const void *p, uint64_t n) {
    if (fwrite(p, 1, n, out) != n) die("write failed");
    pos += n;
}

static uint64_t pad(void) {
    static const uint8_t zero[FILE_ALIGN];
    emit(zero, -pos & (FILE_ALIGN - 1));
    return pos;
}

static uint16_t bf16_down(float x) { uint32_t u; memcpy(&u, &x, 4); return (uint16_t)(u >> 16); }
static uint16_t f16_down(float x) { uint16_t u = f16_bits(x); return (uint16_t)(u - (fabsf(f16(u)) > fabsf(x))); }
static int low16(float x) { uint32_t u; memcpy(&u, &x, 4); return (u & 0xFFFF) != 0; }

static void fit(int half, float scale, float bias, uint16_t *hs, uint16_t *hb) {
    uint16_t (*down)(float) = half ? f16_down : bf16_down;
    float (*up)(uint16_t) = half ? f16 : bf16;
    double best = INFINITY;
    for (int i = 0; i < 2; i++) {
        uint16_t cs = down(scale) + i;
        double ds = (double)up(cs) - scale;
        for (int k = 0; k < 2; k++) {
            uint16_t cb = down((float)(bias - 7.5 * ds)) + k;
            double e0 = fabs((double)up(cb) - bias), e15 = fabs(15 * ds + up(cb) - bias), e = e0 > e15 ? e0 : e15;
            if (e < best) best = e, *hs = cs, *hb = cb;
        }
    }
    if (best > max_err[half]) max_err[half] = best;
    if (scale > 0) {
        sum_steps[half] += best / scale;
        if (best / scale > max_steps[half]) max_steps[half] = best / scale;
    }
}

static void block(const uint8_t *x, uint8_t *w, uint16_t *s, uint16_t *b, uint16_t *c) {
    uint8_t sc, m, sj, mj;
    q4k_scale_min(0, x + Q4K_SCALES, &sc, &m);
    for (int j = 1; j < 8; j++) {
        q4k_scale_min(j, x + Q4K_SCALES, &sj, &mj);
        if (sj != sc || mj != m) die("a block has unequal sub-block scales or mins, one scale per %d weights cannot hold it", Q4K_WEIGHTS);
    }
    float scale = q4k_half(x) * sc, bias = -q4k_half(x + 2) * m;
    uint16_t hs = 0, hb = 0;
    fit(0, scale, bias, &hs, &hb);
    for (int i = 0; i < Q4K_WEIGHTS / WEIGHT_GROUP; i++) s[i] = hs, b[i] = hb;
    fit(1, scale, bias, c, c + 1);
    for (int h = 0; h < 4; h++) {
        const uint8_t *q = x + Q4K_QS + h * 32;
        uint8_t *o = w + h * 32;
        for (int j = 0; j < 16; j++) {
            o[j] = (uint8_t)((q[2 * j] & 15) | (q[2 * j + 1] << 4));
            o[16 + j] = (uint8_t)((q[2 * j] >> 4) | (q[2 * j + 1] & 0xF0));
        }
    }
    blocks++;
    sc_seen |= 1ull << sc;
    m_seen |= 1ull << m;
    scale_not_f16 += (float)(_Float16)scale != scale;
    bias_not_f16 += (float)(_Float16)bias != bias;
    scale_not_bf16 += low16(scale);
    bias_not_bf16 += low16(bias);
}

static void emit_tensor(const char *name, const tspec *t, uint64_t *slot) {
    if (!t->rows) {
        *slot = pad();
        emit(tensor(name, GGUF_F32, t->cols, 0), t->cols * 4);
        return;
    }
    const uint8_t *src = tensor(name, GGUF_Q4_K, t->cols, t->rows);
    uint64_t nb = t->cols / Q4K_WEIGHTS, per = Q4K_WEIGHTS / WEIGHT_GROUP, groups = t->rows * nb * per;
    uint16_t *s = malloc(groups * 2), *b = malloc(groups * 2), *c = malloc(t->rows * nb * 4);
    uint8_t *w = malloc(t->cols / 2);
    if (t->cols % Q4K_WEIGHTS || !s || !b || !c || !w) die("tensor %s: row length %llu or memory", name, (unsigned long long)t->cols);
    slot[0] = pad();
    for (uint64_t r = 0; r < t->rows; r++) {
        for (uint64_t k = 0; k < nb; k++, src += Q4K_BYTES)
            block(src, w + k * (Q4K_WEIGHTS / 2), s + (r * nb + k) * per, b + (r * nb + k) * per, c + (r * nb + k) * 2);
        emit(w, t->cols / 2);
    }
    slot[1] = pad();
    emit(s, groups * 2);
    slot[2] = pad();
    emit(b, groups * 2);
    slot[3] = pad();
    emit(c, t->rows * nb * 4);
    free(s);
    free(b);
    free(c);
    free(w);
}

static void close_shard(uint64_t i) {
    uint64_t start = i ? hdr[HDR_SHARD / 8 + i - 1] + hdr[HDR_SHARD_LEN / 8 + i - 1] : 0;
    hdr[HDR_SHARD / 8 + i] = start;
    hdr[HDR_SHARD_LEN / 8 + i] = pad() - start;
    printf("shard %2llu of %d: %.2f GB written\n", (unsigned long long)i + 1, N_SHARDS, (double)pos / 1e9);
    fflush(stdout);
}

static int popcount_odd(uint64_t v) { return __builtin_popcountll(v & 0xAAAAAAAAAAAAAAAAull); }

int main(int argc, char **argv) {
    if (argc != 3) die("usage: gguf2glimmer model.gguf weights.asmbin");
    gguf_open(argv[1]);
    if (!eq(kv_str("general.architecture"), "muse-glimmer")) die("architecture is not muse-glimmer");
    if (kv_u32("muse-glimmer.block_count") != N_LAYERS || kv_u32("muse-glimmer.embedding_length") != DIM ||
        kv_u32("muse-glimmer.feed_forward_length") != MLP_DIM || kv_u32("muse-glimmer.attention.head_count") != N_HEADS ||
        kv_u32("muse-glimmer.attention.head_count_kv") != N_KV_HEADS || kv_u32("muse-glimmer.attention.key_length") != HEAD_DIM ||
        kv_u32("muse-glimmer.vocab_size") != VOCAB || n_ti != 3 + 14ull * N_LAYERS)
        die("model dimensions differ from src/defs.h");

    char tmp[4096], name[96];
    uint64_t head[2];
    FILE *old = fopen(argv[2], "rb");
    if (old && fread(head, 8, 2, old) == 2 && !memcmp(head, WEIGHTS_MAGIC, 8) && !fseek(old, 0, SEEK_END) && (uint64_t)ftell(old) == head[1])
        return 0;
    if (old) fclose(old);
    if ((size_t)snprintf(tmp, sizeof tmp, "%s.tmp", argv[2]) >= sizeof tmp) die("output path is too long");
    if (!(out = fopen(tmp, "wb"))) die("cannot create %s", tmp);
    setvbuf(out, NULL, _IOFBF, 1 << 22);
    emit(hdr, sizeof hdr);
    uint64_t *slot = hdr + HDR_GLOBAL / 8;
    for (int i = 0; i < 3; i++) {
        snprintf(name, sizeof name, "%s.weight", global_spec[i].name);
        emit_tensor(name, &global_spec[i], slot);
        slot += global_spec[i].rows ? 4 : 1;
        if (i != 1) close_shard(i / 2);
    }
    slot = hdr + HDR_LAYERS / 8;
    for (uint32_t l = 0; l < N_LAYERS; l++) {
        for (int i = 0; i < 14; i++) {
            snprintf(name, sizeof name, "blk.%u.%s.weight", l, layer_spec[i].name);
            emit_tensor(name, &layer_spec[i], slot);
            slot += layer_spec[i].rows ? 4 : 1;
        }
        if (l % SHARD_LAYERS == SHARD_LAYERS - 1) close_shard(2 + l / SHARD_LAYERS);
    }
    memcpy(hdr, WEIGHTS_MAGIC, 8);
    hdr[HDR_SIZE / 8] = pos;
    if (fseek(out, 0, SEEK_SET) || fwrite(hdr, 1, sizeof hdr, out) != sizeof hdr || fclose(out)) die("write failed");
    if (rename(tmp, argv[2])) die("cannot rename %s to %s", tmp, argv[2]);

    printf("blocks of 256 weights: %llu, all eight sub-block scales and mins equal in every block\n", (unsigned long long)blocks);
    printf("sc values mask 0x%llx, m values mask 0x%llx (%d distinct, %d of them odd)\n", (unsigned long long)sc_seen,
           (unsigned long long)m_seen, __builtin_popcountll(m_seen), popcount_odd(m_seen));
    printf("not exact in fp16: d*sc %llu, dmin*m %llu; not exact in bf16: d*sc %llu, dmin*m %llu\n", (unsigned long long)scale_not_f16,
           (unsigned long long)bias_not_f16, (unsigned long long)scale_not_bf16, (unsigned long long)bias_not_bf16);
    for (int h = 0; h < 2; h++)
        printf("%s scale and bias per %d weights: largest weight error %.3g, %.4f of a step at most, %.4f on average over blocks\n",
               h ? "fp16" : "bf16", h ? Q4K_WEIGHTS : WEIGHT_GROUP, max_err[h], max_steps[h], sum_steps[h] / (double)blocks);
    printf("wrote %s, %llu bytes\n", argv[2], (unsigned long long)pos);
    return 0;
}
