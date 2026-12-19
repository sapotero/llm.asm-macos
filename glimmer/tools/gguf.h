#ifndef GGUF_H
#define GGUF_H

#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../src/defs.h"

#define GGUF_F32 0
#define GGUF_Q4_K 12
#define Q4K_WEIGHTS 256
#define Q4K_BYTES 144
#define Q4K_SCALES 4
#define Q4K_QS 16

typedef struct { const char *p; uint64_t n; } str;
typedef struct { str key; uint32_t type; const uint8_t *val; } kvrec;
typedef struct { str name; uint32_t ndim; uint64_t dim[4]; uint32_t type; uint64_t off; } tinfo;
typedef struct { const char *name; uint64_t cols, rows; } tspec;

static const tspec global_spec[3] = {{"token_embd", DIM, VOCAB}, {"output", DIM, VOCAB}, {"output_norm", DIM, 0}};
static const tspec layer_spec[14] = {
    {"attn_norm", DIM, 0},    {"post_attention_norm", DIM, 0}, {"ffn_norm", DIM, 0},      {"post_ffw_norm", DIM, 0},
    {"attn_q_norm", HEAD_DIM, 0}, {"attn_k_norm", HEAD_DIM, 0},  {"attn_q", DIM, Q_DIM},    {"attn_k", DIM, KV_DIM},
    {"attn_v", DIM, KV_DIM},  {"attn_gate", DIM, Q_DIM},       {"attn_output", Q_DIM, DIM}, {"ffn_gate", DIM, MLP_DIM},
    {"ffn_up", DIM, MLP_DIM}, {"ffn_down", MLP_DIM, DIM}};

static const uint8_t *g, *gcur, *gend, *gdata;
static kvrec *kvs;
static tinfo *tis;
static uint64_t n_kv, n_ti;

static inline void die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "error: ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    exit(1);
}

static inline const uint8_t *map(const char *path, uint64_t *size) {
    struct stat st;
    int fd = open(path, O_RDONLY);
    if (fd < 0 || fstat(fd, &st)) die("cannot open %s", path);
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) die("cannot mmap %s", path);
    close(fd);
    *size = (uint64_t)st.st_size;
    return p;
}

static inline const uint8_t *take(uint64_t n) {
    if (n > (uint64_t)(gend - gcur)) die("GGUF header is truncated");
    const uint8_t *p = gcur;
    gcur += n;
    return p;
}

static inline uint32_t u32(void) { uint32_t v; memcpy(&v, take(4), 4); return v; }
static inline uint64_t u64(void) { uint64_t v; memcpy(&v, take(8), 8); return v; }
static inline str gstr(void) { str s; s.n = u64(); s.p = (const char *)take(s.n); return s; }
static inline int eq(str s, const char *z) { return s.n == strlen(z) && !memcmp(s.p, z, s.n); }

static inline void skip(uint32_t type) {
    static const uint8_t size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type > 12) die("unknown GGUF value type %u", type);
    if (type == 8) {
        gstr();
    } else if (type == 9) {
        uint32_t at = u32();
        uint64_t n = u64();
        if (at > 12) die("unknown GGUF array type %u", at);
        if (n > (uint64_t)(gend - gcur)) die("GGUF header is truncated");
        if (size[at]) take(n * size[at]);
        else for (uint64_t i = 0; i < n; i++) skip(at);
    } else {
        take(size[type]);
    }
}

static inline const uint8_t *kv(const char *key, uint32_t type) {
    for (uint64_t i = 0; i < n_kv; i++)
        if (eq(kvs[i].key, key)) {
            if (kvs[i].type != type) die("GGUF key %s has type %u, expected %u", key, kvs[i].type, type);
            return kvs[i].val;
        }
    die("GGUF key %s is missing", key);
    return NULL;
}

static inline uint32_t kv_u32(const char *key) { uint32_t v; memcpy(&v, kv(key, 4), 4); return v; }
static inline str kv_str(const char *key) { gcur = kv(key, 8); return gstr(); }

static inline void gguf_open(const char *path) {
    uint64_t size;
    g = map(path, &size);
    gend = g + size;
    gcur = g;
    if (memcmp(take(4), "GGUF", 4)) die("%s is not a GGUF file", path);
    uint32_t version = u32();
    if (version != 3) die("GGUF version %u, only 3 is supported", version);
    n_ti = u64();
    n_kv = u64();
    if (n_ti > size || n_kv > size) die("GGUF header is truncated");
    kvs = calloc(n_kv + 1, sizeof *kvs);
    tis = calloc(n_ti + 1, sizeof *tis);
    if (!kvs || !tis) die("out of memory");
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        kvs[i].key = gstr();
        kvs[i].type = u32();
        kvs[i].val = gcur;
        if (eq(kvs[i].key, "general.alignment") && kvs[i].type == 4) memcpy(&align, gcur, 4);
        skip(kvs[i].type);
    }
    for (uint64_t i = 0; i < n_ti; i++) {
        tis[i].name = gstr();
        tis[i].ndim = u32();
        if (tis[i].ndim > 4) die("tensor %.*s has %u dimensions", (int)tis[i].name.n, tis[i].name.p, tis[i].ndim);
        for (uint32_t d = 0; d < tis[i].ndim; d++) tis[i].dim[d] = u64();
        tis[i].type = u32();
        tis[i].off = u64();
    }
    if (!align) die("general.alignment is 0");
    uint64_t start = ((uint64_t)(gcur - g) + align - 1) / align * align;
    if (start > size) die("GGUF has no tensor data");
    gdata = g + start;
}

static inline const uint8_t *tensor(const char *name, uint32_t type, uint64_t cols, uint64_t rows) {
    for (uint64_t i = 0; i < n_ti; i++) {
        const tinfo *t = &tis[i];
        if (!eq(t->name, name)) continue;
        if (t->type != type) die("tensor %s has type %u, expected %u", name, t->type, type);
        if (t->ndim != (rows ? 2u : 1u) || t->dim[0] != cols || (rows && t->dim[1] != rows))
            die("tensor %s has shape [%llu, %llu], expected [%llu, %llu]", name, (unsigned long long)t->dim[0],
                (unsigned long long)t->dim[1], (unsigned long long)cols, (unsigned long long)rows);
        uint64_t size = type == GGUF_Q4_K ? rows * (cols / Q4K_WEIGHTS) * Q4K_BYTES : cols * 4;
        if (t->off > (uint64_t)(gend - gdata) || size > (uint64_t)(gend - gdata) - t->off)
            die("tensor %s data is outside the file, is the download complete?", name);
        return gdata + t->off;
    }
    die("tensor %s is missing", name);
    return NULL;
}

static inline void q4k_scale_min(int j, const uint8_t *q, uint8_t *sc, uint8_t *m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static inline float q4k_half(const uint8_t *p) { _Float16 h; memcpy(&h, p, 2); return (float)h; }
static inline float bf16(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
static inline float f16(uint16_t h) { _Float16 f; memcpy(&f, &h, 2); return (float)f; }
static inline uint16_t f16_bits(float x) { _Float16 f = (_Float16)x; uint16_t h; memcpy(&h, &f, 2); return h; }

#endif
