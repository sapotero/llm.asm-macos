#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/defs.h"

int tok_load(const char *dir, long vocab);
long tok_encode(const uint8_t *text, long nbytes, int *ids, long max_ids);
long tok_bytes(int id, const uint8_t **bytes);

static int roundtrip(const uint8_t *text, long n, const int *ids, long k) {
    long pos = 0;
    for (long i = 0; i < k; i++) {
        const uint8_t *b;
        long len = tok_bytes(ids[i], &b);
        if (len <= 0 || pos + len > n || memcmp(text + pos, b, len))
            return 1;
        pos += len;
    }
    int tmp[1];
    if (pos != n || (k > 0 && tok_encode(text, n, k > 1 ? (int *)ids : tmp, k - 1) != -1))
        return 1;
    return 0;
}

int main(int argc, char **argv) {
    int rt = argc == 4 && !strcmp(argv[1], "--roundtrip");
    if (argc != 3 + rt) {
        fprintf(stderr, "usage: %s [--roundtrip] <model dir> <text file>\n", argv[0]);
        return 1;
    }
    argv += rt;
    FILE *f = fopen(argv[2], "rb");
    if (!f) {
        fprintf(stderr, "error: cannot open %s\n", argv[2]);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *text = malloc(n + 1);
    int *ids = malloc((n + 1) * sizeof(int));
    if (!text || !ids || fread(text, 1, n, f) != (size_t)n) {
        fprintf(stderr, "error: cannot read %s\n", argv[2]);
        return 1;
    }
    fclose(f);
    if (tok_load(argv[1], VOCAB))
        return 1;
    long k = tok_encode(text, n, ids, n + 1);
    if (k < 0) {
        fprintf(stderr, "error: tok_encode failed\n");
        return 1;
    }
    if (rt) {
        int *copy = malloc((k + 1) * sizeof(int));
        memcpy(copy, ids, k * sizeof(int));
        if (roundtrip(text, n, copy, k)) {
            printf("roundtrip FAIL\n");
            return 1;
        }
        printf("roundtrip ok\n");
        return 0;
    }
    for (long i = 0; i < k; i++)
        printf(i ? ",%d" : "%d", ids[i]);
    printf("\n");
    return 0;
}
