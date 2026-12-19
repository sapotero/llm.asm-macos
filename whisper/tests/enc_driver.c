#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "../src/defs.h"

#define ROWS 20
#define RUNS 3

extern unsigned char g_enc[];
int model_load(const char *dir);
const float *model_encode(const int16_t *pcm, long n_samples, long frames);

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

static void *read_file(const char *dir, const char *name, const char *ext, long *size)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/%s%s", dir, name, ext);
    FILE *f = fopen(path, "rb");
    if (!f || fseek(f, 0, SEEK_END)) {
        fprintf(stderr, "error: %s\n", path);
        exit(1);
    }
    *size = ftell(f);
    rewind(f);
    char *buf = malloc(*size + 1);
    if (fread(buf, 1, *size, f) != (size_t)*size) {
        fprintf(stderr, "error: %s\n", path);
        exit(1);
    }
    fclose(f);
    buf[*size] = 0;
    return buf;
}

static const int16_t *wav_pcm(const unsigned char *wav, long size, long *n)
{
    uint16_t channels = 0, bits = 0;
    uint32_t rate = 0, len;
    for (long at = 12; at + 8 <= size; at += 8 + len + (len & 1)) {
        memcpy(&len, wav + at + 4, 4);
        if (len > size - at - 8)
            break;
        if (!memcmp(wav + at, "fmt ", 4) && len >= 16) {
            memcpy(&channels, wav + at + 10, 2);
            memcpy(&rate, wav + at + 12, 4);
            memcpy(&bits, wav + at + 22, 2);
        } else if (!memcmp(wav + at, "data", 4) && channels == 1 && rate == 16000 && bits == 16) {
            *n = len / 2;
            return (const int16_t *)(wav + at + 8);
        }
    }
    fprintf(stderr, "error: not a 16 kHz mono s16 wav\n");
    exit(1);
}

static void read_rows(const char *json, const char *key, long *rows)
{
    const char *p = strstr(json, key);
    p = p ? strchr(p, '[') : NULL;
    for (long i = 0; i < ROWS; i++) {
        char *end;
        rows[i] = p ? strtol(p + 1, &end, 10) : -1;
        if (!p || end == p + 1 || rows[i] < 0) {
            fprintf(stderr, "error: index.json %s\n", key);
            exit(1);
        }
        p = end;
    }
}

static double cosine(const float *a, const float *b, long n, double *maxdiff)
{
    double dot = 0, na = 0, nb = 0;
    for (long i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
        *maxdiff = fmax(*maxdiff, fabs((double)a[i] - b[i]));
    }
    return dot / sqrt(na * nb);
}

static double check(const float *got, long width, const long *rows, const float *ref, double *maxdiff)
{
    double worst = 1;
    for (long i = 0; i < ROWS; i++)
        worst = fmin(worst, cosine(got + rows[i] * width, ref + i * width, width, maxdiff));
    return worst;
}

static void profile(const char *nn, const int16_t *pcm, long n)
{
    long *prof = (long *)(g_enc + ENC_PROF), *split = (long *)(g_enc + ENC_SPLIT);
    model_encode(pcm, n, MAX_FRAMES);
    for (*split = 0; *split < 2; ++*split) {
        double best = 1e30, ms[EP_IDLE];
        for (int run = 0; run < RUNS; run++) {
            double t0 = now_ms();
            model_encode(pcm, n, MAX_FRAMES);
            double wall = now_ms() - t0;
            if (wall < best) {
                best = wall;
                for (int i = 0; i < EP_IDLE; i++)
                    ms[i] = prof[i] * 1e-6;
            }
        }
        double cpu = ms[EP_PCM] + ms[EP_NORM] + ms[EP_ENCODE];
        if (*split)
            printf("profile %s split: wall %.1f ms, attention %.1f (%.2f per block), mlp %.1f (%.2f per block)\n", nn, best,
                   ms[EP_ATTN], ms[EP_ATTN] / N_LAYERS, ms[EP_MLP], ms[EP_MLP] / N_LAYERS);
        else
            printf("profile %s (%.1f s): wall %.1f ms, pcm %.2f, mel %.2f, mel norm %.2f, conv stem %.1f, blocks %.1f (%.2f per block), "
                   "ln_post %.2f, cpu %.1f, gpu wait %.1f\n",
                   nn, n / 16000.0, best, ms[EP_PCM], ms[EP_MEL], ms[EP_NORM], ms[EP_STEM], ms[EP_BLOCKS], ms[EP_BLOCKS] / N_LAYERS,
                   ms[EP_POST], cpu, best - cpu);
    }
    *split = 0;
}

int main(int argc, char **argv)
{
    static const char *all[] = {"01", "02", "03", "04", "05", "06", "07"};
    int prof = argc > 1 && !strcmp(argv[1], "--profile");
    argv += prof, argc -= prof;
    if (argc < 3) {
        fprintf(stderr, "usage: %s [--profile] <model dir> <fixtures dir> [NN ...]\n", argv[0]);
        return 2;
    }
    const char *fix = argv[2], **cases = argc > 3 ? (const char **)argv + 3 : all;
    long n_cases = argc > 3 ? argc - 3 : 7, size, mel_rows[ROWS], enc_rows[ROWS];
    char *index = read_file(fix, "index", ".json", &size);
    read_rows(index, "\"mel_rows\"", mel_rows);
    read_rows(index, "\"enc_rows\"", enc_rows);

    double t0 = now_ms();
    if (model_load(argv[1]))
        return 1;
    printf("model load %.0f ms\n", now_ms() - t0);

    int ok = 1;
    for (long c = 0; c < n_cases; c++) {
        long n;
        const int16_t *pcm = wav_pcm(read_file(fix, cases[c], ".wav", &size), size, &n);
        if (prof) {
            profile(cases[c], pcm, n);
            continue;
        }
        const float *ref_mel = read_file(fix, cases[c], ".mel", &size);
        long mel_size = size;
        const float *ref_enc = read_file(fix, cases[c], ".enc", &size);
        if (mel_size != ROWS * N_MELS * 4 || size != ROWS * DIM * 4) {
            fprintf(stderr, "error: fixture %s size\n", cases[c]);
            return 1;
        }
        const float *enc = model_encode(pcm, n, MAX_FRAMES);
        const float *mel = *(const float **)(g_enc + ENC_MEL) + N_MELS;
        double mel_diff = 0, enc_diff = 0;
        double mel_cos = check(mel, N_MELS, mel_rows, ref_mel, &mel_diff), enc_cos = check(enc, DIM, enc_rows, ref_enc, &enc_diff);
        int pass = mel_cos >= 0.9999 && enc_cos >= 0.999;
        printf("%s %5.1f s: mel cos %.6f maxdiff %.5f, enc cos %.6f maxdiff %.4f %s\n", cases[c], n / 16000.0, mel_cos, mel_diff, enc_cos,
               enc_diff, pass ? "ok" : "FAIL");
        ok &= pass;
    }
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    printf("peak rss %.0f MB\n", ru.ru_maxrss / 1048576.0);
    if (!prof)
        printf("enctest %s\n", ok ? "ok" : "FAIL");
    return !ok;
}
