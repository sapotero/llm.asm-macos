#ifndef DEFS_H
#define DEFS_H

#include "../../lib/lib.h"

#define DIM 6656
#define N_LAYERS 52
#define VOCAB 202048
#define N_HEADS 32
#define N_KV_HEADS 2
#define HEAD_DIM 128
#define Q_DIM 4096
#define KV_DIM 256
#define MLP_DIM 19968
#define ROPE_HALF 64
#define ROPE_THETA 500000
#define SLIDING_WINDOW 2048
#define GLOBAL_PERIOD 4
#define NORM_EPS 1e-5
#define POST_NORM_EPS 1e-8
#define LOGIT_SCALE 0.19611613513818404
#define LOGIT_SOFTCAP 20.0
#define MAX_CTX 262144
#define WEIGHT_GROUP 64
#define N_FULL_LAYERS (N_LAYERS / GLOBAL_PERIOD)
#define N_SLIDE_LAYERS (N_LAYERS - N_FULL_LAYERS)
#define SLIDE_CAP 4096
#define SLIDE_HDR 16384
#define SLIDE_REGION (SLIDE_HDR + N_SLIDE_LAYERS * N_KV_HEADS * SLIDE_CAP * HEAD_DIM * 2)
#define MASK_BYTES ((VOCAB + 7) / 8)

#define TOK_BOS 200000
#define TOK_EOS 200001
#define TOK_EOM 200007
#define TOK_EOT 200008
#define TOK_PAD 200018
#define TOK_START 200022
#define TOK_MESSAGE 200023
#define STOP_BASE TOK_EOS
#define STOP_SPAN (TOK_EOT - TOK_EOS)
#define STOP_MASK (1 | (1 << STOP_SPAN))

#define MODEL_NAME "Glimmer"
#define DEFAULT_MODEL "models/muse-glimmer-1.5-30b"
#define WEIGHTS_FILE "weights.asmbin"
#define WEIGHTS_MAGIC "GLIMMER2"
#define PROMPT_TEMPLATE "<|begin_of_text|><|start|>user<|message|>%s<|eot|><|start|>assistant"
#define TEMPLATE_HELP "<|begin_of_text|><|start|>user...<|start|>assistant"

#define DEFAULT_MAX_NEW 256
#define DEFAULT_CTX 131072
#define DEFAULT_TEMP 1.0
#define DEFAULT_TOPP 0.95
#define DEFAULT_TOPK 64
#define DEFAULT_SEED 42
#define MAX_TOP_LOGPROBS 20

#define GPU_MIN_BLOCK 32
#define GPU_SMALL_BLOCK 8
#define GPU_MAX_BLOCK 2048
#define DRAFT_MAX (GPU_SMALL_BLOCK - 1)
#define DRAFT_MIN_MATCH 3
#define DRAFT_MAX_MATCH 32
#define DRAFT_BACKOFF 8
#define DRAFT_FAIL_MAX 6

#define N_SHARDS 15
#define SHARD_LAYERS 4
#define N_GLOBAL 9
#define LR_TENSORS 38
#define FILE_ALIGN 16384
#define HDR_MAGIC 0
#define HDR_SIZE 8
#define HDR_SHARD 16
#define HDR_SHARD_LEN 136
#define HDR_GLOBAL 256
#define HDR_LAYERS 512
#define HDR_BYTES FILE_ALIGN

#define CTX_SHARD 0
#define CTX_SHARD_LEN 120
#define CTX_EMB_W 240
#define CTX_EMB_S 248
#define CTX_EMB_B 256
#define CTX_EMB_C 264
#define CTX_HEAD_W 272
#define CTX_HEAD_S 280
#define CTX_HEAD_B 288
#define CTX_HEAD_C 296
#define CTX_NORM 304
#define CTX_ROPE_FREQ 312
#define CTX_CTX 320
#define CTX_THREADS 328
#define CTX_FILE 336
#define CTX_FILE_SIZE 344
#define CTX_ARENA 352
#define CTX_ARENA_SIZE 360
#define CTX_K_CACHE 368
#define CTX_V_CACHE 376
#define CTX_KV_STRIDE 384
#define CTX_LOGITS 392
#define CTX_K_SLIDE 400
#define CTX_V_SLIDE 408
#define CTX_LAYERS 512

#define LR_ATTN_NORM 0
#define LR_POST_ATTN_NORM 8
#define LR_FFN_NORM 16
#define LR_POST_FFN_NORM 24
#define LR_Q_NORM 32
#define LR_K_NORM 40
#define LR_Q_W 48
#define LR_K_W 80
#define LR_V_W 112
#define LR_AGATE_W 144
#define LR_O_W 176
#define LR_GATE_W 208
#define LR_UP_W 240
#define LR_DOWN_W 272
#define LR_B 16
#define LR_C 24
#define LR_K_CACHE 304
#define LR_V_CACHE 312
#define LR_SIZE 320
#define CTX_SIZE (CTX_LAYERS + N_LAYERS * LR_SIZE)

#if HEAD_DIM != ATTN_HEAD_DIM || N_SHARDS * SHARD_LAYERS != N_LAYERS + 2 * SHARD_LAYERS || LR_TENSORS * 8 != LR_K_CACHE || \
    HDR_LAYERS + N_LAYERS * LR_TENSORS * 8 > HDR_BYTES
#error "head width, shard count, layer record or header size do not match the layout"
#endif
#if SLIDE_CAP < SLIDING_WINDOW - 1 + GPU_MAX_BLOCK || N_HEADS != 16 * N_KV_HEADS || GLOBAL_PERIOD != 4
#error "the sliding caches, the 16-head attention kernels or the layer pattern do not match model.S"
#endif

#define PROF_EMBED 0
#define PROF_SLIDE 1
#define PROF_ENCODE 2
#define PROF_PN 3
#define PROF_Q 4
#define PROF_K 5
#define PROF_V 6
#define PROF_AGATE 7
#define PROF_QN 8
#define PROF_ATTN_SLIDE 9
#define PROF_ATTN_FULL 10
#define PROF_GM 11
#define PROF_O 12
#define PROF_GATE_UP 13
#define PROF_SILU 14
#define PROF_DOWN 15
#define PROF_HEAD 16
#define PROF_CAP 17
#define PROF_EMPTY 18
#define PROF_SAMPLING 19
#define PROF_OUTPUT 20
#define PROF_OPS 21
#define PROF_LAST_TICK 0
#define PROF_ENTRIES 16
#define PROF_ENTRY 16
#define PROF_ENTRY_SHIFT 4

#ifdef __ASSEMBLER__
.macro prof_lap op
    adrp    x9, _pool_prof@PAGE
    ldr     x9, [x9, _pool_prof@PAGEOFF]
    cbz     x9, 1f
    mov     w0, #\op
    bl      _prof_lap
1:
.endm
#endif

#endif
