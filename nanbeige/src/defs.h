#ifndef DEFS_H
#define DEFS_H

#include "../../lib/lib.h"

#define DIM 7168
#define N_LAYERS 52
#define VOCAB 166912
#define N_HEADS 56
#define N_KV_HEADS 8
#define HEAD_DIM 128
#define GROUP_HEADS 7
#define Q_DIM 7168
#define KV_DIM 1024
#define ROPE_HALF 64
#define ROPE_THETA 120000000
#define MLP_DIM 22016
#define MAX_CTX 262144
#define N_SHARDS 14
#define N_TENSORS 1203
#define MASK_BYTES 20864

#if HEAD_DIM != ATTN_HEAD_DIM || N_HEADS != N_KV_HEADS * GROUP_HEADS || GROUP_HEADS > ATTN_GROUP_HEADS
#error "attn.S and gpu.metal need 128-wide heads in groups of at most 8"
#endif

#define TOK_BOS 166100
#define TOK_EOS 166101
#define TOK_ENDOFTEXT 166102
#define STOP_BASE TOK_EOS
#define STOP_SPAN (TOK_ENDOFTEXT - TOK_EOS)
#define STOP_MASK ((1 << (TOK_EOS - STOP_BASE)) | (1 << (TOK_ENDOFTEXT - STOP_BASE)))

#define MODEL_NAME "Nanbeige"
#define DEFAULT_MODEL "models/nanbeige-4.3-33b"
#define PROMPT_TEMPLATE "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n"
#define TEMPLATE_HELP "<|im_start|>user...<|im_start|>assistant"
#define SLIDE_REGION 0

#define DEFAULT_MAX_NEW 256
#define DEFAULT_CTX 65536
#define DEFAULT_TEMP 1.0
#define DEFAULT_TOPP 0.95
#define DEFAULT_TOPK 20
#define DEFAULT_SEED 42
#define MAX_TOP_LOGPROBS 20

#define PREP_SIZE 65536
#define MAX_BLOCK 8
#define MIN_BLOCK 4
#define GPU_MIN_BLOCK 32
#define GPU_SMALL_BLOCK 8
#define GPU_MAX_BLOCK 2048
#define F32_REGION 0x400000
#define DRAFT_MAX (GPU_SMALL_BLOCK - 1)
#define DRAFT_MIN_MATCH 3
#define DRAFT_MAX_MATCH 32
#define DRAFT_BACKOFF 8
#define DRAFT_FAIL_MAX 6

#define CTX_SHARD 0
#define CTX_SHARD_LEN 112
#define CTX_EMB_W 224
#define CTX_EMB_S 232
#define CTX_EMB_B 240
#define CTX_HEAD_W 248
#define CTX_HEAD_S 256
#define CTX_HEAD_B 264
#define CTX_NORM 272
#define CTX_ROPE_FREQ 280
#define CTX_CTX 288
#define CTX_THREADS 296
#define CTX_TENSORS 304
#define CTX_ARENA 312
#define CTX_ARENA_SIZE 320
#define CTX_X 328
#define CTX_H 336
#define CTX_Q 344
#define CTX_K 352
#define CTX_V 360
#define CTX_ATT 368
#define CTX_MLP_A 376
#define CTX_MLP_B 384
#define CTX_LOGITS 392
#define CTX_PREP_X 400
#define CTX_PREP_ATT 408
#define CTX_PREP_MLP 416
#define CTX_K_CACHE 424
#define CTX_V_CACHE 432
#define CTX_KV_STRIDE 440
#define CTX_F32_NEXT 448
#define CTX_LAYERS 512

#define LR_ATTN_NORM 0
#define LR_FFN_NORM 8
#define LR_Q_W 16
#define LR_Q_S 24
#define LR_Q_B 32
#define LR_K_W 40
#define LR_K_S 48
#define LR_K_B 56
#define LR_V_W 64
#define LR_V_S 72
#define LR_V_B 80
#define LR_O_W 88
#define LR_O_S 96
#define LR_O_B 104
#define LR_GATE_W 112
#define LR_GATE_S 120
#define LR_GATE_B 128
#define LR_UP_W 136
#define LR_UP_S 144
#define LR_UP_B 152
#define LR_DOWN_W 160
#define LR_DOWN_S 168
#define LR_DOWN_B 176
#define LR_K_CACHE 184
#define LR_V_CACHE 192
#define LR_SIZE 256
#define CTX_SIZE (CTX_LAYERS + N_LAYERS * LR_SIZE)

#define PROF_EMBED 0
#define PROF_ROPE_TABLE 1
#define PROF_NORM 2
#define PROF_PREP 3
#define PROF_QKV 4
#define PROF_QKNORM_ROPE 5
#define PROF_KV_STORE 6
#define PROF_ATTENTION 7
#define PROF_O_PROJ 8
#define PROF_RESIDUAL 9
#define PROF_ROUTER 10
#define PROF_GATE_UP 11
#define PROF_SILU 12
#define PROF_DOWN 13
#define PROF_FINAL_NORM 14
#define PROF_LM_HEAD 15
#define PROF_SAMPLING 16
#define PROF_OUTPUT 17
#define PROF_OPS 18
#define PROF_LAST_TICK 0
#define PROF_LAST_WAIT 8
#define PROF_ELEMS 16
#define PROF_ENTRIES 32
#define PROF_ENTRY 32
#define PROF_ENTRY_SHIFT 5
#define PROF_TICKS 0
#define PROF_CALLS 8
#define PROF_WAIT 16
#define PROF_BYTES 24
#define PROF_ROUTER_BYTES 0
#define PROF_ROUTER_NAME "router"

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
