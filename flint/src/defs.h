#ifndef DEFS_H
#define DEFS_H

#include "../../lib/lib.h"

#define DIM 2048
#define N_LAYERS 49
#define VOCAB 150144
#define N_HEADS 32
#define N_KV_HEADS 4
#define HEAD_DIM 128
#define Q_DIM 4096
#define KV_DIM 512
#define ROPE_HALF 64
#define WINDOW 513
#define SLIDE_SLOTS 1026
#define MLP_DIM 6144
#define N_EXPERTS 256
#define TOP_EXPERTS 6
#define EXPERT_DIM 512
#define SHARED_DIM 1024
#define MAX_CTX 262144
#define N_SHARDS 5
#define N_TENSORS 1751
#define N_FULL_LAYERS 14
#define N_SLIDE_LAYERS 35
#define N_DENSE_LAYERS 2
#define FULL_LAYER_MASK 0x1222222222223
#define MASK_BYTES 18768

#if HEAD_DIM != ATTN_HEAD_DIM || N_HEADS / N_KV_HEADS != ATTN_GROUP_HEADS
#error "attn.S and gpu.metal need 128-wide heads in groups of 8"
#endif

#define TOK_BOS 150000
#define TOK_EOS 150001
#define TOK_USER 150003
#define TOK_ASSISTANT 150004
#define TOK_OBSERVATION 150005
#define TOK_DEVELOPER 150018
#define STOP_BASE TOK_BOS
#define STOP_SPAN (TOK_DEVELOPER - TOK_BOS)
#define STOP_MASK ((1 << (TOK_EOS - TOK_BOS)) | (1 << (TOK_USER - TOK_BOS)) | (1 << (TOK_OBSERVATION - TOK_BOS)) | (1 << (TOK_DEVELOPER - TOK_BOS)))

#define MODEL_NAME "Flint"
#define DEFAULT_MODEL "models/flint-v1.1"
#define PROMPT_TEMPLATE "<|user|>%s<|assistant|>"
#define TEMPLATE_HELP "<|user|>...<|assistant|>"
#define SLIDE_REGION (N_SLIDE_LAYERS * N_KV_HEADS * SLIDE_SLOTS * HEAD_DIM * 2)

#define DEFAULT_MAX_NEW 256
#define DEFAULT_CTX 131072
#define DEFAULT_TEMP 1.0
#define DEFAULT_TOPP 0.95
#define DEFAULT_TOPK 20
#define DEFAULT_SEED 42
#define MAX_TOP_LOGPROBS 20

#define PREP_SIZE 32768
#define MAX_BLOCK 8
#define MIN_BLOCK 4
#define GPU_MIN_BLOCK 32
#define GPU_MAX_BLOCK 2048
#define F32_REGION 0x100000

#define CTX_SHARD 0
#define CTX_SHARD_LEN 40
#define CTX_EMB_W 80
#define CTX_EMB_S 88
#define CTX_EMB_B 96
#define CTX_HEAD_W 104
#define CTX_HEAD_S 112
#define CTX_HEAD_B 120
#define CTX_NORM 128
#define CTX_ROPE_FREQ 136
#define CTX_CTX 144
#define CTX_THREADS 152
#define CTX_TENSORS 160
#define CTX_ARENA 168
#define CTX_ARENA_SIZE 176
#define CTX_X 184
#define CTX_H 192
#define CTX_Q 200
#define CTX_K 208
#define CTX_V 216
#define CTX_ATT 224
#define CTX_MLP_A 232
#define CTX_MLP_B 240
#define CTX_EXP_A 248
#define CTX_EXP_B 256
#define CTX_EXP_OUT 264
#define CTX_ROUTER 272
#define CTX_TOP_IDX 280
#define CTX_TOP_W 288
#define CTX_LOGITS 296
#define CTX_PREP_X 304
#define CTX_PREP_ATT 312
#define CTX_PREP_MLP 320
#define CTX_PREP_EXP 328
#define CTX_K_FULL 336
#define CTX_V_FULL 344
#define CTX_K_SLIDE 352
#define CTX_V_SLIDE 360
#define CTX_F32_NEXT 384
#define CTX_LAYERS 512

#define LR_ATTN_NORM 0
#define LR_FFN_NORM 8
#define LR_Q_NORM 16
#define LR_K_NORM 24
#define LR_SINKS 32
#define LR_Q_W 40
#define LR_Q_S 48
#define LR_Q_B 56
#define LR_K_W 64
#define LR_K_S 72
#define LR_K_B 80
#define LR_V_W 88
#define LR_V_S 96
#define LR_V_B 104
#define LR_O_W 112
#define LR_O_S 120
#define LR_O_B 128
#define LR_GATE_W 136
#define LR_GATE_S 144
#define LR_GATE_B 152
#define LR_UP_W 160
#define LR_UP_S 168
#define LR_UP_B 176
#define LR_DOWN_W 184
#define LR_DOWN_S 192
#define LR_DOWN_B 200
#define LR_SH_GATE_W 208
#define LR_SH_GATE_S 216
#define LR_SH_GATE_B 224
#define LR_SH_UP_W 232
#define LR_SH_UP_S 240
#define LR_SH_UP_B 248
#define LR_SH_DOWN_W 256
#define LR_SH_DOWN_S 264
#define LR_SH_DOWN_B 272
#define LR_ROUTER 280
#define LR_FULL 288
#define LR_MOE 296
#define LR_K_CACHE 304
#define LR_V_CACHE 312
#define LR_KV_STRIDE 320
#define LR_SIZE 384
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
#define PROF_ROUTER_BYTES (N_EXPERTS * DIM * 2)
#define PROF_ROUTER_NAME "router+top6"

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
