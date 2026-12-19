#ifndef DEFS_H
#define DEFS_H

#include "../../lib/lib.h"

#define DIM 2048
#define N_LAYERS 32
#define VOCAB 120818
#define N_HEADS 16
#define N_KV_HEADS 4
#define HEAD_DIM 128
#define GROUP_HEADS 4
#define Q_DIM 2048
#define KV_DIM 512
#define ROPE_HALF 64
#define ROPE_BASE 11158839.925
#define MLP_DIM 6144
#define MAX_CTX 8192
#define N_TENSORS 804
#define MASK_BYTES ((VOCAB + 7) / 8)

#if HEAD_DIM != ATTN_HEAD_DIM || N_HEADS != N_KV_HEADS * GROUP_HEADS || GROUP_HEADS > ATTN_GROUP_HEADS
#error "attn.S and gpu.metal need 128-wide heads in groups of at most 8"
#endif

#define TOK_EOS 120020
#define STOP_BASE TOK_EOS
#define STOP_SPAN 0
#define STOP_MASK 1

#define MODEL_NAME "Hy-MT3"
#define DEFAULT_MODEL "models/hy-mt3-1.8b"
#define PROMPT_TEMPLATE "<｜hy_begin▁of▁sentence｜><｜hy_User｜>%s<｜hy_Assistant｜>"
#define TEMPLATE_HELP "<｜hy_begin▁of▁sentence｜><｜hy_User｜>...<｜hy_Assistant｜>"
#define SLIDE_REGION 0

#define DEFAULT_MAX_NEW 256
#define DEFAULT_CTX 8192
#define DEFAULT_TEMP 0.7
#define DEFAULT_TOPP 0.8
#define DEFAULT_TOPK 20
#define DEFAULT_SEED 42
#define MAX_TOP_LOGPROBS 20

#define PREP_SIZE 32768
#define MAX_BLOCK 8
#define MIN_BLOCK 4
#define GPU_MIN_BLOCK 32
#define GPU_SMALL_BLOCK 8
#define GPU_MAX_BLOCK 2048
#define F32_REGION 0x100000

#define CTX_FILE 0
#define CTX_FILE_LEN 8
#define CTX_EMB_W 16
#define CTX_EMB_S 24
#define CTX_EMB_B 32
#define CTX_HEAD_W CTX_EMB_W
#define CTX_HEAD_B CTX_EMB_B
#define CTX_NORM 40
#define CTX_ROPE_FREQ 48
#define CTX_CTX 56
#define CTX_THREADS 64
#define CTX_TENSORS 72
#define CTX_ARENA 80
#define CTX_ARENA_SIZE 88
#define CTX_X 96
#define CTX_H 104
#define CTX_Q 112
#define CTX_K 120
#define CTX_V 128
#define CTX_ATT 136
#define CTX_MLP_A 144
#define CTX_MLP_B 152
#define CTX_LOGITS 160
#define CTX_PREP_X 168
#define CTX_PREP_ATT 176
#define CTX_PREP_MLP 184
#define CTX_K_CACHE 192
#define CTX_V_CACHE 200
#define CTX_KV_STRIDE 208
#define CTX_F32_NEXT 216
#define CTX_LAYERS 256

#define LR_ATTN_NORM 0
#define LR_FFN_NORM 8
#define LR_Q_NORM 16
#define LR_K_NORM 24
#define LR_Q_W 32
#define LR_Q_S 40
#define LR_Q_B 48
#define LR_K_W 56
#define LR_K_S 64
#define LR_K_B 72
#define LR_V_W 80
#define LR_V_S 88
#define LR_V_B 96
#define LR_O_W 104
#define LR_O_S 112
#define LR_O_B 120
#define LR_GATE_W 128
#define LR_GATE_S 136
#define LR_GATE_B 144
#define LR_UP_W 152
#define LR_UP_S 160
#define LR_UP_B 168
#define LR_DOWN_W 176
#define LR_DOWN_S 184
#define LR_DOWN_B 192
#define LR_K_CACHE 200
#define LR_V_CACHE 208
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
