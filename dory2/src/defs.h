#ifndef DEFS_H
#define DEFS_H

#include "../../lib/lib.h"

#define DIM 3072
#define VOCAB 131072
#define N_IN 14
#define N_REC 24
#define N_OUT 14
#define N_LAYERS (N_IN + N_REC + N_OUT)
#define MAX_LOOPS 4
#define DEFAULT_LOOPS 2
#define MAX_VLAYERS (N_IN + MAX_LOOPS * N_REC + N_OUT)
#define LAYER_PATTERN "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"
#define N_HEADS 24
#define N_KV_HEADS 8
#define HEAD_DIM 128
#define KV_DIM (N_KV_HEADS * HEAD_DIM)
#define MLP_DIM 12288
#define COND_DIM 256
#define GDP_KEYS 512
#define GDP_STEPS 3
#define GDP_HEADS 96
#define GDP_GROUPS 8
#define GDP_MIX (GDP_STEPS * DIM + (GDP_STEPS + 1) * GDP_KEYS)
#define GDP_AB ((GDP_STEPS + 1) * GDP_HEADS)
#define GDP_STATE (DIM * 64 * 4)
#define CONV_TAPS 4
#define CONV_STATE (GDP_MIX * (CONV_TAPS - 1) * 4)
#define VSTATE (GDP_STATE + CONV_STATE)
#define MAX_GDP_VLAYERS 56
#define GDP_SPLIT 8
#define NORM_EPS 1e-5
#define MAX_CTX 262144
#define STATE_HDR 16384
#define STATE_POS 0
#define STATE_LOGITS_POS 8
#define STATE_ALT 16
#define STATE_DRAFT_N 24
#define STATE_DRAFT_POS 32
#define STATE_LOGITS STATE_HDR
#define STATE_LAYERS (STATE_HDR + VOCAB * 4)
#define SLIDE_REGION ((STATE_LAYERS + MAX_GDP_VLAYERS * VSTATE) / 2)
#define MASK_BYTES (VOCAB / 8)

#define STOP_BASE 2
#define STOP_SPAN 9
#define STOP_MASK (1 | (1 << STOP_SPAN))

#define MODEL_NAME "Dory2"
#define DEFAULT_MODEL "models/dory2.0-4b"
#define WEIGHTS_FILE "NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf"
#define SHARD_FILE "model-%05ld-of-00002.safetensors"
#define N_SHARDS 2
#define MAX_FILES (N_SHARDS + 1)
#define SIDE_BYTES (16 << 20)
#define PROMPT_TEMPLATE "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n"
#define TEMPLATE_HELP "<|im_start|>user...<|im_start|>assistant"
#define MODEL_FLAG "--loops"
#define MODEL_FLAG_VALUE _g_loops
#define MODEL_FLAG_HELP "  --loops <count>      Passes over the recurrent block, 1 to 4 (default: LOOPS or 2)\n"

#define DEFAULT_MAX_NEW 256
#define DEFAULT_CTX 262144
#define DEFAULT_TEMP 1.0
#define DEFAULT_TOPP 0.95
#define DEFAULT_TOPK 0
#define DEFAULT_SEED 42
#define MAX_TOP_LOGPROBS 20

#define DRAFT_MAX 31
#define DRAFT_MIN_MATCH 5
#define DRAFT_MAX_MATCH 32
#define DRAFT_BACKOFF 8
#define DRAFT_FAIL_MAX 6
#define SNAP_TAIL 6
#define SNAP_MARK 11
#define SNAP_SLOTS 9
#define GPU_MIN_BLOCK 32
#define GPU_MAX_BLOCK 2048

#define GGUF_MAGIC 0x46554747
#define GGUF_VERSION 3
#define GGUF_ALIGN 32
#define GGUF_F32 0
#define GGUF_BF16 30
#define GGUF_STRING 8
#define GGUF_ARRAY 9
#define GGUF_MAX_TYPE 12
#define GGUF_MAX_DIMS 4

#define CTX_CTX 0
#define CTX_THREADS 8
#define CTX_LOOPS 16
#define CTX_VLAYERS 24
#define CTX_FILE 32
#define CTX_FILE_SIZE (CTX_FILE + MAX_FILES * 8)
#define CTX_FILES (CTX_FILE_SIZE + MAX_FILES * 8)
#define CTX_ARENA (CTX_FILES + 8)
#define CTX_ARENA_SIZE (CTX_ARENA + 8)
#define CTX_LOGITS (CTX_ARENA + 16)
#define CTX_K_SLIDE (CTX_ARENA + 24)
#define CTX_V_SLIDE (CTX_ARENA + 32)
#define CTX_KV_STRIDE (CTX_ARENA + 40)
#define CTX_K_CACHE (CTX_ARENA + 48)
#define CTX_V_CACHE (CTX_ARENA + 56)
#define CTX_ZEROS (CTX_ARENA + 64)
#define CTX_IDENTITY (CTX_ARENA + 72)
#define CTX_CONSTS (CTX_ARENA + 80)
#define CTX_EMB (CTX_ARENA + 88)
#define CTX_HEAD (CTX_ARENA + 96)
#define CTX_NORM (CTX_ARENA + 104)
#define CTX_COND_UP (CTX_ARENA + 112)
#define CTX_COND_DOWN (CTX_ARENA + 128)
#define CTX_ENTRY_GAMMA (CTX_ARENA + 144)
#define CTX_ENTRY_BETA (CTX_ARENA + 160)
#define CTX_EXIT_GATE (CTX_ARENA + 176)
#define CTX_INPUT_MIX (CTX_ARENA + 192)
#define CTX_UPDATE (CTX_ARENA + 208)
#define CTX_ENTRY_NORM (CTX_ARENA + 224)
#define CTX_ALPHA (CTX_ARENA + 232)
#define CTX_SEAMS (CTX_ARENA + 240)
#define CTX_LAYERS (CTX_SEAMS + MAX_LOOPS * SM_SIZE)
#define CTX_VL (CTX_LAYERS + N_LAYERS * LR_SIZE)
#define CTX_SIZE (CTX_VL + MAX_VLAYERS * VR_SIZE)

#define SM_ENTRY_SCALE 0
#define SM_ENTRY_BIAS 8
#define SM_INPUT_MIX 16
#define SM_EXIT_SCALE 24
#define SM_FROM 32
#define SM_SIZE 40
#define SM_BYTES (4 * DIM * 4)

#define LR_NORM 0
#define LR_GAMMA 8
#define LR_BETA 24
#define LR_GATE 40
#define LR_ADAPTER_GATE 56
#define LR_ADAPTER_DOWN 72
#define LR_ADAPTER_UP 80
#define LR_UP 88
#define LR_DOWN 96
#define LR_Q 88
#define LR_K 96
#define LR_V 104
#define LR_O 112
#define LR_Z 120
#define LR_A 128
#define LR_B 136
#define LR_DECAY 144
#define LR_DT 152
#define LR_CONV 160
#define LR_GROUP_NORM 168
#define LR_SIZE 176

#define QW_W 0
#define QW_SCALE2 16
#define QW_SIZE 32
#define QW_TAG 3
#define QW_FP8 1
#define QW_FP4 2

#define VR_LR 0
#define VR_KIND 8
#define VR_RES 16
#define VR_SCALE 24
#define VR_BIAS 32
#define VR_GATE 40
#define VR_ADAPTER 48
#define VR_STATE 56
#define VR_STATE2 64
#define VR_ENTER 72
#define VR_EXIT 80
#define VR_SIZE 88
#define VC_BYTES ((3 * DIM + COND_DIM) * 4)
#define CONST_BYTES ((MAX_LOOPS * N_REC + N_OUT) * VC_BYTES + MAX_LOOPS * SM_BYTES)

#define GB_HIN 0
#define GB_H 8
#define GB_ST 16
#define GB_LI 24
#define GB_X 32
#define GB_Z 40
#define GB_O 48
#define GB_BIG 56
#define GB_K 64
#define GB_V 72
#define GB_AB 80
#define GB_R 88
#define GB_BUFS 12

#if HEAD_DIM != ATTN_HEAD_DIM || N_HEADS > ATTN_GROUP_HEADS * N_KV_HEADS || GDP_MIX > MLP_DIM || (CTX_SIZE & 7) || (SLIDE_REGION & 3)
#error "head width, shared block buffer or context layout do not match model.S"
#endif

#define PROF_EMBED 0
#define PROF_ENCODE 1
#define PROF_NORM 2
#define PROF_ADAPTER 3
#define PROF_MLP_UP 4
#define PROF_MLP_DOWN 5
#define PROF_QKV 6
#define PROF_KV_STORE 7
#define PROF_ATTN 8
#define PROF_O 9
#define PROF_GDP_PROJ 10
#define PROF_CONV 11
#define PROF_DELTA 12
#define PROF_GROUP_NORM 13
#define PROF_GDP_OUT 14
#define PROF_SEAM 15
#define PROF_HEAD 16
#define PROF_EMPTY 17
#define PROF_SAMPLING 18
#define PROF_OUTPUT 19
#define PROF_OPS 20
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
