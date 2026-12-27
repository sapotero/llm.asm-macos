#include "defs.h"

#define SCALE_BITS 0x3DB504F3
#define KV_SLOT_SHIFT 8
#define CH_STAR 42
#define CH_M 77
#define FRAME 112
#define MB_SCALE 1
#define MB_RELU2 2
#define MB_ADD 4
#define MM_PROMPT 4
#define SE_SUM 0
#define SE_MIX 1
#define SE_UPDATE 2
#define SPLIT_SHIFT 6
#define SPLIT_KEYS (1 << SPLIT_SHIFT)
#define SPLIT_MAX 1024
#define SPLIT_SUMS (N_HEADS * SPLIT_MAX * HEAD_DIM * 4)

#define GB_ON 96
#define GB_TOKENS 104
#define GB_WANT 112
#define GB_PAR 120
#define GB_ARG 152
#define GB_XPRE 232
#define GB_ABPRE 240
#define GB_SIN 248
#define GB_SOUT 256
#define GB_SX 264
#define GB_LOGITS 272
#define GB_STASH 280
#define GB_ALT 288
#define GB_ROLL 296
#define GB_N 304
#define GB_SIZE 312
#define DRAFT_ROWS (DRAFT_MAX + 1)
#define STASH_AB (DRAFT_ROWS * MLP_DIM * 4)
#define STASH_LAYER (STASH_AB + DRAFT_ROWS * GDP_AB * 4)
#define STASH_BYTES (MAX_GDP_VLAYERS * STASH_LAYER)
#define DRAFT_BYTES (DRAFT_ROWS * VOCAB * 4 + STASH_BYTES + 2 * SLIDE_REGION)

#if HEAD_DIM * 2 != 1 << KV_SLOT_SHIFT || GB_BUFS * 8 != GB_ON || N_KV_HEADS != 8 || QW_FP8 != 1 || QW_FP4 != 2 || QW_TAG >= MM_PROMPT || SPLIT_SUMS + N_HEADS * SPLIT_MAX * 8 > MLP_DIM * 4 * GPU_MAX_BLOCK
#error "cache slot size or block buffer count do not match model.S"
#endif

    .globl  _g_cancel
.zerofill __DATA,__bss,_g_cancel,4,2
.zerofill __DATA,__bss,gb,GB_SIZE,4

    .text

.macro mov32 reg, val
    movz    \reg, #((\val) & 0xffff)
    movk    \reg, #(((\val) >> 16) & 0xffff), lsl #16
.endm

.macro gcall fn
    bl      \fn
    cbnz    w0, gpu_fail
.endm

.macro stage op
    mov     w0, #\op
    bl      gb_stage
.endm

.macro mm rows, indim, xs, os, flags
    mov32   x4, \rows
    mov32   x5, \indim
    mov32   x6, \xs
    mov32   x7, \os
    mov     x8, \flags
    gcall   gb_mm
.endm

.macro project wofs, ob, oofs, rows, os
    ldr     x0, [x24, #\wofs]
    mov     x1, #0
    ldr     x2, [x19, #GB_X]
    ldr     x3, [x19, #\ob]
    mov32   x9, \oofs
    add     x3, x3, x9
    mm      \rows, DIM, DIM, \os, #0
.endm

.macro output wofs, xb, indim
    ldr     x0, [x24, #\wofs]
    ldr     x1, [x20, #VR_GATE]
    ldr     x2, [x19, #\xb]
    mov     x3, x25
    mm      DIM, \indim, \indim, DIM, x27
.endm

    .globl  _model_forward
    .p2align 4
_model_forward:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     w0, [sp, #16]
    mov     x3, x2
    mov     x2, x1
    add     x0, sp, #16
    mov     x1, #1
    bl      _model_forward_block
    ldp     x29, x30, [sp], #32
    ret

    .globl  _model_forward_block
    .p2align 4
_model_forward_block:
    load_address x9, gb
    ldr     x8, [x9, #GB_ON]
    cbnz    x8, gpu_layers
    load_address x1, msg_no_gpu
    b       fail

    .globl  _model_block_logits
    .p2align 4
_model_block_logits:
    load_address x9, gb
    ldr     x0, [x9, #GB_LOGITS]
    ret

    .globl  _model_block_len
    .p2align 4
_model_block_len:
    mov     x9, #GPU_MAX_BLOCK
    cmp     x0, x9
    csel    x0, x0, x9, lo
    ret

    .globl  _model_gpu_init
    .p2align 4
_model_gpu_init:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    bl      _load_gpu_init
    cbnz    w0, Lmgi_ret
    load_address x19, gb_sizes
    mov     x0, #0
    mov     x9, #0
Lmgi_sum:
    ldr     x10, [x19, x9, lsl #3]
    add     x0, x0, x10
    add     x9, x9, #1
    cmp     x9, #GB_BUFS
    b.lo    Lmgi_sum
    mov     x9, #GPU_MAX_BLOCK
    mul     x0, x0, x9
    bl      _gpu_alloc
    cbz     x0, Lmgi_nomem
    load_address x20, gb
    mov     x9, #0
    mov     x11, #GPU_MAX_BLOCK
Lmgi_carve:
    str     x0, [x20, x9, lsl #3]
    ldr     x10, [x19, x9, lsl #3]
    madd    x0, x10, x11, x0
    add     x9, x9, #1
    cmp     x9, #GB_BUFS
    b.lo    Lmgi_carve
    mov32   x0, DRAFT_BYTES
    bl      _gpu_alloc
    cbz     x0, Lmgi_nomem
    str     x0, [x20, #GB_LOGITS]
    mov32   x9, DRAFT_ROWS * VOCAB * 4
    add     x0, x0, x9
    str     x0, [x20, #GB_STASH]
    mov32   x9, STASH_BYTES
    add     x0, x0, x9
    load_address x9, _g_ctx
    ldr     x9, [x9, #CTX_K_SLIDE]
    sub     x0, x0, x9
    str     x0, [x20, #GB_ALT]
    mov     x8, #1
    str     x8, [x20, #GB_ON]
    mov     w0, #0
    b       Lmgi_ret
Lmgi_nomem:
    mov     w0, #FD_STDERR
    load_address x1, msg_gpu_nomem
    bl      _dprintf
    mov     w0, #1
Lmgi_ret:
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .p2align 4
gb_mm:
    mov     x11, x22
gb_mm_cols:
    add     x9, x19, #GB_ARG
    ldr     x10, [x28, #CTX_ZEROS]
    cmp     x1, #0
    csel    x10, x10, x1, eq
    add     x1, x19, #GB_PAR
    stp     w4, w5, [x1]
    stp     w6, w7, [x1, #8]
    stp     w11, w8, [x1, #16]
    str     w5, [x1, #24]
    ands    x12, x0, #QW_TAG
    b.ne    Lmm_quant
    stp     x0, x10, [x9]
    stp     x2, x3, [x9, #16]
    b       Lmm_grid
Lmm_quant:
    bic     x0, x0, #QW_TAG
    ldp     x13, x14, [x0, #QW_W]
    ldr     w15, [x0, #QW_SCALE2]
    str     w15, [x1, #28]
    stp     x13, x14, [x9]
    stp     x10, x2, [x9, #16]
    str     x3, [x9, #32]
Lmm_grid:
    mov     x0, x9
    cmp     x11, #1
    b.eq    Lmm_one
    add     x2, x4, #63
    lsr     x2, x2, #6
    add     x3, x11, #31
    lsr     x3, x3, #5
    cmp     x11, #DRAFT_ROWS
    b.ls    Lmm_passes
    add     x2, x4, #31
    lsr     x2, x2, #5
    add     x3, x11, #47
    mov     x13, #48
    udiv    x3, x3, x13
    orr     x12, x12, #MM_PROMPT
Lmm_passes:
    and     w13, w8, #(MB_ADD | MB_RELU2)
    cmp     w13, #MB_ADD
    mov     w13, #(MLP_DIM / 2)
    ccmp    w5, w13, #0, eq
    b.hi    Lmm_halves
Lmm_block:
    tbnz    x12, #2, Lmm_prompt
    cbz     x12, Lmm_bf16
    cmp     x12, #QW_FP8
    b.ne    Lmm_fp4
    b       _gpu_matmul_fp8
Lmm_bf16:
    b       _gpu_matmul_bf16
Lmm_fp4:
    b       _gpu_matmul_fp4
Lmm_prompt:
    tbnz    x12, #0, Lmm_fp8_prompt
    tbnz    x12, #1, Lmm_fp4_prompt
    b       _gpu_matmul_bf16_prompt
Lmm_fp8_prompt:
    b       _gpu_matmul_fp8_prompt
Lmm_fp4_prompt:
    b       _gpu_matmul_fp4_prompt
Lmm_one:
    add     x2, x4, #7
    lsr     x2, x2, #3
    cbz     x12, Lmm_bf16_one
    cmp     x12, #QW_FP8
    b.ne    Lmm_fp4_one
    b       _gpu_matvec_fp8
Lmm_bf16_one:
    b       _gpu_matvec_bf16
Lmm_fp4_one:
    b       _gpu_matvec_fp4
Lmm_halves:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x2, x3, [sp, #16]
    stp     x5, x12, [sp, #32]
    lsr     w8, w5, #1
    str     w8, [x1, #4]
    bl      Lmm_block
    cbnz    w0, Lmm_halves_ret
    bl      _gpu_barrier
    ldp     x5, x12, [sp, #32]
    add     x0, x19, #GB_ARG
    add     x1, x19, #GB_PAR
    and     x15, x12, #QW_TAG
    ldr     x9, [x0]
    lsr     x13, x5, x15
    add     x9, x9, x13
    str     x9, [x0]
    add     x14, x0, #16
    cbz     x15, Lmm_halves_x
    ldr     x9, [x0, #8]
    mov     x13, #7
    sub     x13, x13, x15
    lsr     x13, x5, x13
    add     x9, x9, x13
    str     x9, [x0, #8]
    add     x14, x0, #24
Lmm_halves_x:
    ldr     x9, [x14]
    add     x9, x9, x5, lsl #1
    str     x9, [x14]
    ldp     x2, x3, [sp, #16]
    bl      Lmm_block
Lmm_halves_ret:
    ldp     x29, x30, [sp], #48
    ret

    .p2align 4
gb_gn:
    add     x9, x19, #GB_ARG
    stp     x0, x1, [x9]
    stp     x2, x3, [x9, #16]
    add     x1, x19, #GB_PAR
    stp     w4, w5, [x1]
    load_address x10, norm_eps
    ldr     w10, [x10]
    str     w10, [x1, #8]
    mov     x0, x9
    mov     x2, x6
    b       _gpu_groupnorm

    .p2align 4
gb_store:
    add     x0, x19, #GB_ARG
    ldr     x8, [x19, #GB_Z]
    ldr     x9, [x19, #GB_K]
    stp     x8, x9, [x0]
    ldr     x8, [x19, #GB_V]
    ldr     x9, [x28, #CTX_IDENTITY]
    stp     x8, x9, [x0, #16]
    ldp     x8, x9, [x20, #VR_STATE]
    add     x8, x8, x23, lsl #KV_SLOT_SHIFT
    add     x9, x9, x23, lsl #KV_SLOT_SHIFT
    stp     x8, x9, [x0, #32]
    add     x1, x19, #GB_PAR
    mov     w8, #N_HEADS
    mov     w9, #N_KV_HEADS
    stp     w8, w9, [x1]
    ldr     x9, [x28, #CTX_KV_STRIDE]
    lsr     x9, x9, #1
    mov32   w10, SCALE_BITS
    stp     w9, w10, [x1, #8]
    mov     x2, #(N_HEADS + 2 * N_KV_HEADS)
    mov     x3, x22
    b       _gpu_rope_rows

    .p2align 4
gb_attn:
    add     x0, x19, #GB_ARG
    ldr     x8, [x19, #GB_Z]
    ldr     x9, [x20, #VR_STATE]
    stp     x8, x9, [x0]
    ldr     x8, [x20, #VR_STATE2]
    ldr     x9, [x19, #GB_O]
    stp     x8, x9, [x0, #16]
    add     x1, x19, #GB_PAR
    stp     w22, w23, [x1]
    ldr     x9, [x28, #CTX_KV_STRIDE]
    lsr     x9, x9, #1
    mov     w10, #(N_HEADS / N_KV_HEADS)
    stp     w9, w10, [x1, #8]
    add     x2, x22, #31
    lsr     x2, x2, #5
    mov     x3, #N_HEADS
    b       _gpu_attn_prompt

    .p2align 4
gb_split:
    add     x0, x19, #GB_ARG
    ldr     x8, [x19, #GB_Z]
    ldr     x9, [x20, #VR_STATE]
    stp     x8, x9, [x0]
    ldr     x8, [x20, #VR_STATE2]
    ldr     x9, [x19, #GB_BIG]
    stp     x8, x9, [x0, #16]
    mov32   x10, SPLIT_SUMS
    add     x9, x9, x10
    str     x9, [x0, #32]
    add     x1, x19, #GB_PAR
    add     x8, x23, #1
    add     x2, x8, #(SPLIT_KEYS - 1)
    lsr     x2, x2, #SPLIT_SHIFT
    mov     x9, #SPLIT_MAX
    cmp     x2, x9
    csel    x2, x2, x9, lo
    stp     w8, w2, [x1]
    ldr     x9, [x28, #CTX_KV_STRIDE]
    lsr     x9, x9, #1
    mov     w10, #N_KV_HEADS
    stp     w9, w10, [x1, #8]
    lsl     x2, x2, #3
    b       _gpu_attn_split3

    .p2align 4
gb_join:
    add     x0, x19, #GB_ARG
    ldp     x8, x9, [x0, #24]
    stp     x8, x9, [x0]
    ldr     x8, [x19, #GB_O]
    str     x8, [x0, #16]
    add     x1, x19, #GB_PAR
    mov     x2, #N_HEADS
    b       _gpu_attn_join

    .p2align 4
gb_pre:
    ldr     x8, [x19, #GB_BIG]
    ldr     x9, [x19, #GB_AB]
    cbz     x0, Lpre_set
    ldr     x8, [x19, #GB_SX]
    mov32   x10, STASH_AB
    add     x9, x8, x10
    mov32   x10, STASH_LAYER
    add     x10, x8, x10
    str     x10, [x19, #GB_SX]
Lpre_set:
    stp     x8, x9, [x19, #GB_XPRE]
    ret

    .p2align 4
gb_conv:
    add     x0, x19, #GB_ARG
    ldr     x8, [x19, #GB_XPRE]
    ldr     x9, [x24, #LR_CONV]
    stp     x8, x9, [x0]
    ldp     x10, x11, [x19, #GB_SIN]
    ldr     x8, [x20, #VR_STATE2]
    add     x9, x8, x10
    add     x8, x8, x11
    ldr     x12, [x19, #GB_BIG]
    stp     x9, x12, [x0, #16]
    ldr     x9, [x19, #GB_Z]
    stp     x8, x9, [x0, #32]
    ldr     x8, [x19, #GB_ABPRE]
    ldr     x9, [x24, #LR_DECAY]
    stp     x8, x9, [x0, #48]
    ldr     x8, [x24, #LR_DT]
    ldr     x9, [x19, #GB_AB]
    stp     x8, x9, [x0, #64]
    add     x1, x19, #GB_PAR
    mov32   w8, MLP_DIM
    stp     w22, w8, [x1]
    mov     x2, #(GDP_STEPS * DIM / 256)
    b       _gpu_conv4

    .p2align 4
gb_keys:
    add     x0, x19, #GB_ARG
    add     x1, x19, #GB_PAR
    mov     x2, #((GDP_STEPS + 1) * GDP_KEYS / 512)
    b       _gpu_conv4_keys

    .p2align 4
gb_delta:
    add     x0, x19, #GB_ARG
    ldr     x8, [x19, #GB_BIG]
    ldr     x9, [x19, #GB_Z]
    stp     x8, x9, [x0]
    ldp     x10, x11, [x19, #GB_SIN]
    ldr     x12, [x20, #VR_STATE]
    ldr     x8, [x19, #GB_AB]
    add     x9, x12, x10
    stp     x8, x9, [x0, #16]
    ldr     x8, [x19, #GB_O]
    add     x9, x12, x11
    stp     x8, x9, [x0, #32]
    add     x1, x19, #GB_PAR
    mov32   w8, MLP_DIM
    stp     w22, w8, [x1]
    mov     x2, #(DIM * GDP_SPLIT / 256)
    b       _gpu_gdp

    .p2align 4
gb_se:
    add     x9, x19, #GB_ARG
    stp     x0, x1, [x9]
    stp     x2, x3, [x9, #16]
    stp     x4, x5, [x9, #32]
    add     x1, x19, #GB_PAR
    mov32   w8, DIM
    mul     w10, w8, w22
    stp     w10, w8, [x1]
    str     w6, [x1, #8]
    mov     x0, x9
    add     x2, x10, #255
    lsr     x2, x2, #8
    b       _gpu_seam

    .p2align 4
seam_enter:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    bl      _gpu_barrier
    ldr     x0, [x19, #GB_LI]
    ldr     x8, [x26, #SM_FROM]
    ldr     x1, [x19, x8]
    ldr     x2, [x19, #GB_HIN]
    ldr     x3, [x19, #GB_H]
    ldr     x4, [x28, #CTX_ZEROS]
    mov     x5, x4
    mov     w6, #SE_SUM
    gcall   gb_se
    ldr     x8, [x26, #SM_FROM]
    cmp     x8, #GB_HIN
    b.eq    Lenter_done
    bl      _gpu_barrier
    ldr     x0, [x19, #GB_LI]
    ldr     x1, [x19, #GB_H]
    ldp     x2, x3, [x26, #SM_ENTRY_SCALE]
    mov     x4, #DIM
    mov     x5, #1
    mov     x6, x22
    gcall   gb_gn
    bl      _gpu_barrier
    ldr     x0, [x19, #GB_H]
    ldr     x1, [x19, #GB_HIN]
    ldr     x2, [x28, #CTX_ZEROS]
    ldr     x3, [x19, #GB_LI]
    ldr     x4, [x26, #SM_INPUT_MIX]
    mov     x5, x2
    mov     w6, #SE_MIX
    gcall   gb_se
Lenter_done:
    stage   PROF_SEAM
    ldp     x29, x30, [sp], #16
    ret

    .p2align 4
seam_exit:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    bl      _gpu_barrier
    ldr     x0, [x28, #CTX_UPDATE]
    mov     x1, #0
    ldr     x2, [x19, #GB_LI]
    ldr     x3, [x19, #GB_Z]
    mm      DIM, DIM, DIM, DIM, #0
    bl      _gpu_barrier
    ldr     x0, [x19, #GB_ST]
    ldr     x8, [x26, #SM_FROM]
    ldr     x1, [x19, x8]
    ldr     x2, [x19, #GB_Z]
    ldr     x3, [x19, #GB_H]
    ldr     x4, [x28, #(CTX_UPDATE + 8)]
    ldr     x5, [x26, #SM_EXIT_SCALE]
    mov     w6, #SE_UPDATE
    gcall   gb_se
    stage   PROF_SEAM
    ldp     x29, x30, [sp], #16
    ret

    .p2align 4
gb_stage:
    adrp    x9, _pool_prof@PAGE
    ldr     x9, [x9, _pool_prof@PAGEOFF]
    cbz     x9, Lstage_off
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x0, [sp, #16]
    mov     w0, #PROF_ENCODE
    bl      _prof_lap
    bl      _gpu_commit
    gcall   _gpu_wait
    ldr     x0, [sp, #16]
    bl      _prof_lap
    bl      _gpu_begin
    ldp     x29, x30, [sp], #32
Lstage_off:
    ret

    .p2align 4
gpu_layers:
    sub     sp, sp, #FRAME
    stp     x29, x30, [sp, #16]
    add     x29, sp, #16
    stp     x19, x20, [sp, #32]
    stp     x21, x22, [sp, #48]
    stp     x23, x24, [sp, #64]
    stp     x25, x26, [sp, #80]
    stp     x27, x28, [sp, #96]
    load_address x19, gb
    load_address x28, _g_ctx
    mov     x22, x1
    mov     x23, x2
    stp     x0, x3, [x19, #GB_TOKENS]
    stp     xzr, x1, [x19, #GB_ROLL]
    mov     x9, #DRAFT_ROWS
    cmp     x3, #2
    ccmp    x1, x9, #0, eq
    b.hi    Ldraft_long
    ldr     x21, [x28, #CTX_K_SLIDE]
    cbnz    x23, Lsync
    mov     x0, x21
    mov32   x1, 2 * SLIDE_REGION
    bl      _bzero
Lsync:
    ldr     x8, [x21, #STATE_POS]
    ldp     x9, x10, [x21, #STATE_DRAFT_N]
    cbz     x9, Lplain
    subs    x9, x23, x10
    b.lo    Lplain
    cmp     x23, x8
    b.hs    Lplain
    add     x9, x9, #1
    str     x9, [x19, #GB_ROLL]
    b       Lgo
Lplain:
    add     x9, x23, x22
    cmp     x9, x8
    b.ls    Lreplay
    cmp     x23, x8
    b.ne    Lsync_fail
Lgo:
    mov     x8, #-1
    str     x8, [x21, #STATE_POS]
    str     xzr, [x21, #STATE_DRAFT_N]

    ldr     x8, [x19, #GB_TOKENS]
    ldr     x9, [x19, #GB_HIN]
    ldr     x10, [x28, #CTX_EMB]
    mov     x11, x22
Lembed_token:
    ldrsw   x12, [x8], #4
    mov32   x13, DIM * 2
    madd    x12, x12, x13, x10
    mov     x13, #(DIM / 8)
Lembed_row:
    ldr     q0, [x12], #16
    shll    v1.4s, v0.4h, #16
    shll2   v2.4s, v0.8h, #16
    stp     q1, q2, [x9], #32
    subs    x13, x13, #1
    b.ne    Lembed_row
    subs    x11, x11, #1
    b.ne    Lembed_token
    prof_lap PROF_EMBED

    bl      _gpu_begin
    ldr     x9, [x19, #GB_STASH]
    str     x9, [x19, #GB_SX]
    ldr     x25, [x21, #STATE_ALT]
    ldr     x26, [x19, #GB_ALT]
    mov32   x8, CTX_VL
    add     x20, x28, x8
    ldr     x21, [x28, #CTX_VLAYERS]
    ldr     x9, [x19, #GB_ROLL]
    cbz     x9, Lstate
    sub     x22, x9, #1
    cmp     x25, #0
    csel    x8, x26, xzr, eq
    stp     x8, xzr, [x19, #GB_SIN]
Lroll:
    ldr     x8, [x20, #VR_KIND]
    cmp     x8, #CH_M
    b.ne    Lroll_next
    ldr     x24, [x20, #VR_LR]
    mov     x0, #1
    bl      gb_pre
    bl      _gpu_barrier
    gcall   gb_conv
    gcall   gb_keys
    bl      _gpu_barrier
    gcall   gb_delta
Lroll_next:
    add     x20, x20, #VR_SIZE
    subs    x21, x21, #1
    b.ne    Lroll
    ldr     x22, [x19, #GB_N]
    ldr     x9, [x19, #GB_STASH]
    str     x9, [x19, #GB_SX]
    mov     x25, #0
    mov32   x8, CTX_VL
    add     x20, x28, x8
    ldr     x21, [x28, #CTX_VLAYERS]
Lstate:
    cmp     x25, #0
    csel    x8, xzr, x26, eq
    ldr     x9, [x19, #GB_WANT]
    cmp     x9, #2
    ccmp    x25, #0, #0, eq
    csel    x9, x26, xzr, eq
    stp     x8, x9, [x19, #GB_SIN]
Llayer:
    ldr     x24, [x20, #VR_LR]
    ldr     x8, [x20, #VR_RES]
    ldr     x25, [x19, x8]
    cmp     x21, #1
    b.ne    Lrows
    ldr     x8, [x20, #VR_KIND]
    cmp     x8, #CH_STAR
    b.eq    Lrows
    cmp     x8, #CH_M
    b.eq    Lrows
    ldp     x8, x9, [x20, #VR_ENTER]
    orr     x8, x8, x9
    cbnz    x8, Lrows
    ldr     x8, [x19, #GB_WANT]
    cbz     x8, Lcommit
    cmp     x8, #1
    b.ne    Lrows
    sub     x8, x22, #1
    mov32   x9, DIM * 4
    madd    x25, x8, x9, x25
    mov     x22, #1
Lrows:
    ldr     x26, [x20, #VR_ENTER]
    cbz     x26, Lnorm
    bl      seam_enter
Lnorm:
    bl      _gpu_barrier
    mov     x0, x25
    ldr     x1, [x19, #GB_X]
    ldp     x2, x3, [x20, #VR_SCALE]
    mov     x4, #DIM
    mov     x5, #1
    mov     x6, x22
    gcall   gb_gn
    stage   PROF_NORM
    mov     x27, #MB_ADD
    ldr     x8, [x20, #VR_ADAPTER]
    cbz     x8, Lmixer
    mov     x27, #(MB_ADD | MB_SCALE)
    bl      _gpu_barrier
    ldr     x0, [x24, #LR_ADAPTER_DOWN]
    ldr     x1, [x20, #VR_ADAPTER]
    ldr     x2, [x19, #GB_X]
    ldr     x3, [x19, #GB_R]
    mm      COND_DIM, DIM, DIM, COND_DIM, #MB_SCALE
    bl      _gpu_barrier
    ldr     x0, [x24, #LR_ADAPTER_UP]
    mov     x1, #0
    ldr     x2, [x19, #GB_R]
    ldr     x3, [x19, #GB_X]
    mm      DIM, COND_DIM, COND_DIM, DIM, #MB_ADD
    stage   PROF_ADAPTER
Lmixer:
    bl      _gpu_barrier
    ldr     x8, [x20, #VR_KIND]
    cmp     x8, #CH_STAR
    b.eq    Lattn
    cmp     x8, #CH_M
    b.eq    Lgdp
    ldr     x0, [x24, #LR_UP]
    mov     x1, #0
    ldr     x2, [x19, #GB_X]
    ldr     x3, [x19, #GB_BIG]
    mm      MLP_DIM, DIM, DIM, MLP_DIM, #MB_RELU2
    stage   PROF_MLP_UP
    bl      _gpu_barrier
    output  LR_DOWN, GB_BIG, MLP_DIM
    stage   PROF_MLP_DOWN
    b       Lmixed
Lattn:
    project LR_Q, GB_Z, 0, N_HEADS * HEAD_DIM, N_HEADS * HEAD_DIM
    project LR_K, GB_K, 0, KV_DIM, KV_DIM
    project LR_V, GB_V, 0, KV_DIM, KV_DIM
    stage   PROF_QKV
    bl      _gpu_barrier
    gcall   gb_store
    stage   PROF_KV_STORE
    bl      _gpu_barrier
    cmp     x22, #1
    b.ne    Lattn_block
    gcall   gb_split
    bl      _gpu_barrier
    gcall   gb_join
    b       Lattn_done
Lattn_block:
    gcall   gb_attn
Lattn_done:
    stage   PROF_ATTN
    bl      _gpu_barrier
    output  LR_O, GB_O, N_HEADS * HEAD_DIM
    stage   PROF_O
    b       Lmixed
Lgdp:
    ldr     x0, [x19, #GB_WANT]
    cmp     x0, #2
    cset    x0, eq
    bl      gb_pre
    project LR_V, GB_XPRE, 0, GDP_STEPS * DIM, MLP_DIM
    project LR_K, GB_XPRE, GDP_STEPS * DIM * 4, GDP_STEPS * GDP_KEYS, MLP_DIM
    project LR_Q, GB_XPRE, GDP_STEPS * (DIM + GDP_KEYS) * 4, GDP_KEYS, MLP_DIM
    project LR_Z, GB_Z, 0, DIM, DIM
    project LR_A, GB_ABPRE, 0, GDP_HEADS, GDP_AB
    project LR_B, GB_ABPRE, GDP_HEADS * 4, GDP_STEPS * GDP_HEADS, GDP_AB
    stage   PROF_GDP_PROJ
    bl      _gpu_barrier
    gcall   gb_conv
    gcall   gb_keys
    stage   PROF_CONV
    bl      _gpu_barrier
    gcall   gb_delta
    stage   PROF_DELTA
    bl      _gpu_barrier
    ldr     x0, [x19, #GB_O]
    ldr     x1, [x19, #GB_Z]
    ldr     x2, [x24, #LR_GROUP_NORM]
    ldr     x3, [x28, #CTX_ZEROS]
    mov     x4, #(DIM / GDP_GROUPS)
    mov     x5, #GDP_GROUPS
    lsl     x6, x22, #3
    gcall   gb_gn
    stage   PROF_GROUP_NORM
    bl      _gpu_barrier
    output  LR_O, GB_Z, DIM
    stage   PROF_GDP_OUT
Lmixed:
    ldr     x26, [x20, #VR_EXIT]
    cbz     x26, Lcommit_layer
    bl      seam_exit
Lcommit_layer:
    add     x20, x20, #VR_SIZE
    cmp     x22, #DRAFT_ROWS
    b.ls    Lnext
    bl      _gpu_commit
    gcall   _gpu_wait
    prof_lap PROF_EMPTY
    load_address x8, _g_cancel
    ldr     w8, [x8]
    mov     w0, #1
    cbnz    w8, Lret
    bl      _gpu_begin
Lnext:
    subs    x21, x21, #1
    b.ne    Llayer
    ldr     x22, [x19, #GB_N]

    ldr     x8, [x19, #GB_WANT]
    cbz     x8, Lcommit
    bl      _gpu_barrier
    ldr     x8, [x19, #GB_WANT]
    cmp     x8, #2
    csinc   x27, x22, xzr, eq
    ldr     x0, [x19, #GB_ST]
    sub     x9, x22, x27
    mov32   x10, DIM * 4
    madd    x0, x9, x10, x0
    ldr     x1, [x19, #GB_X]
    ldr     x2, [x28, #CTX_NORM]
    ldr     x3, [x28, #CTX_ZEROS]
    mov     x4, #DIM
    mov     x5, #1
    mov     x6, x27
    gcall   gb_gn
    stage   PROF_NORM
    bl      _gpu_barrier
    ldr     x0, [x28, #CTX_HEAD]
    mov     x1, #0
    ldr     x2, [x19, #GB_X]
    ldr     x3, [x28, #CTX_LOGITS]
    ldr     x9, [x19, #GB_LOGITS]
    ldr     x8, [x19, #GB_WANT]
    cmp     x8, #2
    csel    x3, x9, x3, eq
    mov32   x4, VOCAB
    mov     x5, #DIM
    mov     x6, #DIM
    mov     x7, x4
    mov     x8, #0
    mov     x11, x27
    gcall   gb_mm_cols
    stage   PROF_HEAD
Lcommit:
    bl      _gpu_commit
    gcall   _gpu_wait
    prof_lap PROF_EMPTY
    ldr     x21, [x28, #CTX_K_SLIDE]
    add     x10, x23, x22
    str     x10, [x21, #STATE_POS]
    ldr     x9, [x19, #GB_SOUT]
    cmp     x9, #0
    cset    x9, ne
    str     x9, [x21, #STATE_ALT]
    ldr     x8, [x19, #GB_WANT]
    cmp     x8, #2
    csel    x9, x22, xzr, eq
    stp     x9, x23, [x21, #STATE_DRAFT_N]
    b.eq    Ldone
    cbz     x8, Ldone
    str     x10, [x21, #STATE_LOGITS_POS]
    mov32   x9, STATE_LOGITS
    add     x0, x21, x9
    ldr     x1, [x28, #CTX_LOGITS]
    mov32   x2, VOCAB * 4
    bl      _memcpy
Ldone:
    mov     w0, #0
Lret:
    ldp     x27, x28, [sp, #96]
    ldp     x25, x26, [sp, #80]
    ldp     x23, x24, [sp, #64]
    ldp     x21, x22, [sp, #48]
    ldp     x19, x20, [sp, #32]
    ldp     x29, x30, [sp, #16]
    add     sp, sp, #FRAME
    ret
Lreplay:
    ldr     x9, [x21, #STATE_LOGITS_POS]
    cmp     x9, x8
    b.ne    Lsync_fail
    ldr     x0, [x28, #CTX_LOGITS]
    mov32   x9, STATE_LOGITS
    add     x1, x21, x9
    mov32   x2, VOCAB * 4
    bl      _memcpy
    b       Ldone
Lsync_fail:
    stp     x8, x23, [sp]
    load_address x1, msg_sync
    b       fail
Ldraft_long:
    load_address x1, msg_draft
    b       fail

    .p2align 4
gpu_fail:
    load_address x1, msg_gpu_fail
fail:
    mov     w0, #FD_STDERR
    bl      _dprintf
    mov     w0, #1
    bl      _exit

    .section __TEXT,__cstring,cstring_literals
msg_gpu_fail:
    .asciz  "[asm-llm] gpu: dispatch failed\n"
msg_gpu_nomem:
    .asciz  "[asm-llm] gpu: disabled, cannot allocate the GPU block buffers\n"
msg_sync:
    .asciz  "error: the recurrent state holds %ld tokens, a block at position %ld cannot follow it\n"
msg_draft:
    .asciz  "error: a draft block does not fit the draft buffers\n"
msg_no_gpu:
    .ascii  "error: "
    .ascii  MODEL_NAME
    .asciz  " runs on the GPU only\n"

    .section __TEXT,__const
    .p2align 3
gb_sizes:
    .quad   DIM * 4, DIM * 4, DIM * 4, DIM * 4, DIM * 4, DIM * 4, DIM * 4
    .quad   MLP_DIM * 4, KV_DIM * 4, KV_DIM * 4, GDP_AB * 4, COND_DIM * 4
norm_eps:
    .float  NORM_EPS
