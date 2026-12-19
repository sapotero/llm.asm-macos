#include "defs.h"

#define ROPE_TOK_SHIFT 9
#define KV_SLOT_SHIFT 8
#define SLIDE_HEAD (SLIDE_CAP * HEAD_DIM * 2)
#define SCALE_BITS 0x3DB504F3
#define ROWS_TILE 32
#define ROWS_TILE_SHIFT 5
#define ROWS_KEYS 16
#define ROWS_KEYS_SHIFT 4
#define ROWS_SPLITS 16
#define ROWS_SPLITS_SHIFT 4
#define FRAME 112

#if GPU_SMALL_BLOCK * (1 + ROWS_SPLITS) > GPU_MAX_BLOCK
#error "the attention buffer cannot hold the partial outputs of a small block"
#endif

#define GB_X 0
#define GB_H 8
#define GB_Q 16
#define GB_K 24
#define GB_V 32
#define GB_ATT 40
#define GB_G 48
#define GB_A 56
#define GB_B 64
#define GB_ROPE 72
#define GB_BUFS 10
#define GB_ON 80
#define GB_N 88
#define GB_P 96
#define GB_TOKENS 104
#define GB_WANT 112
#define GB_SLOT 120
#define GB_PAR 128
#define GB_ARG 160
#define GB_LOGITS 240
#define GB_SIZE 256

    .globl  _g_cancel
.zerofill __DATA,__bss,_g_cancel,4,2
.zerofill __DATA,__bss,gb,GB_SIZE,4
.zerofill __DATA,__bss,ones,DIM * 4,4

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

.macro gmm wofs, xb, xs, ob, os, rows, indim
    ldp     x0, x1, [x20, #\wofs]
    ldr     x2, [x20, #(\wofs + LR_B)]
    ldr     x9, [x20, #(\wofs + LR_C)]
    ldr     x3, [x19, #\xb]
    mov     x4, #\xs
    ldr     x5, [x19, #\ob]
    mov     x6, #\os
    mov     x7, #\rows
    mov     x8, #\indim
    stp     x8, x22, [sp]
    gcall   gb_mm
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
    mov     x9, #GPU_SMALL_BLOCK
    mov     x10, #GPU_MAX_BLOCK
    cmp     x0, #GPU_MIN_BLOCK
    csel    x9, x10, x9, hs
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
    mov32   x0, GPU_SMALL_BLOCK * VOCAB * 4
    bl      _gpu_alloc
    cbz     x0, Lmgi_nomem
    str     x0, [x20, #GB_LOGITS]
    load_address x9, ones
    fmov    v0.4s, #1.0
    mov     x10, #(DIM / 4)
Lmgi_ones:
    str     q0, [x9], #16
    subs    x10, x10, #1
    b.ne    Lmgi_ones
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
rope_row:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    load_address x9, _g_ctx
    ldr     x21, [x9, #CTX_ROPE_FREQ]
    mov     x22, #ROPE_HALF
Lrope_row:
    scvtf   s0, x19
    ldr     s1, [x21], #4
    fmul    s0, s0, s1
    str     s0, [x20, #(ROPE_HALF * 4)]
    bl      _cosf
    str     s0, [x20]
    ldr     s0, [x20, #(ROPE_HALF * 4)]
    bl      _sinf
    str     s0, [x20, #(ROPE_HALF * 4)]
    add     x20, x20, #4
    subs    x22, x22, #1
    b.ne    Lrope_row
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

    .p2align 4
embed_block:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x23, x24, [sp, #16]
    mov     x23, #0
Lembed:
    ldr     x8, [x19, #GB_TOKENS]
    ldrsw   x8, [x8, x23, lsl #2]
    ldr     x24, [x19, #GB_X]
    mov     x9, #(DIM * 4)
    madd    x24, x23, x9, x24
    ldr     x0, [x28, #CTX_EMB_W]
    mov     x10, #(DIM / 2)
    madd    x0, x8, x10, x0
    mov     x10, #(DIM / WEIGHT_GROUP * 2)
    ldr     x1, [x28, #CTX_EMB_S]
    madd    x1, x8, x10, x1
    ldr     x2, [x28, #CTX_EMB_B]
    madd    x2, x8, x10, x2
    mov     x3, x24
    mov     x4, #DIM
    mov     x5, #WEIGHT_GROUP
    bl      _embed_row4
    mov     x0, x24
    mov     x1, x24
    load_address x2, ones
    mov     x3, #DIM
    load_address x9, norm_eps
    ldr     s0, [x9]
    bl      _rmsnorm_f32
    ldr     x8, [x19, #GB_P]
    add     x0, x8, x23
    ldr     x1, [x19, #GB_ROPE]
    add     x1, x1, x23, lsl #ROPE_TOK_SHIFT
    bl      rope_row
    add     x23, x23, #1
    cmp     x23, x22
    b.lo    Lembed
    ldp     x23, x24, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .p2align 4
slide:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x23, x24, [sp, #16]
    stp     x25, x26, [sp, #32]
    ldr     x25, [x28, #CTX_K_SLIDE]
    ldr     x12, [x19, #GB_P]
    cbnz    x12, Lslide_base
    str     xzr, [x25]
Lslide_base:
    ldr     x13, [x25]
    sub     x14, x12, x13
    add     x15, x14, x22
    cmp     x15, #SLIDE_CAP
    b.ls    Lslide_done
    mov     x23, #(SLIDING_WINDOW - 1)
    cmp     x14, x23
    csel    x23, x14, x23, lo
    sub     x24, x14, x23
    sub     x13, x12, x23
    str     x13, [x25]
    mov     x14, x23
    lsl     x23, x23, #KV_SLOT_SHIFT
    lsl     x24, x24, #KV_SLOT_SHIFT
    str     x14, [x19, #GB_SLOT]
    add     x25, x25, #SLIDE_HDR
    mov     x26, #0
Lslide_move:
    mov     x0, x25
    add     x1, x25, x24
    mov     x2, x23
    bl      _memmove
    mov32   x9, SLIDE_HEAD
    add     x25, x25, x9
    add     x26, x26, #1
    cmp     x26, #(N_SLIDE_LAYERS * N_KV_HEADS)
    b.ne    Lslide_more
    ldr     x25, [x28, #CTX_V_SLIDE]
    add     x25, x25, #SLIDE_HDR
Lslide_more:
    cmp     x26, #(2 * N_SLIDE_LAYERS * N_KV_HEADS)
    b.lo    Lslide_move
    b       Lslide_ret
Lslide_done:
    str     x14, [x19, #GB_SLOT]
Lslide_ret:
    ldp     x25, x26, [sp, #32]
    ldp     x23, x24, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

    .p2align 4
gb_mm:
    cmp     x22, #1
    b.eq    Lmm_one
    cmp     x22, #GPU_SMALL_BLOCK
    b.ls    Lmm_rows
    b       _gpu_matmul4_64h
Lmm_rows:
    b       _gpu_matmul4_64q
Lmm_one:
    mov     x1, x9
    mov     x2, x3
    mov     x3, x5
    mov     x4, x7
    mov     x5, x8
    b       _gpu_matvec4_256

    .p2align 4
gb_pn:
    add     x0, x19, #GB_ARG
    ldp     x8, x9, [x19, #GB_X]
    stp     x8, x9, [x0]
    stp     x2, x3, [x0, #16]
    add     x1, x19, #GB_PAR
    mov     w8, #DIM
    stp     w8, w4, [x1]
    load_address x9, norm_eps
    ldr     x9, [x9]
    str     x9, [x1, #8]
    mov     x2, x22
    b       _gpu_postnorm_rows

    .p2align 4
gb_qn:
    add     x0, x19, #GB_ARG
    ldp     x8, x9, [x19, #GB_Q]
    stp     x8, x9, [x0]
    ldr     x8, [x19, #GB_V]
    ldr     x9, [x19, #GB_ROPE]
    stp     x8, x9, [x0, #16]
    ldp     x10, x11, [x20, #LR_K_CACHE]
    add     x10, x10, x23, lsl #KV_SLOT_SHIFT
    add     x11, x11, x23, lsl #KV_SLOT_SHIFT
    stp     x10, x11, [x0, #32]
    ldp     x8, x9, [x20, #LR_Q_NORM]
    stp     x8, x9, [x0, #48]
    add     x1, x19, #GB_PAR
    mov     w8, #N_HEADS
    mov     w9, #N_KV_HEADS
    stp     w8, w9, [x1]
    lsr     x9, x25, #1
    mov32   w10, SCALE_BITS
    stp     w9, w10, [x1, #8]
    load_address x9, norm_eps
    ldr     w9, [x9]
    stp     w9, w26, [x1, #16]
    mov     x2, #(N_HEADS + 2 * N_KV_HEADS)
    mov     x3, x22
    b       _gpu_norm_rope_rows

    .p2align 4
gb_attn:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    add     x0, x19, #GB_ARG
    ldr     x8, [x19, #GB_Q]
    ldp     x9, x10, [x20, #LR_K_CACHE]
    add     x9, x9, x24, lsl #KV_SLOT_SHIFT
    add     x10, x10, x24, lsl #KV_SLOT_SHIFT
    stp     x8, x9, [x0]
    ldr     x11, [x19, #GB_ATT]
    add     x1, x19, #GB_PAR
    lsr     x12, x25, #1
    sub     x13, x23, x24
    cmp     x22, #GPU_SMALL_BLOCK
    b.hi    Lattn_prompt
    mov32   x14, Q_DIM * 4
    mul     x14, x14, x22
    add     x15, x11, x14
    add     x16, x8, x14
    stp     x10, x15, [x0, #16]
    str     x16, [x0, #32]
    mov     w14, #N_KV_HEADS
    stp     w12, w14, [x1, #8]
    mov     x9, #(N_HEADS / N_KV_HEADS)
    mul     x9, x9, x22
    add     x9, x9, #(ROWS_TILE - 1)
    lsr     x9, x9, #ROWS_TILE_SHIFT
    add     x12, x13, x22
    add     x12, x12, #(ROWS_KEYS - 1)
    lsr     x12, x12, #ROWS_KEYS_SHIFT
    add     x14, x12, #(ROWS_SPLITS - 1)
    lsr     x14, x14, #ROWS_SPLITS_SHIFT
    add     x11, x12, x14
    sub     x11, x11, #1
    udiv    x11, x11, x14
    stp     w22, w11, [x1]
    stp     w13, w14, [x1, #16]
    str     w26, [x1, #24]
    mul     x2, x9, x11
    mov     x3, #N_KV_HEADS
    gcall   _gpu_attn_rows16
    bl      _gpu_barrier
    add     x0, x19, #GB_ARG
    ldp     x8, x9, [x0, #24]
    ldr     x10, [x19, #GB_ATT]
    stp     x8, x9, [x0]
    str     x10, [x0, #16]
    add     x1, x19, #GB_PAR
    mov     x2, #N_HEADS
    mul     x2, x2, x22
    gcall   _gpu_attn_join
    b       Lattn_done
Lattn_prompt:
    stp     x10, x11, [x0, #16]
    stp     w22, w13, [x1]
    mov     w14, #(N_HEADS / N_KV_HEADS)
    stp     w12, w14, [x1, #8]
    str     w26, [x1, #16]
    add     x2, x22, #31
    lsr     x2, x2, #5
    mov     x3, #N_HEADS
    gcall   _gpu_attn_prompt_win
Lattn_done:
    ldp     x29, x30, [sp], #16
    ret

.macro pairwise name, buf, dim, fn
    .p2align 4
\name:
    add     x0, x19, #\buf
    add     x1, x19, #GB_PAR
    mov     w8, #\dim
    mul     w8, w8, w22
    str     w8, [x1]
    add     x2, x8, #255
    lsr     x2, x2, #8
    b       \fn
.endm

    pairwise gb_gm, GB_ATT, Q_DIM, _gpu_gate
    pairwise gb_sm, GB_A, MLP_DIM, _gpu_silu

    .p2align 4
gb_rows:
    load_address x9, gb_sizes
    mov     x10, #0
Lrows_buf:
    ldr     x11, [x9, x10, lsl #3]
    ldr     x12, [x19, x10, lsl #3]
    madd    x12, x11, x0, x12
    str     x12, [x19, x10, lsl #3]
    add     x10, x10, #1
    cmp     x10, #GB_BUFS
    b.lo    Lrows_buf
    ldr     x11, [x19, #GB_P]
    ldr     x12, [x19, #GB_SLOT]
    add     x11, x11, x0
    add     x12, x12, x0
    str     x11, [x19, #GB_P]
    str     x12, [x19, #GB_SLOT]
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
    mov     x27, #0
    stp     x1, x2, [x19, #GB_N]
    stp     x0, x3, [x19, #GB_TOKENS]
    bl      embed_block
    prof_lap PROF_EMBED
    bl      slide
    prof_lap PROF_SLIDE
    bl      _gpu_begin
    add     x20, x28, #CTX_LAYERS
    mov     x21, #0
    ldr     x2, [x20, #LR_ATTN_NORM]
    mov     x3, x2
    mov     w4, #0
    gcall   gb_pn
    stage   PROF_PN
Llayer:
    and     x8, x21, #(GLOBAL_PERIOD - 1)
    cmp     x8, #(GLOBAL_PERIOD - 1)
    b.eq    Lfull
    ldr     x23, [x19, #GB_SLOT]
    subs    x24, x23, #(SLIDING_WINDOW - 1)
    csel    x24, x24, xzr, hi
    mov32   x25, SLIDE_HEAD
    mov     x26, #SLIDING_WINDOW
    b       Lspan
Lfull:
    ldr     x23, [x19, #GB_P]
    mov     x24, #0
    ldr     x25, [x28, #CTX_KV_STRIDE]
    mov     x26, #0
Lspan:
    cmp     x21, #(N_LAYERS - 1)
    ccmp    x22, #GPU_SMALL_BLOCK, #0, eq
    b.ls    Lwhole
    bl      _gpu_barrier
    gmm     LR_K_W, GB_H, DIM, GB_K, KV_DIM, KV_DIM, DIM
    gmm     LR_V_W, GB_H, DIM, GB_V, KV_DIM, KV_DIM, DIM
    stage   PROF_K
    bl      _gpu_barrier
    gcall   gb_qn
    stage   PROF_QN
    ldr     x8, [x19, #GB_WANT]
    cbz     x8, Lcommit
    sub     x27, x22, #1
    mov     x0, x27
    bl      gb_rows
    mov     x22, #1
    b       Llayer
Lwhole:
    bl      _gpu_barrier
    gmm     LR_Q_W, GB_H, DIM, GB_Q, Q_DIM, Q_DIM, DIM
    stage   PROF_Q
    gmm     LR_K_W, GB_H, DIM, GB_K, KV_DIM, KV_DIM, DIM
    stage   PROF_K
    gmm     LR_V_W, GB_H, DIM, GB_V, KV_DIM, KV_DIM, DIM
    stage   PROF_V
    gmm     LR_AGATE_W, GB_H, DIM, GB_G, Q_DIM, Q_DIM, DIM
    stage   PROF_AGATE
    bl      _gpu_barrier
    gcall   gb_qn
    stage   PROF_QN
    bl      _gpu_barrier
    bl      gb_attn
    mov     w0, #PROF_ATTN_FULL
    mov     w8, #PROF_ATTN_SLIDE
    cmp     x26, #0
    csel    w0, w8, w0, ne
    bl      gb_stage
    bl      _gpu_barrier
    gcall   gb_gm
    stage   PROF_GM
    bl      _gpu_barrier
    gmm     LR_O_W, GB_ATT, Q_DIM, GB_H, DIM, DIM, Q_DIM
    stage   PROF_O
    bl      _gpu_barrier
    ldp     x3, x2, [x20, #LR_POST_ATTN_NORM]
    mov     w4, #1
    gcall   gb_pn
    stage   PROF_PN
    bl      _gpu_barrier
    gmm     LR_GATE_W, GB_H, DIM, GB_A, MLP_DIM, MLP_DIM, DIM
    gmm     LR_UP_W, GB_H, DIM, GB_B, MLP_DIM, MLP_DIM, DIM
    stage   PROF_GATE_UP
    bl      _gpu_barrier
    gcall   gb_sm
    stage   PROF_SILU
    bl      _gpu_barrier
    gmm     LR_DOWN_W, GB_A, MLP_DIM, GB_H, DIM, DIM, MLP_DIM
    stage   PROF_DOWN
    bl      _gpu_barrier
    ldr     x3, [x20, #LR_POST_FFN_NORM]
    add     x20, x20, #LR_SIZE
    add     x21, x21, #1
    ldr     x2, [x28, #CTX_NORM]
    cmp     x21, #N_LAYERS
    b.eq    Lpost
    ldr     x2, [x20, #LR_ATTN_NORM]
Lpost:
    mov     w4, #1
    gcall   gb_pn
    stage   PROF_PN
    cmp     x22, #GPU_SMALL_BLOCK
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
    cmp     x21, #N_LAYERS
    b.lo    Llayer
    ldr     x8, [x19, #GB_WANT]
    cbz     x8, Lcommit
    bl      _gpu_barrier
    ldr     x8, [x19, #GB_WANT]
    cmp     x8, #1
    b.ne    Lhead_rows
    ldr     x0, [x28, #CTX_HEAD_W]
    ldr     x1, [x28, #CTX_HEAD_C]
    ldr     x2, [x19, #GB_H]
    sub     x9, x22, #1
    mov     x10, #(DIM * 4)
    madd    x2, x9, x10, x2
    ldr     x3, [x28, #CTX_LOGITS]
    mov32   x4, VOCAB
    mov     x5, #DIM
    gcall   _gpu_matvec4_256
    stage   PROF_HEAD
    bl      _gpu_barrier
    add     x0, x28, #CTX_LOGITS
    load_address x1, cap_args
    mov     x2, #((VOCAB + 255) / 256)
    b       Lcap
Lhead_rows:
    ldp     x0, x1, [x28, #CTX_HEAD_W]
    ldr     x2, [x28, #CTX_HEAD_B]
    ldr     x3, [x19, #GB_H]
    mov     x4, #DIM
    ldr     x5, [x19, #GB_LOGITS]
    mov32   x6, VOCAB
    mov     x7, x6
    stp     x4, x22, [sp]
    gcall   _gpu_matmul4_64q
    stage   PROF_HEAD
    bl      _gpu_barrier
    add     x0, x19, #GB_LOGITS
    add     x1, x19, #GB_PAR
    mov32   x8, VOCAB
    mul     x8, x8, x22
    load_address x9, cap_args
    ldur    x9, [x9, #4]
    str     w8, [x1]
    stur    x9, [x1, #4]
    add     x2, x8, #255
    lsr     x2, x2, #8
Lcap:
    gcall   _gpu_softcap
    stage   PROF_CAP
Lcommit:
    bl      _gpu_commit
    gcall   _gpu_wait
    prof_lap PROF_EMPTY
    neg     x0, x27
    bl      gb_rows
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
msg_no_gpu:
    .ascii  "error: "
    .ascii  MODEL_NAME
    .asciz  " runs on the GPU only\n"

    .section __TEXT,__const
    .p2align 3
gb_sizes:
    .quad   DIM * 4, DIM * 4, Q_DIM * 4, KV_DIM * 4, KV_DIM * 4, Q_DIM * 4, Q_DIM * 4
    .quad   MLP_DIM * 4, MLP_DIM * 4, ROPE_HALF * 8
norm_eps:
    .float  NORM_EPS, POST_NORM_EPS
cap_args:
    .long   VOCAB
    .float  LOGIT_SCALE, LOGIT_SOFTCAP
