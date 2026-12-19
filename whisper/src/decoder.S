#include "defs.h"

#define F_BIAS 1
#define F_GELU 2
#define F_ADD 4
#define SCALE_BITS 0x3e000000
#define EPS_BITS 0x3727c5ac
#define NEG_INF_BITS 0xff800000
#define ROW_BYTES (DIM * 4)
#define SELF_LAYER_BYTES (DEC_CTX * ROW_BYTES)
#define CROSS_LAYER_BYTES (MAX_FRAMES * ROW_BYTES)
#define LOGIT_FLOATS ((N_VOCAB + 63) / 64 * 64)

    .globl  _g_dec
    .globl  _g_res
    .globl  _g_frames
.zerofill __DATA,__bss,_g_dec,DEC_SIZE,3
.zerofill __DATA,__bss,_g_res,RES_SIZE,3
.zerofill __DATA,__bss,_g_frames,FR_SIZE,3

    .section __TEXT,__const
    .p2align 3
dec_sizes:
    .quad   ROW_BYTES, ROW_BYTES, ROW_BYTES, ROW_BYTES, MLP_DIM * 4, LOGIT_FLOATS * 4
    .quad   DEC_LAYERS * SELF_LAYER_BYTES, DEC_LAYERS * SELF_LAYER_BYTES
    .quad   DEC_LAYERS * CROSS_LAYER_BYTES, DEC_LAYERS * CROSS_LAYER_BYTES
    .globl  _g_tab
_g_tab:
    .incbin "build/tables.bin"

    .section __TEXT,__cstring
msg_gpu_fail:
    .asciz  "[whisper] gpu: decoder dispatch failed\n"
msg_gpu_nomem:
    .asciz  "[whisper] gpu: cannot allocate the decoder buffers\n"

.macro mov32 reg, val
    movz    \reg, #((\val) & 0xffff)
    movk    \reg, #(((\val) >> 16) & 0xffff), lsl #16
.endm

.macro dmm base, w, xb, ob, rows, indim, flags
    ldp     x0, x1, [\base, #\w]
    ldr     x2, [x19, #\xb]
    ldr     x3, [x19, #\ob]
    mov     x4, #\rows
    mov     x5, #\indim
    mov     x7, #(\flags)
    bl      dec_mv
    cbnz    w0, dec_fail
.endm

.macro dln base, w
    ldp     x0, x1, [x19, #DEC_X]
    ldp     x2, x3, [\base, #\w]
    bl      dec_ln
    cbnz    w0, dec_fail
    bl      _gpu_barrier
.endm

.macro dattn kb, off, nk
    ldp     x0, x1, [x19, #\kb]
    add     x0, x0, \off
    add     x1, x1, \off
    mov     x2, \nk
    bl      dec_attn
    cbnz    w0, dec_fail
    bl      _gpu_barrier
.endm

.macro now reg
    mov     w0, #SYS_CLOCK_UPTIME_RAW
    bl      _clock_gettime_nsec_np
    mov     \reg, x0
.endm

    .text

    .globl  _model_dec_init
    .p2align 4
_model_dec_init:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    load_address x19, _g_dec
    load_address x20, dec_sizes
    mov     x0, #0
    mov     x9, #0
Linit_sum:
    ldr     x10, [x20, x9, lsl #3]
    add     x0, x0, x10
    add     x9, x9, #1
    cmp     x9, #DEC_BUFS
    b.lo    Linit_sum
    bl      _gpu_alloc
    cbz     x0, Linit_nomem
    mov     x9, #0
Linit_carve:
    str     x0, [x19, x9, lsl #3]
    ldr     x10, [x20, x9, lsl #3]
    add     x0, x0, x10
    add     x9, x9, #1
    cmp     x9, #DEC_BUFS
    b.lo    Linit_carve
    mov     w0, #0
Linit_ret:
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
Linit_nomem:
    mov     w0, #FD_STDERR
    load_address x1, msg_gpu_nomem
    bl      _dprintf
    mov     w0, #1
    b       Linit_ret

    .p2align 4
dec_mm:
    add     x10, x19, #DEC_ARGS
    stp     x0, x1, [x10]
    stp     x2, x3, [x10, #16]
    stp     w4, w5, [x10, #32]
    stp     w5, w4, [x10, #40]
    stp     w9, w7, [x10, #48]
    mov     x0, x10
    add     x1, x10, #32
    add     x2, x4, #63
    lsr     x2, x2, #6
    add     x3, x9, #31
    lsr     x3, x3, #5
    b       _gpu_matmul_f16

    .p2align 4
dec_mv:
    add     x10, x19, #DEC_ARGS
    stp     x0, x1, [x10]
    stp     x2, x3, [x10, #16]
    stp     w4, w5, [x10, #32]
    str     w7, [x10, #52]
    mov     x0, x10
    add     x1, x10, #32
    add     x2, x4, #7
    lsr     x2, x2, #3
    b       _gpu_matvec_f16

    .p2align 4
dec_ln:
    add     x10, x19, #DEC_ARGS
    stp     x0, x1, [x10]
    stp     x2, x3, [x10, #16]
    mov     w8, #DIM
    mov32   w9, EPS_BITS
    stp     w8, w9, [x10, #32]
    mov     x0, x10
    add     x1, x10, #32
    mov     x2, #1
    b       _gpu_layernorm_rows

    .p2align 4
dec_attn:
    add     x10, x19, #DEC_ARGS
    ldr     x8, [x19, #DEC_Q]
    stp     x8, x0, [x10]
    ldr     x8, [x19, #DEC_A]
    stp     x1, x8, [x10, #16]
    mov     w8, #N_HEADS
    stp     w2, w8, [x10, #32]
    mov32   w9, SCALE_BITS
    str     w9, [x10, #40]
    mov     x0, x10
    add     x1, x10, #32
    mov     x2, #N_HEADS
    b       _gpu_attn_one

    .p2align 4
dec_cross:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    load_address x19, _g_dec
    mov     x20, x0
    mov     x21, x1
    str     x21, [x19, #DEC_FRAMES]
    load_address x22, _g_ctx
    mov     x8, #CTX_DLAYERS
    add     x22, x22, x8
    mov     x23, #0
    mov     x24, #0
    bl      _gpu_begin
Lcross_layer:
    ldr     x0, [x22, #XR_K_W]
    mov     x1, x0
    mov     x2, x20
    ldr     x3, [x19, #DEC_CK]
    add     x3, x3, x24
    mov     x4, #DIM
    mov     x5, #DIM
    mov     x7, #0
    mov     x9, x21
    bl      dec_mm
    cbnz    w0, dec_fail
    ldp     x0, x1, [x22, #XR_V_W]
    mov     x2, x20
    ldr     x3, [x19, #DEC_CV]
    add     x3, x3, x24
    mov     x4, #DIM
    mov     x5, #DIM
    mov     x7, #F_BIAS
    mov     x9, x21
    bl      dec_mm
    cbnz    w0, dec_fail
    mov32   x8, CROSS_LAYER_BYTES
    add     x24, x24, x8
    add     x22, x22, #DR_SIZE
    add     x23, x23, #1
    cmp     x23, #DEC_LAYERS
    b.lo    Lcross_layer
    bl      _gpu_commit_wait
    cbnz    w0, dec_fail
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

    .p2align 4
dec_step:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    load_address x19, _g_dec
    load_address x23, _g_ctx
    mov     x21, x1
    mov     x24, x2
    mov     x9, #(DIM * 2)
    ldr     x8, [x23, #CTX_TOK_EMB]
    madd    x8, x0, x9, x8
    ldr     x10, [x23, #CTX_POS_EMB]
    madd    x10, x21, x9, x10
    ldr     x11, [x19, #DEC_X]
    mov     x12, #(DIM / 4)
Lstep_embed:
    ldr     d0, [x8], #8
    ldr     d1, [x10], #8
    fcvtl   v0.4s, v0.4h
    fcvtl   v1.4s, v1.4h
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x11], #16
    subs    x12, x12, #1
    b.ne    Lstep_embed

    bl      _gpu_begin
    mov     x20, #CTX_DLAYERS
    add     x20, x23, x20
    mov     x22, #0
    mov     x25, #0
    mov     x26, #0
Lstep_layer:
    dln     x20, LR_ATTN_LN_W
    dmm     x20, LR_Q_W, DEC_H, DEC_Q, DIM, DIM, F_BIAS
    mov     x8, #ROW_BYTES
    madd    x8, x21, x8, x25
    ldr     x0, [x20, #LR_K_W]
    mov     x1, x0
    ldr     x2, [x19, #DEC_H]
    ldr     x3, [x19, #DEC_SK]
    add     x3, x3, x8
    mov     x4, #DIM
    mov     x5, #DIM
    mov     x7, #0
    bl      dec_mv
    cbnz    w0, dec_fail
    mov     x8, #ROW_BYTES
    madd    x8, x21, x8, x25
    ldp     x0, x1, [x20, #LR_V_W]
    ldr     x2, [x19, #DEC_H]
    ldr     x3, [x19, #DEC_SV]
    add     x3, x3, x8
    mov     x4, #DIM
    mov     x5, #DIM
    mov     x7, #F_BIAS
    bl      dec_mv
    cbnz    w0, dec_fail
    bl      _gpu_barrier
    add     x8, x21, #1
    dattn   DEC_SK, x25, x8
    dmm     x20, LR_O_W, DEC_A, DEC_X, DIM, DIM, F_BIAS|F_ADD
    bl      _gpu_barrier
    dln     x20, XR_LN_W
    dmm     x20, XR_Q_W, DEC_H, DEC_Q, DIM, DIM, F_BIAS
    bl      _gpu_barrier
    ldr     x8, [x19, #DEC_FRAMES]
    dattn   DEC_CK, x26, x8
    dmm     x20, XR_O_W, DEC_A, DEC_X, DIM, DIM, F_BIAS|F_ADD
    bl      _gpu_barrier
    dln     x20, LR_MLP_LN_W
    dmm     x20, LR_MLP1_W, DEC_H, DEC_M, MLP_DIM, DIM, F_BIAS|F_GELU
    bl      _gpu_barrier
    dmm     x20, LR_MLP2_W, DEC_M, DEC_X, DIM, MLP_DIM, F_BIAS|F_ADD
    bl      _gpu_barrier
    mov32   x8, SELF_LAYER_BYTES
    add     x25, x25, x8
    mov32   x8, CROSS_LAYER_BYTES
    add     x26, x26, x8
    add     x20, x20, #DR_SIZE
    add     x22, x22, #1
    cmp     x22, #DEC_LAYERS
    b.lo    Lstep_layer

    cbz     x24, Lstep_commit
    dln     x23, CTX_DLN_W
    ldr     x0, [x23, #CTX_TOK_EMB]
    mov     x1, x0
    ldr     x2, [x19, #DEC_H]
    ldr     x3, [x19, #DEC_LOGITS]
    mov     x4, #N_VOCAB
    mov     x5, #DIM
    mov     x7, #0
    bl      dec_mv
    cbnz    w0, dec_fail
Lstep_commit:
    bl      _gpu_commit_wait
    cbnz    w0, dec_fail
    ldr     x0, [x19, #DEC_LOGITS]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret

    .p2align 4
dec_fail:
    mov     w0, #FD_STDERR
    load_address x1, msg_gpu_fail
    bl      _dprintf
    mov     w0, #1
    bl      _exit

    .globl  _model_transcribe
    .p2align 4
_model_transcribe:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    load_address x20, _g_res
    load_address x23, _g_tab
    mov     x21, x2
    mov     x22, x3
    mov     x24, x0
    mov     x25, x1
    now     x28
    load_address x8, _g_frames
    ldp     x19, x9, [x8, #FR_FIXED]
    cbnz    x19, Ltr_frames
    ldr     x10, [x8, #FR_MIN]
    add     x19, x25, #(FRAME_SAMPLES - 1)
    mov     x11, #FRAME_SAMPLES
    udiv    x19, x19, x11
    add     x19, x19, x9
    cmp     x19, x10
    csel    x19, x19, x10, hi
    add     x19, x19, #(FRAME_ROUND - 1)
    and     x19, x19, #-FRAME_ROUND
    mov     x11, #MAX_FRAMES
    cmp     x19, x11
    csel    x19, x19, x11, lo
Ltr_frames:
    str     x19, [x20, #RES_FRAMES]
    mov     x0, x24
    mov     x1, x25
    mov     x2, x19
    bl      _model_encode
    cbz     x0, Ltr_fail
    mov     x24, x0
    now     x27
    load_address x8, _g_enc
    add     x8, x8, #ENC_PROF
    ldr     x9, [x8, #(EP_PCM * 8)]
    ldr     x10, [x8, #(EP_MEL * 8)]
    add     x9, x9, x10
    ldr     x10, [x8, #(EP_NORM * 8)]
    add     x9, x9, x10
    sub     x10, x27, x28
    sub     x10, x10, x9
    stp     x9, x10, [x20, #(RES_NS + T_MEL * 8)]

    mov     x0, x24
    mov     x1, x19
    bl      dec_cross
    now     x28
    sub     x8, x28, x27
    str     x8, [x20, #(RES_NS + T_CROSS * 8)]

    ldr     w0, [x23, #TAB_SOT]
    mov     x1, #0
    mov     x2, #1
    bl      dec_step
    ldr     w8, [x23, #TAB_LANG0]
    add     x8, x0, x8, lsl #2
    mov     x9, #0
    mov     x10, #-1
Ltr_lang:
    ldrb    w11, [x21, x9]
    cbz     w11, Ltr_lang_next
    ldr     s1, [x8, x9, lsl #2]
    tbnz    x10, #63, Ltr_lang_take
    fcmp    s1, s0
    b.le    Ltr_lang_next
Ltr_lang_take:
    fmov    s0, s1
    mov     x10, x9
Ltr_lang_next:
    add     x9, x9, #1
    cmp     x9, #N_LANGS
    b.lo    Ltr_lang
    tbnz    x10, #63, Ltr_fail
    str     x10, [x20, #RES_LANG]
    now     x27
    sub     x8, x27, x28
    str     x8, [x20, #(RES_NS + T_LANG * 8)]

    ldr     w0, [x23, #TAB_LANG0]
    ldr     x8, [x20, #RES_LANG]
    add     x0, x0, x8
    mov     x1, #1
    mov     x2, #0
    bl      dec_step
    ldr     w0, [x23, #TAB_TRANSCRIBE]
    mov     x1, #2
    mov     x2, #0
    bl      dec_step
    ldr     w0, [x23, #TAB_NO_TIMESTAMPS]
    mov     x1, #(PROMPT_LEN - 1)
    mov     x2, #1
    bl      dec_step
    mov     x26, x0
    cbz     x22, Ltr_decode
    mov     x0, x22
    mov     x1, x26
    mov32   x2, N_VOCAB * 4
    bl      _memcpy
Ltr_decode:
    mov     x25, #0
Ltr_token:
    add     x8, x23, #TAB_IDS
    ldp     w9, w10, [x23, #TAB_N_SUPPRESS]
    cmp     x25, #0
    csel    w10, w10, wzr, eq
    add     w9, w9, w10
    mov32   w11, NEG_INF_BITS
Ltr_suppress:
    ldr     w12, [x8], #4
    str     w11, [x26, x12, lsl #2]
    subs    w9, w9, #1
    b.ne    Ltr_suppress
    mov     x9, #0
    mov     x10, #0
    mov     x11, #N_VOCAB
    ldr     s0, [x26]
Ltr_argmax:
    add     x9, x9, #1
    cmp     x9, x11
    b.hs    Ltr_picked
    ldr     s1, [x26, x9, lsl #2]
    fcmp    s1, s0
    b.le    Ltr_argmax
    fmov    s0, s1
    mov     x10, x9
    b       Ltr_argmax
Ltr_picked:
    ldr     w8, [x23, #TAB_EOT]
    cmp     x10, x8
    b.eq    Ltr_done
    add     x8, x20, #RES_TOKENS
    str     w10, [x8, x25, lsl #2]
    add     x25, x25, #1
    cmp     x25, #MAX_TOKENS
    b.hs    Ltr_done
    mov     x0, x10
    add     x1, x25, #(PROMPT_LEN - 1)
    mov     x2, #1
    bl      dec_step
    mov     x26, x0
    b       Ltr_token
Ltr_done:
    str     x25, [x20, #RES_N]
    now     x28
    sub     x8, x28, x27
    str     x8, [x20, #(RES_NS + T_DECODE * 8)]
    mov     w0, #0
Ltr_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
Ltr_fail:
    mov     w0, #1
    b       Ltr_ret
