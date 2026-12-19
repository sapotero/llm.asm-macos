#include "defs.h"

#define F_BIAS 1
#define F_GELU 2
#define F_ADD 4
#define SCALE_BITS 0x3e000000
#define EPS_BITS 0x3727c5ac
#define FLOOR_BITS 0x2edbe6ff
#define PCM_FLOATS (N_SAMPLES + N_FFT)
#define DFT_BYTES (N_BINS * N_FFT * 2 * 4)
#define FILT_BYTES (N_MELS * N_BINS * 4)
#define ROW_BYTES (DIM * 4)
#define STATE_BYTES (MAX_FRAMES * ROW_BYTES)

    .globl  _g_enc
.zerofill __DATA,__bss,_g_enc,ENC_SIZE,3

    .section __TEXT,__const
    .p2align 3
enc_sizes:
    .quad   PCM_FLOATS * 4, DFT_BYTES, FILT_BYTES, (N_MEL_FRAMES + 2) * N_MELS * 4, (N_MEL_FRAMES + 1) * ROW_BYTES
    .quad   STATE_BYTES, STATE_BYTES, STATE_BYTES, STATE_BYTES, STATE_BYTES, STATE_BYTES, STATE_BYTES
    .quad   MAX_FRAMES * MLP_DIM * 4
pos_step:
    .double -0.014413678203405608
mel_tables:
    .incbin "build/meltab.bin"

    .section __TEXT,__cstring
msg_gpu_fail:
    .asciz  "[whisper] gpu: dispatch failed\n"
msg_gpu_nomem:
    .asciz  "[whisper] gpu: cannot allocate the work buffers\n"

.macro mov32 reg, val
    movz    \reg, #((\val) & 0xffff)
    movk    \reg, #(((\val) >> 16) & 0xffff), lsl #16
.endm

.macro stamp idx
    mov     x0, \idx
    bl      enc_stamp
.endm

.macro gwait idx
    stamp   #EP_ENCODE
    bl      _gpu_commit
    bl      _gpu_wait
    cbnz    w0, enc_fail
    stamp   \idx
.endm

.macro gmm w, b, xb, ob, rows, indim, flags
    ldr     x0, [x20, #\w]
    ldr     x1, [x20, #\b]
    ldr     x2, [x19, #\xb]
    ldr     x3, [x19, #\ob]
    mov     x4, #\rows
    mov     x5, #\indim
    mov     x6, #\indim
    mov     x7, #(\flags)
    mov     x9, x22
    bl      enc_mm
    cbnz    w0, enc_fail
.endm

.macro gln src, w
    ldp     x0, x1, [x19, #ENC_X]
    ldp     x2, x3, [\src, #\w]
    bl      enc_ln
    cbnz    w0, enc_fail
.endm

    .text

    .globl  _model_gpu_init
    .p2align 4
_model_gpu_init:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     d8, [sp, #48]
    load_address x19, _g_enc
    load_address x9, _g_ctx
    mov     x0, #0
    mov     x1, #0
    mov     x2, #0
    ldp     x3, x10, [x9, #CTX_ARENA]
    add     x4, x3, x10
    bl      _gpu_init
    cbnz    w0, Linit_fail
    load_address x20, enc_sizes
    mov     x0, #0
    mov     x9, #0
Linit_sum:
    ldr     x10, [x20, x9, lsl #3]
    add     x0, x0, x10
    add     x9, x9, #1
    cmp     x9, #ENC_BUFS
    b.lo    Linit_sum
    bl      _gpu_alloc
    cbz     x0, Linit_nomem
    mov     x9, #0
Linit_carve:
    str     x0, [x19, x9, lsl #3]
    ldr     x10, [x20, x9, lsl #3]
    add     x0, x0, x10
    add     x9, x9, #1
    cmp     x9, #ENC_BUFS
    b.lo    Linit_carve
    ldr     x0, [x19, #ENC_DFT]
    load_address x1, mel_tables
    mov32   x2, DFT_BYTES
    bl      _memcpy
    ldr     x0, [x19, #ENC_FILT]
    load_address x1, mel_tables
    mov32   x2, DFT_BYTES
    add     x1, x1, x2
    mov32   x2, FILT_BYTES
    bl      _memcpy

    mov     x21, #0
Linit_pos_col:
    scvtf   d0, x21
    adrp    x8, pos_step@PAGE
    ldr     d1, [x8, pos_step@PAGEOFF]
    fmul    d0, d0, d1
    fcvt    s0, d0
    fcvt    d0, s0
    bl      _exp
    fcvt    s8, d0
    ldr     x20, [x19, #ENC_POS]
    add     x20, x20, x21, lsl #2
    mov     x22, #0
Linit_pos_row:
    scvtf   s0, x22
    fmul    s0, s0, s8
    fcvt    d0, s0
    bl      ___sincos_stret
    fcvt    s0, d0
    fcvt    s1, d1
    str     s0, [x20]
    str     s1, [x20, #(ROW_BYTES / 2)]
    mov     x9, #ROW_BYTES
    add     x20, x20, x9
    add     x22, x22, #1
    cmp     x22, #MAX_FRAMES
    b.lo    Linit_pos_row
    add     x21, x21, #1
    cmp     x21, #(DIM / 2)
    b.lo    Linit_pos_col
    mov     w0, #0
    b       Linit_ret
Linit_nomem:
    mov     w0, #FD_STDERR
    load_address x1, msg_gpu_nomem
    bl      _dprintf
Linit_fail:
    mov     w0, #1
Linit_ret:
    ldr     d8, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

    .p2align 4
enc_stamp:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    mov     x19, x0
    mov     w0, #SYS_CLOCK_UPTIME_RAW
    bl      _clock_gettime_nsec_np
    load_address x9, _g_enc
    add     x9, x9, #ENC_PROF
    ldr     x10, [x9, #(EP_LAST * 8)]
    str     x0, [x9, #(EP_LAST * 8)]
    sub     x10, x0, x10
    ldr     x11, [x9, x19, lsl #3]
    add     x11, x11, x10
    str     x11, [x9, x19, lsl #3]
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .p2align 4
enc_mm:
    add     x10, x19, #ENC_ARGS
    stp     x0, x1, [x10]
    stp     x2, x3, [x10, #16]
    stp     w4, w5, [x10, #32]
    stp     w6, w4, [x10, #40]
    stp     w9, w7, [x10, #48]
    mov     x0, x10
    add     x1, x10, #32
    lsr     x2, x4, #6
    add     x3, x9, #31
    lsr     x3, x3, #5
    b       _gpu_matmul_f16

    .p2align 4
enc_ln:
    add     x10, x19, #ENC_ARGS
    stp     x0, x1, [x10]
    stp     x2, x3, [x10, #16]
    mov     w8, #DIM
    mov32   w9, EPS_BITS
    stp     w8, w9, [x10, #32]
    mov     x0, x10
    add     x1, x10, #32
    mov     x2, x22
    b       _gpu_layernorm_rows

    .p2align 4
enc_attn:
    add     x10, x19, #ENC_ARGS
    ldp     x8, x9, [x19, #ENC_Q]
    stp     x8, x9, [x10]
    ldp     x8, x9, [x19, #ENC_V]
    stp     x8, x9, [x10, #16]
    mov     w8, #N_HEADS
    stp     w22, w8, [x10, #32]
    mov32   w9, SCALE_BITS
    str     w9, [x10, #40]
    mov     x0, x10
    add     x1, x10, #32
    add     x2, x22, #31
    lsr     x2, x2, #5
    mov     x3, #N_HEADS
    b       _gpu_attn_full

    .globl  _model_encode
    .p2align 4
_model_encode:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    load_address x19, _g_enc
    mov     x20, x0
    mov     x21, x1
    mov     x22, x2
    mov     x0, #0
    sub     x8, x22, #1
    cmp     x8, #MAX_FRAMES
    b.hs    Lenc_ret
    add     x8, x19, #ENC_PROF
    mov     x9, #EP_LAST
Lenc_clear:
    str     xzr, [x8], #8
    subs    x9, x9, #1
    b.ne    Lenc_clear
    stamp   #EP_IDLE

    ldr     x0, [x19, #ENC_PCM]
    mov32   x1, PCM_FLOATS * 4
    bl      _bzero
    ldr     x9, [x19, #ENC_PCM]
    add     x10, x9, #(N_FFT / 2 * 4)
    mov32   x8, N_SAMPLES + N_FFT / 2
    cmp     x21, x8
    csel    x21, x21, x8, lt
    cmp     x21, #1
    b.lt    Lenc_reflect
Lenc_pcm:
    ldrsh   w11, [x20], #2
    scvtf   s0, w11, #15
    str     s0, [x10], #4
    subs    x21, x21, #1
    b.ne    Lenc_pcm
Lenc_reflect:
    add     x10, x9, #(N_FFT * 4)
    mov     x11, #(N_FFT / 2)
Lenc_reflect_loop:
    ldr     w12, [x10], #-4
    str     w12, [x9], #4
    subs    x11, x11, #1
    b.ne    Lenc_reflect_loop
    stamp   #EP_PCM

    bl      _gpu_begin
    add     x0, x19, #ENC_ARGS
    ldp     x8, x9, [x19, #ENC_PCM]
    stp     x8, x9, [x0]
    ldp     x8, x9, [x19, #ENC_FILT]
    stp     x8, x9, [x0, #16]
    mov32   w8, FLOOR_BITS
    str     w8, [x0, #32]
    add     x1, x0, #32
    mov     x2, #1
    mov     x3, #N_MEL_FRAMES
    bl      _gpu_logmel
    cbnz    w0, enc_fail
    gwait   #EP_MEL

    ldr     x9, [x19, #ENC_MEL]
    add     x9, x9, #(N_MELS * 4)
    mov32   x10, N_MEL_FRAMES * N_MELS / 4
    mov     x11, x9
    mov     x12, x10
    ld1     {v0.4s}, [x11]
Lenc_max:
    ld1     {v1.4s}, [x11], #16
    fmax    v0.4s, v0.4s, v1.4s
    subs    x12, x12, #1
    b.ne    Lenc_max
    fmaxv   s0, v0.4s
    fmov    s1, #8.0
    fsub    s0, s0, s1
    dup     v0.4s, v0.s[0]
    fmov    v2.4s, #4.0
    fmov    v3.4s, #0.25
Lenc_norm:
    ld1     {v1.4s}, [x9]
    fmax    v1.4s, v1.4s, v0.4s
    fadd    v1.4s, v1.4s, v2.4s
    fmul    v1.4s, v1.4s, v3.4s
    st1     {v1.4s}, [x9], #16
    subs    x10, x10, #1
    b.ne    Lenc_norm
    ldp     x1, x0, [x19, #ENC_POS]
    mov     x2, #ROW_BYTES
    mul     x2, x2, x22
    bl      _memcpy
    stamp   #EP_NORM

    load_address x23, _g_ctx
    bl      _gpu_begin
    ldp     x0, x1, [x23, #CTX_CONV1_W]
    ldp     x2, x3, [x19, #ENC_MEL]
    mov     x8, #ROW_BYTES
    add     x3, x3, x8
    mov     x4, #DIM
    mov     x5, #(3 * N_MELS)
    mov     x6, #N_MELS
    mov     x7, #(F_BIAS|F_GELU)
    lsl     x9, x22, #1
    bl      enc_mm
    cbnz    w0, enc_fail
    bl      _gpu_barrier
    ldp     x0, x1, [x23, #CTX_CONV2_W]
    ldr     x2, [x19, #ENC_C1]
    ldr     x3, [x19, #ENC_X]
    mov     x4, #DIM
    mov     x5, #(3 * DIM)
    mov     x6, #(2 * DIM)
    mov     x7, #(F_BIAS|F_GELU|F_ADD)
    mov     x9, x22
    bl      enc_mm
    cbnz    w0, enc_fail
    gwait   #EP_STEM

    add     x20, x23, #CTX_LAYERS
    mov     x21, #0
    ldr     x24, [x19, #ENC_SPLIT]
Lenc_block:
    bl      _gpu_begin
    gln     x20, LR_ATTN_LN_W
    bl      _gpu_barrier
    gmm     LR_Q_W, LR_Q_B, ENC_H, ENC_Q, DIM, DIM, F_BIAS
    gmm     LR_K_W, LR_K_W, ENC_H, ENC_K, DIM, DIM, 0
    gmm     LR_V_W, LR_V_B, ENC_H, ENC_V, DIM, DIM, F_BIAS
    bl      _gpu_barrier
    bl      enc_attn
    cbnz    w0, enc_fail
    bl      _gpu_barrier
    gmm     LR_O_W, LR_O_B, ENC_A, ENC_X, DIM, DIM, F_BIAS|F_ADD
    cbz     x24, Lenc_mlp
    gwait   #EP_ATTN
    bl      _gpu_begin
Lenc_mlp:
    bl      _gpu_barrier
    gln     x20, LR_MLP_LN_W
    bl      _gpu_barrier
    gmm     LR_MLP1_W, LR_MLP1_B, ENC_H, ENC_M, MLP_DIM, DIM, F_BIAS|F_GELU
    bl      _gpu_barrier
    gmm     LR_MLP2_W, LR_MLP2_B, ENC_M, ENC_X, DIM, MLP_DIM, F_BIAS|F_ADD
    stamp   #EP_ENCODE
    bl      _gpu_commit
    bl      _gpu_wait
    cbnz    w0, enc_fail
    cmp     x24, #0
    mov     x0, #EP_BLOCKS
    mov     x9, #EP_MLP
    csel    x0, x0, x9, eq
    bl      enc_stamp
    add     x20, x20, #LR_SIZE
    add     x21, x21, #1
    cmp     x21, #N_LAYERS
    b.lo    Lenc_block

    bl      _gpu_begin
    gln     x23, CTX_LN_POST_W
    gwait   #EP_POST
    ldr     x0, [x19, #ENC_H]
Lenc_ret:
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

    .p2align 4
enc_fail:
    mov     w0, #FD_STDERR
    load_address x1, msg_gpu_fail
    bl      _dprintf
    mov     w0, #1
    bl      _exit
