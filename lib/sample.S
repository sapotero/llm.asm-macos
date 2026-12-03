#include "lib.h"

#define CAND_MAX 256
#define CAND_BYTES (CAND_MAX * 4)
#define LOGPROB_MAX 32
#define LOGPROB_BYTES (LOGPROB_MAX * 4)

    .text

    .globl  _sample_token
    .p2align 4
_sample_token:
    fcmp    s0, #0.0
    b.gt    Lsample_soft
    ldr     s1, [x0]
    mov     x10, #0
    fcmp    s1, s1
    b.vs    Lsample_greedy_done
    dup     v1.4s, v1.s[0]
    mov     v2.16b, v1.16b
    mov     v3.16b, v1.16b
    mov     v4.16b, v1.16b
    and     x11, x1, #~15
    mov     x12, x0
Lsample_greedy_vmax:
    cmp     x10, x11
    b.hs    Lsample_greedy_vmax_done
    ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x12], #64
    fcmgt   v20.4s, v16.4s, v1.4s
    fcmgt   v21.4s, v17.4s, v2.4s
    fcmgt   v22.4s, v18.4s, v3.4s
    fcmgt   v23.4s, v19.4s, v4.4s
    bit     v1.16b, v16.16b, v20.16b
    bit     v2.16b, v17.16b, v21.16b
    bit     v3.16b, v18.16b, v22.16b
    bit     v4.16b, v19.16b, v23.16b
    add     x10, x10, #16
    b       Lsample_greedy_vmax
Lsample_greedy_vmax_done:
    fmax    v1.4s, v1.4s, v2.4s
    fmax    v3.4s, v3.4s, v4.4s
    fmax    v1.4s, v1.4s, v3.4s
    fmaxv   s1, v1.4s
Lsample_greedy_tmax:
    cmp     x10, x1
    b.hs    Lsample_greedy_tmax_done
    ldr     s2, [x0, x10, lsl #2]
    fcmp    s2, s1
    b.le    Lsample_greedy_tmax_next
    fmov    s1, s2
Lsample_greedy_tmax_next:
    add     x10, x10, #1
    b       Lsample_greedy_tmax
Lsample_greedy_tmax_done:
    dup     v1.4s, v1.s[0]
    mov     x10, #0
    mov     x12, x0
Lsample_greedy_vfind:
    cmp     x10, x11
    b.hs    Lsample_greedy_find
    ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x12], #64
    fcmeq   v16.4s, v16.4s, v1.4s
    fcmeq   v17.4s, v17.4s, v1.4s
    fcmeq   v18.4s, v18.4s, v1.4s
    fcmeq   v19.4s, v19.4s, v1.4s
    orr     v16.16b, v16.16b, v17.16b
    orr     v18.16b, v18.16b, v19.16b
    orr     v16.16b, v16.16b, v18.16b
    umaxv   s16, v16.4s
    fmov    w13, s16
    cbnz    w13, Lsample_greedy_find
    add     x10, x10, #16
    b       Lsample_greedy_vfind
Lsample_greedy_find:
    ldr     s2, [x0, x10, lsl #2]
    fcmp    s2, s1
    b.eq    Lsample_greedy_done
    add     x10, x10, #1
    b       Lsample_greedy_find
Lsample_greedy_done:
    mov     w0, w10
    ret

Lsample_soft:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     d8, d9, [sp, #64]
    stp     d10, d11, [sp, #80]
    sub     sp, sp, #(2 * CAND_BYTES)
    mov     x19, x0
    mov     x20, x1
    mov     x22, x3
    fmov    s8, #1.0
    fdiv    s8, s8, s0
    fmov    s9, s1
    mov     x9, #CAND_MAX
    sub     x10, x2, #1
    cmp     x10, #(CAND_MAX - 1)
    csel    x21, x2, x9, lo
    cmp     x21, x20
    csel    x21, x21, x20, ls
    mov     x2, x21
    mov     x3, sp
    add     x4, sp, #CAND_BYTES
    mov     x5, #1
    bl      _topk_f32
    mov     x23, x0
    mov     w0, #0
    cbz     x23, Lsample_return
    ldr     s10, [sp]
    mov     x0, x19
    mov     x1, x20
    fmov    s0, s10
    fmov    s1, s8
    bl      _sumexp_f32
    fmov    s11, s0
    mov     x9, #0
Lsample_shift:
    ldr     s0, [sp, x9, lsl #2]
    fsub    s0, s0, s10
    fmul    s0, s0, s8
    str     s0, [sp, x9, lsl #2]
    add     x9, x9, #1
    cmp     x9, x23
    b.lo    Lsample_shift
    mov     x0, sp
    mov     x1, x23
    bl      _exp_f32
    fmul    s9, s9, s11
    movi    d0, #0
    mov     x9, #0
Lsample_cum:
    cmp     x9, x23
    b.hs    Lsample_cum_done
    ldr     s1, [sp, x9, lsl #2]
    fcmp    s1, #0.0
    b.le    Lsample_cum_done
    fadd    s0, s0, s1
    add     x9, x9, #1
    fcmp    s0, s9
    b.lt    Lsample_cum
Lsample_cum_done:
    cmp     x9, #1
    csinc   x24, x9, xzr, hs
    ldr     x8, [x22]
    eor     x8, x8, x8, lsr #XORSHIFT_A
    eor     x8, x8, x8, lsl #XORSHIFT_B
    eor     x8, x8, x8, lsr #XORSHIFT_C
    str     x8, [x22]
    mov     x9, #XORSHIFT_MULT_W0
    movk    x9, #XORSHIFT_MULT_W1, lsl #16
    movk    x9, #XORSHIFT_MULT_W2, lsl #32
    movk    x9, #XORSHIFT_MULT_W3, lsl #48
    mul     x8, x8, x9
    lsr     x8, x8, #(64 - UNIFORM_BITS)
    ucvtf   s1, w8, #UNIFORM_BITS
    fmul    s1, s1, s0
    movi    d2, #0
    mov     x9, #0
Lsample_pick:
    ldr     s3, [sp, x9, lsl #2]
    fadd    s2, s2, s3
    fcmp    s1, s2
    b.lt    Lsample_picked
    add     x9, x9, #1
    cmp     x9, x24
    b.lo    Lsample_pick
    sub     x9, x24, #1
Lsample_picked:
    add     x10, sp, #CAND_BYTES
    ldr     w0, [x10, x9, lsl #2]
Lsample_return:
    add     sp, sp, #(2 * CAND_BYTES)
    ldp     d10, d11, [sp, #80]
    ldp     d8, d9, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

    .globl  _apply_penalties
    .p2align 4
_apply_penalties:
    dup     v5.4s, v0.s[0]
    dup     v6.4s, v1.s[0]
    subs    x2, x2, #4
    b.lo    Lpenalty_tail
Lpenalty_quad:
    ldr     d2, [x1], #8
    ushll   v2.4s, v2.4h, #0
    cmtst   v3.4s, v2.4s, v2.4s
    ucvtf   v2.4s, v2.4s
    and     v3.16b, v3.16b, v5.16b
    fmla    v3.4s, v2.4s, v6.4s
    ldr     q4, [x0]
    fsub    v4.4s, v4.4s, v3.4s
    str     q4, [x0], #16
    subs    x2, x2, #4
    b.hs    Lpenalty_quad
Lpenalty_tail:
    adds    x2, x2, #4
    b.eq    Lpenalty_done
Lpenalty_single:
    ldr     h2, [x1], #2
    ushll   v2.4s, v2.4h, #0
    cmtst   v3.4s, v2.4s, v2.4s
    ucvtf   v2.4s, v2.4s
    and     v3.16b, v3.16b, v5.16b
    fmla    v3.4s, v2.4s, v6.4s
    ldr     s4, [x0]
    fsub    s4, s4, s3
    str     s4, [x0], #4
    subs    x2, x2, #1
    b.ne    Lpenalty_single
Lpenalty_done:
    ret

    .globl  _apply_mask
    .p2align 4
_apply_mask:
    cbz     x2, Lmask_done
    movz    w9, #0xff80, lsl #16
    mov     x10, #0
Lmask_step:
    lsr     x11, x10, #3
    ldrb    w12, [x1, x11]
    and     x13, x10, #7
    lsr     w12, w12, w13
    tbnz    w12, #0, Lmask_next
    str     w9, [x0, x10, lsl #2]
Lmask_next:
    add     x10, x10, #1
    cmp     x10, x2
    b.lo    Lmask_step
Lmask_done:
    ret

    .globl  _top_logprobs
    .p2align 4
_top_logprobs:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    str     d8, [sp, #64]
    sub     sp, sp, #(2 * LOGPROB_BYTES)
    mov     x19, x0
    mov     x20, x1
    mov     x9, #LOGPROB_MAX
    cmp     x2, x9
    csel    x21, x2, x9, ls
    mov     x22, x3
    mov     x23, x4
    cmp     x21, #1
    csinc   x2, x21, xzr, hs
    mov     x3, sp
    add     x4, sp, #LOGPROB_BYTES
    mov     x5, #0
    bl      _topk_f32
    cmp     x0, x21
    csel    x24, x0, x21, lo
    ldr     s8, [sp]
    mov     x0, x19
    mov     x1, x20
    fmov    s0, s8
    fmov    s1, #1.0
    bl      _sumexp_f32
    bl      _logf
    fadd    s8, s8, s0
    mov     x9, #0
    add     x10, sp, #LOGPROB_BYTES
Llogprob_copy:
    cmp     x9, x24
    b.hs    Llogprob_done
    ldr     w11, [x10, x9, lsl #2]
    str     w11, [x22, x9, lsl #2]
    ldr     s0, [sp, x9, lsl #2]
    fsub    s0, s0, s8
    str     s0, [x23, x9, lsl #2]
    add     x9, x9, #1
    b       Llogprob_copy
Llogprob_done:
    fmov    s0, s8
    add     sp, sp, #(2 * LOGPROB_BYTES)
    ldr     d8, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret
