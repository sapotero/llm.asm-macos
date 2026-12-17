#include "lib.h"

#define NIBBLE_MASK 0x0f
#define NIBBLE_BITS 4
#define Q4_ROW_SHIFT 1
#define BF16_SHIFT 16
#define VEC_F32 8
#define Q8_MAX 127
#define CHUNK_SHIFT 1
#define ROWS_PER_BLOCK 4
#define FRAME 160
#define RESID_SCALE 254
#define BFRAME 240
#define B_ROW1 160
#define B_NBATCH 168
#define B_PREPS 176
#define B_OUT 192
#define B_SCR 208
#define INPUTS_PER_BLOCK 4
#define ROWS_PER_PAIR 2
#define CHUNK_BYTES 128
#define CHUNK_RESID 64
#define HALF_BYTES 32

.macro expand_u8 b
    uxtl    v16.8h, \b\().8b
    uxtl2   v17.8h, \b\().16b
    uxtl    v18.4s, v16.4h
    uxtl2   v19.4s, v16.8h
    uxtl    v20.4s, v17.4h
    uxtl2   v21.4s, v17.8h
    ucvtf   v18.4s, v18.4s
    ucvtf   v19.4s, v19.4s
    ucvtf   v20.4s, v20.4s
    ucvtf   v21.4s, v21.4s
.endm


.macro load_bf16 sreg, ptr
    ldrh    w12, [\ptr], #2
    lsl     w12, w12, #BF16_SHIFT
    fmov    \sreg, w12
.endm

.macro embed_block b
    expand_u8 \b
    mov     v22.16b, v29.16b
    mov     v23.16b, v29.16b
    mov     v24.16b, v29.16b
    mov     v25.16b, v29.16b
    fmla    v22.4s, v18.4s, v30.4s
    fmla    v23.4s, v19.4s, v30.4s
    fmla    v24.4s, v20.4s, v30.4s
    fmla    v25.4s, v21.4s, v30.4s
    stp     q22, q23, [x3], #32
    stp     q24, q25, [x3], #32
.endm

.macro absmax m, v
    fabs    v2.4s, \v\().4s
    fmax    \m\().4s, \m\().4s, v2.4s
.endm

.macro next_row w, s, b, pw, ps, pb, n
    add     \w, \pw, x8
    add     \s, \ps, x10
    add     \b, \pb, x10
    cmp     x12, #\n
    csel    \w, \w, \pw, gt
    csel    \s, \s, \ps, gt
    csel    \b, \b, \pb, gt
.endm

.macro zero4 a, b, c, d
    movi    \a\().16b, #0
    movi    \b\().16b, #0
    movi    \c\().16b, #0
    movi    \d\().16b, #0
.endm

.macro quant a, b, c, d, l
    fmul    \a\().4s, \a\().4s, v3.s[\l]
    fmul    \b\().4s, \b\().4s, v3.s[\l]
    fmul    \c\().4s, \c\().4s, v3.s[\l]
    fmul    \d\().4s, \d\().4s, v3.s[\l]
    fcvtns  v0.4s, \a\().4s
    fcvtns  v1.4s, \b\().4s
    fcvtns  v2.4s, \c\().4s
    fcvtns  v4.4s, \d\().4s
    scvtf   v5.4s, v0.4s
    scvtf   v7.4s, v1.4s
    fsub    \a\().4s, \a\().4s, v5.4s
    fsub    \b\().4s, \b\().4s, v7.4s
    scvtf   v5.4s, v2.4s
    scvtf   v7.4s, v4.4s
    fsub    \c\().4s, \c\().4s, v5.4s
    fsub    \d\().4s, \d\().4s, v7.4s
    fmul    \a\().4s, \a\().4s, v6.s[1]
    fmul    \b\().4s, \b\().4s, v6.s[1]
    fmul    \c\().4s, \c\().4s, v6.s[1]
    fmul    \d\().4s, \d\().4s, v6.s[1]
    fcvtns  \a\().4s, \a\().4s
    fcvtns  \b\().4s, \b\().4s
    fcvtns  \c\().4s, \c\().4s
    fcvtns  \d\().4s, \d\().4s
    narrow8 \a, \a, \b, \c, \d
    narrow8 \b, v0, v1, v2, v4
.endm

.macro narrow8 dst, a, b, c, d
    sqxtn   v5.4h, \a\().4s
    sqxtn2  v5.8h, \b\().4s
    sqxtn   v7.4h, \c\().4s
    sqxtn2  v7.8h, \d\().4s
    sqxtn   \dst\().8b, v5.8h
    sqxtn2  \dst\().16b, v7.8h
.endm

.macro half acc1, acc2, ptr, x0, x1, y0, y1
    ldr     q4, [\ptr], #16
    ushr    v5.16b, v4.16b, #NIBBLE_BITS
    and     v4.16b, v4.16b, v28.16b
    usdot   \acc1\().4s, v4.16b, \x0\().16b
    usdot   \acc2\().4s, v4.16b, \y0\().16b
    usdot   \acc1\().4s, v5.16b, \x1\().16b
    usdot   \acc2\().4s, v5.16b, \y1\().16b
.endm

.macro wrow a, b, c, d, ptr
    half  \a, \b, \ptr, v0, v1, v6, v7
    half  \c, \d, \ptr, v2, v3, v29, v30
.endm

.macro gstep
    ld1     {v0.16b-v3.16b}, [x26], #64
    ldp     q6, q7, [x26], #32
    ldp     q29, q30, [x26], #32
    wrow  v8, v9, v10, v11, x13
    wrow  v12, v13, v14, v15, x14
    wrow  v16, v17, v18, v19, x15
    wrow  v20, v21, v22, v23, x16
.endm

.macro reduce a0, a1, a2, a3, f, sp, bp, t0, t1, wg
    mla     \a1\().4s, \a0\().4s, v31.4s
    mla     \a3\().4s, \a2\().4s, v31.4s
    addp    \a1\().4s, \a1\().4s, \a3\().4s
    addp    \a1\().4s, \a1\().4s, \a1\().4s
    scvtf   \a1\().4s, \a1\().4s
.if \wg == 64
    ld1r    {v\t0\().4h}, [\sp], #2
    ld1r    {v\t1\().4h}, [\bp], #2
.else
    ldr     s\t0, [\sp], #4
    ldr     s\t1, [\bp], #4
.endif
    shll    v\t0\().4s, v\t0\().4h, #BF16_SHIFT
    shll    v\t1\().4s, v\t1\().4h, #BF16_SHIFT
    fmul    v\t0\().4s, v\t0\().4s, v29.4s
    fmla    \f\().4s, \a1\().4s, v\t0\().4s
    fmla    \f\().4s, v\t1\().4s, v30.4s
    zero4   \a0, \a1, \a2, \a3
.endm

.macro binput q, off, m0, m1, r0, r1
    ldp     q4, q6, [\q, #\off]
    ldp     q5, q7, [\q, #(CHUNK_RESID + \off)]
    usdot   \m0\().4s, v0.16b, v4.16b
    usdot   \m1\().4s, v2.16b, v4.16b
    usdot   \r0\().4s, v0.16b, v5.16b
    usdot   \r1\().4s, v2.16b, v5.16b
    usdot   \m0\().4s, v1.16b, v6.16b
    usdot   \m1\().4s, v3.16b, v6.16b
    usdot   \r0\().4s, v1.16b, v7.16b
    usdot   \r1\().4s, v3.16b, v7.16b
.endm

.macro bhalf off
    ldr     q0, [x9], #16
    ldr     q2, [x10], #16
    ushr    v1.16b, v0.16b, #NIBBLE_BITS
    and     v0.16b, v0.16b, v28.16b
    ushr    v3.16b, v2.16b, #NIBBLE_BITS
    and     v2.16b, v2.16b, v28.16b
    binput  x13, \off, v16, v20, v8, v12
    binput  x14, \off, v17, v21, v9, v13
    binput  x15, \off, v18, v22, v10, v14
    binput  x16, \off, v19, v23, v11, v15
.endm

.macro bsum s, t, u, m0, m1, m2, m3, r0, r1, r2, r3, prev
    addp    \s\().4s, \m0\().4s, \m1\().4s
    addp    \t\().4s, \m2\().4s, \m3\().4s
    addp    \s\().4s, \s\().4s, \t\().4s
    addp    \t\().4s, \r0\().4s, \r1\().4s
    addp    \u\().4s, \r2\().4s, \r3\().4s
    addp    \t\().4s, \t\().4s, \u\().4s
    mla     \t\().4s, \s\().4s, v31.4s
    sub     \s\().4s, \t\().4s, \prev\().4s
    mov     \prev\().16b, \t\().16b
    scvtf   \s\().4s, \s\().4s
.endm

.macro bgroup f0, f1, inc
    bsum    v0, v1, v2, v16, v17, v18, v19, v8, v9, v10, v11, v29
    bsum    v4, v5, v6, v20, v21, v22, v23, v12, v13, v14, v15, v30
    ld1     {v1.s}[0], [x25], x23
    ld1     {v2.s}[0], [x25], x24
    ld1     {v1.s}[1], [x26], x23
    ld1     {v2.s}[1], [x26], x24
    ld1     {v1.s}[2], [x27], x23
    ld1     {v2.s}[2], [x27], x24
    ld1     {v1.s}[3], [x28], x23
    ld1     {v2.s}[3], [x28], x24
    ldr     h3, [x1, x11]
    ldr     h5, [x2, x11]
    ldr     h6, [x1, x12]
    ldr     h7, [x2, x12]
.if \inc
    add     x11, x11, #2
    add     x12, x12, #2
.endif
    shll    v3.4s, v3.4h, #BF16_SHIFT
    shll    v5.4s, v5.4h, #BF16_SHIFT
    shll    v6.4s, v6.4h, #BF16_SHIFT
    shll    v7.4s, v7.4h, #BF16_SHIFT
    fmul    v3.4s, v1.4s, v3.s[0]
    fmul    v6.4s, v1.4s, v6.s[0]
    fmla    \f0\().4s, v0.4s, v3.4s
    fmla    \f1\().4s, v4.4s, v6.4s
    fmla    \f0\().4s, v2.4s, v5.s[0]
    fmla    \f1\().4s, v2.4s, v7.s[0]
.endm

.macro bptr q, p, j
    add     x6, x20, #\j
    cmp     x6, x5
    csel    x6, x6, x5, lt
    madd    \q, x6, x4, x3
    add     \p, \q, x21, lsl #2
.endm


    .arch_extension i8mm
    .text
    .globl  _matmul4_prep
    .p2align 4
_matmul4_prep:
    lsr     x5, x1, #(GROUP_SHIFT + CHUNK_SHIFT)
    cbz     x5, Lqp_done
    add     x3, x2, x1, lsl #1
    add     x4, x3, x5, lsl #3
    mov     w6, #Q8_MAX
    scvtf   s6, w6
    mov     w6, #RESID_SCALE
    scvtf   s7, w6
    mov     v6.s[1], v7.s[0]
Lqp_group:
    ld1     {v16.4s-v19.4s}, [x0], #64
    ld1     {v20.4s-v23.4s}, [x0], #64
    ld1     {v24.4s-v27.4s}, [x0], #64
    ld1     {v28.4s-v31.4s}, [x0], #64
    fadd    v0.4s, v16.4s, v17.4s
    fadd    v1.4s, v18.4s, v19.4s
    fadd    v2.4s, v20.4s, v21.4s
    fadd    v3.4s, v22.4s, v23.4s
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v1.4s, v24.4s, v25.4s
    fadd    v3.4s, v26.4s, v27.4s
    fadd    v1.4s, v1.4s, v3.4s
    fadd    v3.4s, v28.4s, v29.4s
    fadd    v4.4s, v30.4s, v31.4s
    fadd    v3.4s, v3.4s, v4.4s
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v1.4s, v1.4s, v3.4s
    faddp   v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s
    str     d0, [x4], #8
    fabs    v1.4s, v16.4s
    absmax  v1, v17
    absmax  v1, v18
    absmax  v1, v19
    absmax  v1, v20
    absmax  v1, v21
    absmax  v1, v22
    absmax  v1, v23
    fabs    v4.4s, v24.4s
    absmax  v4, v25
    absmax  v4, v26
    absmax  v4, v27
    absmax  v4, v28
    absmax  v4, v29
    absmax  v4, v30
    absmax  v4, v31
    fmaxp   v1.4s, v1.4s, v4.4s
    fmaxp   v1.4s, v1.4s, v1.4s
    dup     v7.2s, v6.s[0]
    dup     v5.2s, v6.s[1]
    fdiv    v2.2s, v1.2s, v7.2s
    fdiv    v2.2s, v2.2s, v5.2s
    str     d2, [x3], #8
    fdiv    v3.2s, v7.2s, v1.2s
    quant v16, v17, v18, v19, 0
    quant v20, v21, v22, v23, 0
    quant v24, v25, v26, v27, 1
    quant v28, v29, v30, v31, 1
    uzp1    v0.16b, v17.16b, v21.16b
    uzp2    v1.16b, v17.16b, v21.16b
    uzp1    v2.16b, v25.16b, v29.16b
    uzp2    v3.16b, v25.16b, v29.16b
    st1     {v0.16b-v3.16b}, [x2], #64
    uzp1    v0.16b, v16.16b, v20.16b
    uzp2    v1.16b, v16.16b, v20.16b
    uzp1    v2.16b, v24.16b, v28.16b
    uzp2    v3.16b, v24.16b, v28.16b
    st1     {v0.16b-v3.16b}, [x2], #64
    subs    x5, x5, #1
    b.ne    Lqp_group
Lqp_done:
    ret

.macro rows_fn name, wg
    .globl  \name
    .p2align 4
\name:
    cmp     x5, x6
    b.ge    Lq_ret\wg
    lsr     x8, x7, #(GROUP_SHIFT + CHUNK_SHIFT)
    cbz     x8, Lq_ret\wg
    stp     x29, x30, [sp, #-FRAME]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    stp     d8, d9, [sp, #96]
    stp     d10, d11, [sp, #112]
    stp     d12, d13, [sp, #128]
    stp     d14, d15, [sp, #144]
    lsr     x8, x7, #Q4_ROW_SHIFT
    lsr     x9, x7, #GROUP_SHIFT
.if \wg == 32
    lsl     x10, x9, #1
.else
    mov     x10, x9
.endif
    madd    x0, x5, x8, x0
    madd    x1, x5, x10, x1
    madd    x2, x5, x10, x2
    add     x4, x4, x5, lsl #2
    add     x11, x3, x7, lsl #1
    add     x7, x11, x9, lsl #2
    lsr     x9, x9, #CHUNK_SHIFT
    movi    v28.16b, #NIBBLE_MASK
    mov     w12, #RESID_SCALE
    dup     v31.4s, w12
Lq_block\wg:
    sub     x12, x6, x5
    mov     x13, x0
    mov     x17, x1
    mov     x22, x2
    next_row x14, x19, x23, x13, x17, x22, 1
    next_row x15, x20, x24, x14, x19, x23, 2
    next_row x16, x21, x25, x15, x20, x24, 3
    add     x1, x16, x8
    mov     x26, x3
    mov     x27, x11
    mov     x28, x7
    mov     x30, x9
    zero4   v8, v9, v10, v11
    zero4   v12, v13, v14, v15
    zero4   v16, v17, v18, v19
    zero4   v20, v21, v22, v23
    zero4   v24, v25, v26, v27
Lq_chunk\wg:
    prfm    pldl2strm, [x1]
    add     x1, x1, #CHUNK_BYTES
    gstep
    ldr     d29, [x27], #8
    ldr     d30, [x28], #8
    reduce v8, v9, v10, v11, v24, x17, x22, 0, 1, \wg
    reduce v12, v13, v14, v15, v25, x19, x23, 2, 3, \wg
    reduce v16, v17, v18, v19, v26, x20, x24, 4, 5, \wg
    reduce v20, v21, v22, v23, v27, x21, x25, 6, 7, \wg
    subs    x30, x30, #1
    b.ne    Lq_chunk\wg
    faddp   v24.4s, v24.4s, v25.4s
    faddp   v26.4s, v26.4s, v27.4s
    faddp   v24.4s, v24.4s, v26.4s
    cmp     x12, #ROWS_PER_BLOCK
    b.lt    Lq_tail\wg
    str     q24, [x4], #16
    mov     x0, x16
    mov     x1, x21
    mov     x2, x25
    add     x5, x5, #ROWS_PER_BLOCK
    cmp     x5, x6
    b.lt    Lq_block\wg
    b       Lq_done\wg
Lq_tail\wg:
    str     s24, [x4]
    cmp     x12, #2
    b.lt    Lq_done\wg
    mov     s0, v24.s[1]
    str     s0, [x4, #4]
    cmp     x12, #3
    b.lt    Lq_done\wg
    mov     s0, v24.s[2]
    str     s0, [x4, #8]
Lq_done\wg:
    ldp     d14, d15, [sp, #144]
    ldp     d12, d13, [sp, #128]
    ldp     d10, d11, [sp, #112]
    ldp     d8, d9, [sp, #96]
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #FRAME
Lq_ret\wg:
    ret
.endm

.macro batch_fn name, rows, wg
    .globl  \name
    .p2align 4
\name:
    ldp     x8, x9, [sp]
    ldr     x10, [sp, #16]
    cmp     x7, x8
    b.ge    Lb_ret\wg
    lsr     x11, x9, #(GROUP_SHIFT + 1)
    cbz     x11, Lb_ret\wg
    cmp     x10, #1
    b.lt    Lb_ret\wg
    b.gt    Lb_batch\wg
    mov     x4, x5
    mov     x5, x7
    mov     x6, x8
    mov     x7, x9
    b       \rows
Lb_batch\wg:
    stp     x29, x30, [sp, #-BFRAME]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    stp     d8, d9, [sp, #96]
    stp     d10, d11, [sp, #112]
    stp     d12, d13, [sp, #128]
    stp     d14, d15, [sp, #144]
    stp     x8, x10, [sp, #B_ROW1]
    stp     x3, x4, [sp, #B_PREPS]
    lsl     x6, x6, #2
    stp     x5, x6, [sp, #B_OUT]
    mov     x19, x7
    lsr     x21, x9, #Q4_ROW_SHIFT
    lsr     x22, x9, #GROUP_SHIFT
    lsl     x23, x22, #2
.if \wg == 32
    lsl     x22, x22, #1
.endif
    mov     x24, #4
    sub     x24, x24, x23
    movi    v28.16b, #NIBBLE_MASK
    mov     w12, #RESID_SCALE
    dup     v31.4s, w12
Lb_rows\wg:
    mov     x20, #0
Lb_inputs\wg:
    ldr     x8, [sp, #B_ROW1]
    sub     x8, x8, x19
    madd    x9, x19, x21, x0
    mul     x11, x19, x22
    cmp     x8, #1
    csel    x3, x21, xzr, gt
    add     x10, x9, x3
    csel    x3, x22, xzr, gt
    add     x12, x11, x3
    ldp     x3, x4, [sp, #B_PREPS]
    ldr     x5, [sp, #B_NBATCH]
    sub     x5, x5, #1
    bptr    x13, x25, 0
    bptr    x14, x26, 1
    bptr    x15, x27, 2
    bptr    x16, x28, 3
.if \wg == 32
    lsr     x17, x22, #2
.else
    lsr     x17, x22, #1
.endif
    zero4   v8, v9, v10, v11
    zero4   v12, v13, v14, v15
    zero4   v16, v17, v18, v19
    zero4   v20, v21, v22, v23
    zero4   v24, v25, v26, v27
    movi    v29.16b, #0
    movi    v30.16b, #0
Lb_chunk\wg:
    bhalf   0
    bgroup  v24, v25, (\wg == 32)
    bhalf   HALF_BYTES
    add     x13, x13, #CHUNK_BYTES
    add     x14, x14, #CHUNK_BYTES
    add     x15, x15, #CHUNK_BYTES
    add     x16, x16, #CHUNK_BYTES
    bgroup  v26, v27, 1
    subs    x17, x17, #1
    b.ne    Lb_chunk\wg
    fadd    v24.4s, v24.4s, v26.4s
    fadd    v25.4s, v25.4s, v27.4s
    stp     q24, q25, [sp, #B_SCR]
    ldp     x3, x6, [sp, #B_OUT]
    add     x3, x3, x19, lsl #2
    madd    x3, x20, x6, x3
    ldr     x5, [sp, #B_NBATCH]
    sub     x5, x5, x20
    mov     x4, #INPUTS_PER_BLOCK
    cmp     x5, x4
    csel    x5, x5, x4, lt
    add     x7, sp, #B_SCR
Lb_store\wg:
    ldr     w9, [x7], #4
    str     w9, [x3]
    cmp     x8, #1
    b.le    Lb_next\wg
    ldr     w9, [x7, #12]
    str     w9, [x3, #4]
Lb_next\wg:
    add     x3, x3, x6
    subs    x5, x5, #1
    b.ne    Lb_store\wg
    add     x20, x20, #INPUTS_PER_BLOCK
    ldr     x5, [sp, #B_NBATCH]
    cmp     x20, x5
    b.lt    Lb_inputs\wg
    add     x19, x19, #ROWS_PER_PAIR
    ldr     x8, [sp, #B_ROW1]
    cmp     x19, x8
    b.lt    Lb_rows\wg
    ldp     d14, d15, [sp, #144]
    ldp     d12, d13, [sp, #128]
    ldp     d10, d11, [sp, #112]
    ldp     d8, d9, [sp, #96]
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #BFRAME
Lb_ret\wg:
    ret
.endm

    rows_fn _matmul4_rows, 32
    rows_fn _matmul4_rows64, 64
    batch_fn _matmul4_rows_batch, _matmul4_rows, 32
    batch_fn _matmul4_rows_batch64, _matmul4_rows64, 64

    .globl  _embed_row8
    .p2align 4
_embed_row8:
    lsr     x4, x4, #GROUP_SHIFT
    cbz     x4, Lembed_done
Lembed_group:
    load_bf16 s30, x1
    load_bf16 s29, x2
    dup     v30.4s, v30.s[0]
    dup     v29.4s, v29.s[0]
    ldp     q0, q1, [x0], #32
    embed_block v0
    embed_block v1
    subs    x4, x4, #1
    b.ne    Lembed_group
Lembed_done:
    ret

    .globl  _embed_row4
    .p2align 4
_embed_row4:
    udiv    x4, x4, x5
    cbz     x4, Lembed4_done
    lsr     x5, x5, #GROUP_SHIFT
    movi    v28.16b, #NIBBLE_MASK
Lembed4_group:
    load_bf16 s30, x1
    load_bf16 s29, x2
    dup     v30.4s, v30.s[0]
    dup     v29.4s, v29.s[0]
    mov     x6, x5
Lembed4_block:
    ldr     q0, [x0], #16
    ushr    v1.16b, v0.16b, #NIBBLE_BITS
    and     v0.16b, v0.16b, v28.16b
    zip2    v2.16b, v0.16b, v1.16b
    zip1    v0.16b, v0.16b, v1.16b
    embed_block v0
    embed_block v2
    subs    x6, x6, #1
    b.ne    Lembed4_block
    subs    x4, x4, #1
    b.ne    Lembed4_group
Lembed4_done:
    ret

    .globl  _dot_bf16_rows
    .p2align 4
_dot_bf16_rows:
    cbz     x3, Ldotb_done
    and     x5, x4, #-(2 * VEC_F32)
Ldotb_row:
    mov     x6, x1
    mov     x7, x5
    movi    v16.16b, #0
    movi    v17.16b, #0
    movi    v18.16b, #0
    movi    v19.16b, #0
    cbz     x7, Ldotb_tail
Ldotb_step:
    ldp     q0, q5, [x0], #32
    shll    v1.4s, v0.4h, #BF16_SHIFT
    shll2   v2.4s, v0.8h, #BF16_SHIFT
    shll    v6.4s, v5.4h, #BF16_SHIFT
    shll2   v7.4s, v5.8h, #BF16_SHIFT
    ldp     q3, q4, [x6], #32
    ldp     q20, q21, [x6], #32
    fmla    v16.4s, v1.4s, v3.4s
    fmla    v17.4s, v2.4s, v4.4s
    fmla    v18.4s, v6.4s, v20.4s
    fmla    v19.4s, v7.4s, v21.4s
    subs    x7, x7, #(2 * VEC_F32)
    b.ne    Ldotb_step
Ldotb_tail:
    fadd    v16.4s, v16.4s, v17.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v16.4s, v16.4s, v18.4s
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s16, v16.2s
    sub     x7, x4, x5
    cbz     x7, Ldotb_store
Ldotb_scalar:
    load_bf16 s1, x0
    ldr     s2, [x6], #4
    fmadd   s16, s1, s2, s16
    subs    x7, x7, #1
    b.ne    Ldotb_scalar
Ldotb_store:
    str     s16, [x2], #4
    subs    x3, x3, #1
    b.ne    Ldotb_row
Ldotb_done:
    ret

    .globl  _f32_to_f16
    .p2align 4
_f32_to_f16:
    and     x3, x2, #-VEC_F32
    sub     x2, x2, x3
    cbz     x3, Lh_tail
Lh_step:
    ldp     q0, q1, [x0], #32
    fcvtn   v2.4h, v0.4s
    fcvtn2  v2.8h, v1.4s
    str     q2, [x1], #16
    subs    x3, x3, #VEC_F32
    b.ne    Lh_step
Lh_tail:
    cbz     x2, Lh_done
Lh_scalar:
    ldr     s0, [x0], #4
    fcvt    h0, s0
    str     h0, [x1], #2
    subs    x2, x2, #1
    b.ne    Lh_scalar
Lh_done:
    ret
