#include "lib.h"

#define Q_BYTES (ATTN_HEAD_DIM * 4)
#define GROUP_BYTES (Q_BYTES * 8)
#define ROW_BYTES (ATTN_HEAD_DIM * 2)
#define TILE 32
#define BLOCK_FRAME (144 + (TILE + 1) * 32)

.macro qdot a, b
    ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x10], x13
    fmla    \a\().4s, v0.4s, v24.4s
    fmla    \a\().4s, v1.4s, v25.4s
    fmla    \a\().4s, v2.4s, v26.4s
    fmla    \a\().4s, v3.4s, v27.4s
    fmla    \b\().4s, v0.4s, v28.4s
    fmla    \b\().4s, v1.4s, v29.4s
    fmla    \b\().4s, v2.4s, v30.4s
    fmla    \b\().4s, v3.4s, v31.4s
.endm

.macro kchunk
    ld1     {v4.8h, v5.8h}, [x20], #32
    ld1     {v6.8h, v7.8h}, [x15], #32
    fcvtl   v24.4s, v4.4h
    fcvtl2  v25.4s, v4.8h
    fcvtl   v26.4s, v5.4h
    fcvtl2  v27.4s, v5.8h
    fcvtl   v28.4s, v6.4h
    fcvtl2  v29.4s, v6.8h
    fcvtl   v30.4s, v7.4h
    fcvtl2  v31.4s, v7.8h
    qdot    v16, v8
    qdot    v17, v9
    qdot    v18, v10
    qdot    v19, v11
    qdot    v20, v12
    qdot    v21, v13
    qdot    v22, v14
    qdot    v23, v15
    sub     x10, x10, #(GROUP_BYTES - 64)
.endm

.macro vrow a, b, s
    fmla    v\a\().4s, v0.4s, \s
    fmla    v\b\().4s, v1.4s, \s
.endm

.macro omerge a, b, s, off
    ldr     q4, [x12, #\off]
    ldr     q5, [x12, #(\off + 16)]
    fmla    v\a\().4s, v4.4s, \s
    fmla    v\b\().4s, v5.4s, \s
    str     q\a, [x12, #\off]
    str     q\b, [x12, #(\off + 16)]
.endm

    .text

    .globl  _attn_block
    .p2align 4
_attn_block:
    sub     sp, sp, #BLOCK_FRAME
    stp     x29, x30, [sp]
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    str     x25, [sp, #64]
    stp     d8, d9, [sp, #80]
    stp     d10, d11, [sp, #96]
    stp     d12, d13, [sp, #112]
    stp     d14, d15, [sp, #128]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    add     x25, sp, #144
    movi    v0.16b, #0
    movz    w9, #0xff80, lsl #16
    dup     v1.4s, w9
    stp     q1, q1, [x4], #32
    mov     x9, #((ATTN_PART_BYTES - 32) / 32)
Lblock_zero:
    stp     q0, q0, [x4], #32
    subs    x9, x9, #1
    b.ne    Lblock_zero
Ltile:
    cbz     x22, Lblock_done
    mov     x24, #TILE
    cmp     x22, x24
    csel    x24, x22, x24, lo
    sub     x22, x22, x24
    mov     x13, #Q_BYTES
    mov     x14, x25
    mov     x11, x24
    mov     x9, x20
Lscore:
    add     x15, x20, #ROW_BYTES
    cmp     x11, #1
    csel    x15, x20, x15, eq
    movi    v8.16b, #0
    movi    v9.16b, #0
    movi    v10.16b, #0
    movi    v11.16b, #0
    movi    v12.16b, #0
    movi    v13.16b, #0
    movi    v14.16b, #0
    movi    v15.16b, #0
    movi    v16.16b, #0
    movi    v17.16b, #0
    movi    v18.16b, #0
    movi    v19.16b, #0
    movi    v20.16b, #0
    movi    v21.16b, #0
    movi    v22.16b, #0
    movi    v23.16b, #0
    mov     x10, x19
    kchunk
    kchunk
    kchunk
    kchunk
    kchunk
    kchunk
    kchunk
    kchunk
    faddp   v16.4s, v16.4s, v17.4s
    faddp   v18.4s, v18.4s, v19.4s
    faddp   v20.4s, v20.4s, v21.4s
    faddp   v22.4s, v22.4s, v23.4s
    faddp   v16.4s, v16.4s, v18.4s
    faddp   v20.4s, v20.4s, v22.4s
    faddp   v8.4s, v8.4s, v9.4s
    faddp   v10.4s, v10.4s, v11.4s
    faddp   v12.4s, v12.4s, v13.4s
    faddp   v14.4s, v14.4s, v15.4s
    faddp   v8.4s, v8.4s, v10.4s
    faddp   v12.4s, v12.4s, v14.4s
    stp     q16, q20, [x14], #32
    stp     q8, q12, [x14], #32
    mov     x20, x15
    subs    x11, x11, #2
    b.gt    Lscore
    add     x20, x9, x24, lsl #8
    ldp     q0, q1, [x23]
    mov     v2.16b, v0.16b
    mov     v3.16b, v1.16b
    mov     x14, x25
    mov     x11, x24
Ltile_max:
    ldp     q4, q5, [x14], #32
    fmax    v2.4s, v2.4s, v4.4s
    fmax    v3.4s, v3.4s, v5.4s
    subs    x11, x11, #1
    b.ne    Ltile_max
    stp     q2, q3, [x23]
    fsub    v0.4s, v0.4s, v2.4s
    fsub    v1.4s, v1.4s, v3.4s
    stp     q0, q1, [x14]
    mov     x14, x25
    mov     x11, x24
Ltile_shift:
    ldp     q4, q5, [x14]
    fsub    v4.4s, v4.4s, v2.4s
    fsub    v5.4s, v5.4s, v3.4s
    stp     q4, q5, [x14], #32
    subs    x11, x11, #1
    b.ne    Ltile_shift
    mov     x0, x25
    lsl     x1, x24, #3
    add     x1, x1, #8
    bl      _exp_f32
    add     x14, x25, x24, lsl #5
    ldp     q6, q7, [x14]
    movi    v0.16b, #0
    movi    v1.16b, #0
    mov     x14, x25
    mov     x11, x24
Ltile_sum:
    ldp     q4, q5, [x14], #32
    fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    subs    x11, x11, #1
    b.ne    Ltile_sum
    ldp     q4, q5, [x23, #32]
    fmla    v0.4s, v4.4s, v6.4s
    fmla    v1.4s, v5.4s, v7.4s
    stp     q0, q1, [x23, #32]
    add     x12, x23, #ATTN_PART_O
    mov     x15, x21
    mov     x13, #ROW_BYTES
    mov     x10, #(ATTN_HEAD_DIM / 8)
Lvalue_chunk:
    movi    v16.16b, #0
    movi    v17.16b, #0
    movi    v18.16b, #0
    movi    v19.16b, #0
    movi    v20.16b, #0
    movi    v21.16b, #0
    movi    v22.16b, #0
    movi    v23.16b, #0
    movi    v24.16b, #0
    movi    v25.16b, #0
    movi    v26.16b, #0
    movi    v27.16b, #0
    movi    v28.16b, #0
    movi    v29.16b, #0
    movi    v30.16b, #0
    movi    v31.16b, #0
    mov     x9, x15
    mov     x14, x25
    mov     x11, x24
Lvalue_row:
    ld1     {v4.8h}, [x9], x13
    fcvtl   v0.4s, v4.4h
    fcvtl2  v1.4s, v4.8h
    ldp     q2, q3, [x14], #32
    vrow    16, 17, v2.s[0]
    vrow    18, 19, v2.s[1]
    vrow    20, 21, v2.s[2]
    vrow    22, 23, v2.s[3]
    vrow    24, 25, v3.s[0]
    vrow    26, 27, v3.s[1]
    vrow    28, 29, v3.s[2]
    vrow    30, 31, v3.s[3]
    subs    x11, x11, #1
    b.ne    Lvalue_row
    omerge  16, 17, v6.s[0], 0
    omerge  18, 19, v6.s[1], Q_BYTES
    omerge  20, 21, v6.s[2], (Q_BYTES * 2)
    omerge  22, 23, v6.s[3], (Q_BYTES * 3)
    omerge  24, 25, v7.s[0], (Q_BYTES * 4)
    omerge  26, 27, v7.s[1], (Q_BYTES * 5)
    omerge  28, 29, v7.s[2], (Q_BYTES * 6)
    omerge  30, 31, v7.s[3], (Q_BYTES * 7)
    add     x12, x12, #32
    add     x15, x15, #16
    subs    x10, x10, #1
    b.ne    Lvalue_chunk
    mul     x9, x24, x13
    add     x21, x21, x9
    b       Ltile
Lblock_done:
    ldp     d14, d15, [sp, #128]
    ldp     d12, d13, [sp, #112]
    ldp     d10, d11, [sp, #96]
    ldp     d8, d9, [sp, #80]
    ldr     x25, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp]
    add     sp, sp, #BLOCK_FRAME
    ret

    .globl  _attn_merge
    .p2align 4
_attn_merge:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    lsl     x23, x4, #3
    mov     x19, x0
    mov     x20, x1
    mov     x21, x3
    add     x9, x1, #1
    lsl     x9, x9, #5
    sub     sp, sp, x9
    mov     x22, sp
    mov     x11, #ATTN_PART_BYTES
    ldp     q0, q1, [x2]
    mov     v2.16b, v0.16b
    mov     v3.16b, v1.16b
    mov     x9, x0
    mov     x10, x1
Lmerge_max:
    ldp     q4, q5, [x9]
    fmax    v2.4s, v2.4s, v4.4s
    fmax    v3.4s, v3.4s, v5.4s
    add     x9, x9, x11
    subs    x10, x10, #1
    b.ne    Lmerge_max
    mov     x9, x0
    mov     x10, x1
    mov     x12, x22
Lmerge_shift:
    ldp     q4, q5, [x9]
    fsub    v4.4s, v4.4s, v2.4s
    fsub    v5.4s, v5.4s, v3.4s
    stp     q4, q5, [x12], #32
    add     x9, x9, x11
    subs    x10, x10, #1
    b.ne    Lmerge_shift
    fsub    v0.4s, v0.4s, v2.4s
    fsub    v1.4s, v1.4s, v3.4s
    stp     q0, q1, [x12]
    mov     x0, x22
    add     x1, x20, #1
    lsl     x1, x1, #3
    bl      _exp_f32
    add     x12, x22, x20, lsl #5
    ldp     q0, q1, [x12]
    add     x9, x19, #32
    mov     x10, x20
    mov     x11, #ATTN_PART_BYTES
    mov     x12, x22
Lmerge_sum:
    ldp     q4, q5, [x9]
    ldp     q6, q7, [x12], #32
    fmla    v0.4s, v4.4s, v6.4s
    fmla    v1.4s, v5.4s, v7.4s
    add     x9, x9, x11
    subs    x10, x10, #1
    b.ne    Lmerge_sum
    fmov    v4.4s, #1.0
    fdiv    v0.4s, v4.4s, v0.4s
    fdiv    v1.4s, v4.4s, v1.4s
    mov     x12, x22
    mov     x10, x20
Lmerge_scale:
    ldp     q4, q5, [x12]
    fmul    v4.4s, v4.4s, v0.4s
    fmul    v5.4s, v5.4s, v1.4s
    stp     q4, q5, [x12], #32
    subs    x10, x10, #1
    b.ne    Lmerge_scale
    mov     x13, #0
Lmerge_out:
    movi    v16.16b, #0
    movi    v17.16b, #0
    movi    v18.16b, #0
    movi    v19.16b, #0
    add     x9, x19, #ATTN_PART_O
    add     x9, x9, x13, lsl #6
    lsr     x12, x13, #3
    add     x12, x22, x12, lsl #2
    mov     x10, x20
Lmerge_part:
    ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x9], x11
    ldr     s0, [x12], #32
    fmla    v16.4s, v4.4s, v0.s[0]
    fmla    v17.4s, v5.4s, v0.s[0]
    fmla    v18.4s, v6.4s, v0.s[0]
    fmla    v19.4s, v7.4s, v0.s[0]
    subs    x10, x10, #1
    b.ne    Lmerge_part
    st1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x21], #64
    add     x13, x13, #1
    cmp     x13, x23
    b.ne    Lmerge_out
    mov     sp, x29
    ldr     x23, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
