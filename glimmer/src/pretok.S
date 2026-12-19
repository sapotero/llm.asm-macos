#include "defs.h"

#define M_OTHER 0x1
#define M_U 0x7A
#define M_W 0x74
#define M_A 0x741
#define M_N 0x80
#define M_P 0x341
#define M_WS 0x400
#define NUM_RUN 3
#define CP_LF 10
#define CP_CR 13
#define CP_SPACE 0x20
#define CP_APOS 0x27
#define CP_SLASH 0x2F
#define CP_LONG_S 0x17F
#define ASCII_LOWER 0x20

.macro emit reg
    cmp     x23, x22
    b.ge    Lemit\@
    str     \reg, [x21, x23, lsl #2]
Lemit\@:
    add     x23, x23, #1
.endm

.macro push_frame
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x24, x25, [sp, #16]
    stp     x26, x27, [sp, #32]
    str     x28, [sp, #48]
.endm

.macro pop_frame
    ldp     x24, x25, [sp, #16]
    ldp     x26, x27, [sp, #32]
    ldr     x28, [sp, #48]
    ldp     x29, x30, [sp], #64
.endm

    .text
    .globl _pretok_split
    .p2align 2
_pretok_split:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, #0
    mov     x25, #0
    mov     x26, #0
Lsplit_loop:
    cmp     x25, x20
    b.ge    Lsplit_end
    mov     x0, x25
    mov     x1, x20
    bl      Lmatch
    cbz     x0, Lsplit_skip
    mov     x28, x0
    cmp     x26, x25
    b.hs    1f
    emit    w25
1:  emit    w28
    mov     x25, x28
    mov     x26, x28
    b       Lsplit_loop
Lsplit_skip:
    mov     x0, x25
    bl      Ldecode
    mov     x25, x2
    b       Lsplit_loop
Lsplit_end:
    cmp     x26, x20
    b.ge    1f
    emit    w20
1:  mov     x0, x23
    mov     x1, #-1
    cmp     x23, x22
    csel    x0, x1, x0, gt
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret

    .p2align 2
Lmatch:
    push_frame
    mov     x24, x1
    mov     x25, x0
    bl      Ldecode
    mov     x27, x2
    mov     w28, w1
    mov     x26, #0
    mov     w4, #M_A
    tst     w3, w4
    b.eq    1f
    cmp     w28, #CP_LF
    b.eq    1f
    cmp     w28, #CP_CR
    b.eq    1f
    mov     x26, #1
    mov     x0, x27
    bl      Lalt1
    cbnz    x0, Lmatch_ret
1:  mov     x0, x25
    bl      Lalt1
    cbnz    x0, Lmatch_ret
    cbz     x26, 2f
    mov     x0, x27
    bl      Lalt2
    cbnz    x0, Lmatch_ret
2:  mov     x0, x25
    bl      Lalt2
    cbnz    x0, Lmatch_ret
    mov     x0, x25
    bl      Ldecode
    tst     w3, #M_N
    b.eq    Lmatch_punct
    mov     x10, x27
    mov     x11, #1
Lmatch_num:
    cmp     x11, #NUM_RUN
    b.hs    Lmatch_x10
    cmp     x10, x24
    b.hs    Lmatch_x10
    mov     x0, x10
    bl      Ldecode
    tst     w3, #M_N
    b.eq    Lmatch_x10
    mov     x10, x2
    add     x11, x11, #1
    b       Lmatch_num
Lmatch_punct:
    mov     x10, x25
    cmp     w28, #CP_SPACE
    csel    x10, x27, x10, eq
    mov     x11, x10
    mov     w12, #M_P
3:  cmp     x10, x24
    b.hs    4f
    mov     x0, x10
    bl      Ldecode
    tst     w3, w12
    b.eq    4f
    mov     x10, x2
    b       3b
4:  cmp     x10, x11
    b.eq    Lmatch_ws
5:  cmp     x10, x24
    b.hs    Lmatch_x10
    mov     x0, x10
    bl      Ldecode
    cmp     w1, #CP_LF
    b.eq    6f
    cmp     w1, #CP_SLASH
    b.eq    6f
    cmp     w1, #CP_CR
    b.ne    Lmatch_x10
6:  mov     x10, x2
    b       5b
Lmatch_ws:
    mov     x10, x25
    mov     x11, #0
    mov     x12, x25
7:  cmp     x10, x24
    b.hs    9f
    mov     x0, x10
    bl      Ldecode
    tst     w3, #M_WS
    b.eq    9f
    cmp     w1, #CP_LF
    b.eq    8f
    cmp     w1, #CP_CR
    b.ne    10f
8:  mov     x11, x2
10: mov     x12, x10
    mov     x10, x2
    b       7b
9:  mov     x0, #0
    cmp     x10, x25
    b.eq    Lmatch_ret
    mov     x0, x11
    cbnz    x11, Lmatch_ret
    cmp     x10, x24
    b.hs    Lmatch_x10
    mov     x0, x12
    cmp     x12, x25
    b.hi    Lmatch_ret
Lmatch_x10:
    mov     x0, x10
Lmatch_ret:
    pop_frame
    ret

    .p2align 2
Lalt1:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     x10, x0
    mov     x11, #-1
    mov     w12, #M_U
    mov     w13, #M_W
1:  cmp     x10, x24
    b.hs    3f
    mov     x0, x10
    bl      Ldecode
    tst     w3, w12
    b.eq    2f
    tst     w3, w13
    csel    x11, x10, x11, ne
    mov     x10, x2
    b       1b
2:  tst     w3, w13
    b.ne    Lwrun
3:  tbnz    x11, #63, Lalt_fail
    mov     x10, x11
    b       Lwrun

    .p2align 2
Lalt2:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     x10, x0
    mov     x14, x0
    mov     w12, #M_U
    mov     w13, #M_W
1:  cmp     x10, x24
    b.hs    2f
    mov     x0, x10
    bl      Ldecode
    tst     w3, w12
    b.eq    2f
    mov     x10, x2
    b       1b
2:  cmp     x10, x14
    b.eq    Lalt_fail
Lwrun:
    cmp     x10, x24
    b.hs    Lcontr
    mov     x0, x10
    bl      Ldecode
    tst     w3, w13
    b.eq    Lcontr
    mov     x10, x2
    b       Lwrun
Lcontr:
    cmp     x10, x24
    b.hs    Lalt_done
    mov     x0, x10
    bl      Ldecode
    cmp     w1, #CP_APOS
    b.ne    Lalt_done
    cmp     x2, x24
    b.hs    Lalt_done
    mov     x0, x2
    bl      Ldecode
    orr     w4, w1, #ASCII_LOWER
    mov     w5, #CP_LONG_S
    cmp     w1, w5
    b.eq    Lcontr_one
    cmp     w4, #'s'
    b.eq    Lcontr_one
    cmp     w4, #'t'
    b.eq    Lcontr_one
    cmp     w4, #'m'
    b.eq    Lcontr_one
    cmp     w4, #'d'
    b.eq    Lcontr_one
    mov     w6, #'e'
    cmp     w4, #'r'
    b.eq    Lcontr_two
    cmp     w4, #'v'
    b.eq    Lcontr_two
    mov     w6, #'l'
    cmp     w4, #'l'
    b.ne    Lalt_done
Lcontr_two:
    cmp     x2, x24
    b.hs    Lalt_done
    mov     x0, x2
    mov     w15, w6
    bl      Ldecode
    orr     w4, w1, #ASCII_LOWER
    cmp     w4, w15
    b.ne    Lalt_done
Lcontr_one:
    mov     x10, x2
Lalt_done:
    mov     x0, x10
    ldp     x29, x30, [sp], #16
    ret
Lalt_fail:
    mov     x0, #0
    ldp     x29, x30, [sp], #16
    ret

    .p2align 2
Ldecode:
    add     x9, x19, x0
    ldrb    w1, [x9]
    add     x2, x0, #1
    cmp     w1, #0x80
    b.lo    Lclass
    cmp     w1, #0xC2
    b.lo    Linvalid
    cmp     w1, #0xE0
    b.lo    Ldec2
    cmp     w1, #0xF0
    b.lo    Ldec3
    cmp     w1, #0xF4
    b.hi    Linvalid
    add     x4, x0, #3
    cmp     x4, x20
    b.hs    Linvalid
    mov     w6, #0x80
    mov     w7, #0xBF
    cmp     w1, #0xF0
    mov     w8, #0x90
    csel    w6, w8, w6, eq
    cmp     w1, #0xF4
    mov     w8, #0x8F
    csel    w7, w8, w7, eq
    ldrb    w5, [x9, #1]
    cmp     w5, w6
    b.lo    Linvalid
    cmp     w5, w7
    b.hi    Linvalid
    and     w4, w1, #0x7
    and     w5, w5, #0x3F
    lsl     w4, w4, #18
    orr     w4, w4, w5, lsl #12
    ldrb    w5, [x9, #2]
    sub     w8, w5, #0x80
    cmp     w8, #0x3F
    b.hi    Linvalid
    orr     w4, w4, w8, lsl #6
    ldrb    w5, [x9, #3]
    sub     w8, w5, #0x80
    cmp     w8, #0x3F
    b.hi    Linvalid
    orr     w1, w4, w8
    add     x2, x0, #4
    b       Lclass
Ldec3:
    add     x4, x0, #2
    cmp     x4, x20
    b.hs    Linvalid
    mov     w6, #0x80
    mov     w7, #0xBF
    cmp     w1, #0xE0
    mov     w8, #0xA0
    csel    w6, w8, w6, eq
    cmp     w1, #0xED
    mov     w8, #0x9F
    csel    w7, w8, w7, eq
    ldrb    w5, [x9, #1]
    cmp     w5, w6
    b.lo    Linvalid
    cmp     w5, w7
    b.hi    Linvalid
    and     w4, w1, #0xF
    and     w5, w5, #0x3F
    lsl     w4, w4, #12
    orr     w4, w4, w5, lsl #6
    ldrb    w5, [x9, #2]
    sub     w8, w5, #0x80
    cmp     w8, #0x3F
    b.hi    Linvalid
    orr     w1, w4, w8
    add     x2, x0, #3
    b       Lclass
Ldec2:
    add     x4, x0, #1
    cmp     x4, x20
    b.hs    Linvalid
    ldrb    w5, [x9, #1]
    sub     w8, w5, #0x80
    cmp     w8, #0x3F
    b.hi    Linvalid
    and     w4, w1, #0x1F
    orr     w1, w8, w4, lsl #6
    add     x2, x0, #2
Lclass:
    lsl     w4, w1, #8
    orr     w4, w4, #0xFF
    load_address x5, _unicode_ranges
    load_address x6, _unicode_range_count
    ldr     x6, [x6]
    mov     x7, #0
1:  sub     x8, x6, x7
    cmp     x8, #1
    b.ls    2f
    add     x8, x7, x6
    lsr     x8, x8, #1
    ldr     w9, [x5, x8, lsl #2]
    cmp     w9, w4
    csel    x7, x8, x7, ls
    csel    x6, x6, x8, ls
    b       1b
2:  ldr     w9, [x5, x7, lsl #2]
    and     w9, w9, #0xFF
    mov     w3, #1
    lsl     w3, w3, w9
    ret
Linvalid:
    mov     w1, #-1
    add     x2, x0, #1
    mov     w3, #M_OTHER
    ret
