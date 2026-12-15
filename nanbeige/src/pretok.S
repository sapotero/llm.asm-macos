#include "defs.h"

    .text
    .globl _pretok_split
    .p2align 2
_pretok_split:
    mov     x0, #0
    cmp     x1, #0
    b.le    Lpretok_ret
    mov     x0, #-1
    cmp     x3, #1
    b.lt    Lpretok_ret
    str     w1, [x2]
    mov     x0, #1
Lpretok_ret:
    ret
