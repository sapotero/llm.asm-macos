#include "defs.h"

#define SAVED 48
#define FRAME 112

    .globl  _prof_state
.zerofill __DATA,__bss,_prof_state,PROF_ENTRIES + PROF_OPS * PROF_ENTRY,CACHE_LINE_SHIFT

    .section __DATA,__const
    .p2align 3
prof_names:
    .quad   name_embed, name_encode, name_norm, name_adapter, name_mlp_up, name_mlp_down, name_qkv
    .quad   name_kv_store, name_attn, name_o, name_gdp_proj, name_conv, name_delta, name_group_norm
    .quad   name_gdp_out, name_seam, name_head, name_empty, name_sampling, name_output

    .section __TEXT,__const
    .p2align 3
prof_units:
    .double 1.0e3
    .double 100.0

    .section __TEXT,__cstring
name_embed:       .asciz "embed cpu"
name_encode:      .asciz "encode cpu"
name_norm:        .asciz "norm+cond"
name_adapter:     .asciz "loop adapter"
name_mlp_up:      .asciz "mlp up+relu2"
name_mlp_down:    .asciz "mlp down"
name_qkv:         .asciz "attn q,k,v"
name_kv_store:    .asciz "kv store"
name_attn:        .asciz "attention"
name_o:           .asciz "attn o"
name_gdp_proj:    .asciz "gdp projections"
name_conv:        .asciz "gdp conv+silu"
name_delta:       .asciz "gdp delta rule"
name_group_norm:  .asciz "gdp group norm"
name_gdp_out:     .asciz "gdp out"
name_seam:        .asciz "loop seam"
name_head:        .asciz "lm_head"
name_empty:       .asciz "empty commit"
name_sampling:    .asciz "sampling"
name_output:      .asciz "output"
format_header:    .asciz "[asm-llm] profile %s: %llu tok, %.2f ms, %.3f ms/tok, one command buffer per stage\n"
format_op:        .asciz "  %-15s %10.2f ms %9.3f ms/tok %6.2f %% %6llu calls %8.3f ms/call\n"

    .text

    .globl  _prof_start
    .p2align 4
_prof_start:
    load_address x8, _prof_state
    mov     x9, #((PROF_ENTRIES + PROF_OPS * PROF_ENTRY) / 16)
Lstart_clear:
    stp     xzr, xzr, [x8], #16
    subs    x9, x9, #1
    b.ne    Lstart_clear
    load_address x9, _pool_prof
    mov     x10, #1
    stp     x10, xzr, [x9, #POOL_PROF_ON]
    load_address x8, _prof_state
    mrs     x10, cntvct_el0
    str     x10, [x8, #PROF_LAST_TICK]
    ret

    .globl  _prof_lap
    .p2align 4
_prof_lap:
    mrs     x11, cntvct_el0
    load_address x12, _prof_state
    ldr     x13, [x12, #PROF_LAST_TICK]
    str     x11, [x12, #PROF_LAST_TICK]
    sub     x11, x11, x13
    add     x12, x12, #PROF_ENTRIES
    add     x12, x12, w0, uxtw #PROF_ENTRY_SHIFT
    ldp     x13, x14, [x12]
    add     x13, x13, x11
    add     x14, x14, #1
    stp     x13, x14, [x12]
    ret

    .globl  _prof_print
    .p2align 4
_prof_print:
    sub     sp, sp, #FRAME
    stp     x29, x30, [sp, #SAVED]
    add     x29, sp, #SAVED
    stp     x19, x20, [sp, #(SAVED + 16)]
    stp     d8, d9, [sp, #(SAVED + 32)]
    stp     d10, d11, [sp, #(SAVED + 48)]
    cmp     x1, #1
    csinc   x1, x1, xzr, hs
    ucvtf   d11, x1
    load_address x19, _prof_state
    add     x19, x19, #PROF_ENTRIES
    mrs     x8, cntfrq_el0
    ucvtf   d0, x8
    load_address x9, prof_units
    ldp     d1, d10, [x9]
    fdiv    d9, d1, d0
    mov     x10, #0
    mov     x11, #0
Lprint_total:
    add     x12, x19, x10, lsl #PROF_ENTRY_SHIFT
    ldr     x12, [x12]
    add     x11, x11, x12
    add     x10, x10, #1
    cmp     x10, #PROF_OPS
    b.lo    Lprint_total
    ucvtf   d8, x11
    fmul    d2, d8, d9
    fdiv    d3, d2, d11
    str     x0, [sp]
    str     x1, [sp, #8]
    str     d2, [sp, #16]
    str     d3, [sp, #24]
    mov     w0, #FD_STDERR
    load_address x1, format_header
    bl      _dprintf
    mov     x20, #0
Lprint_op:
    add     x8, x19, x20, lsl #PROF_ENTRY_SHIFT
    ldp     x8, x9, [x8]
    cbz     x9, Lprint_next
    load_address x12, prof_names
    ldr     x12, [x12, x20, lsl #3]
    ucvtf   d0, x8
    fmul    d1, d0, d9
    fdiv    d2, d1, d11
    fdiv    d3, d0, d8
    fmul    d3, d3, d10
    ucvtf   d4, x9
    fdiv    d4, d1, d4
    str     x12, [sp]
    str     d1, [sp, #8]
    str     d2, [sp, #16]
    str     d3, [sp, #24]
    str     x9, [sp, #32]
    str     d4, [sp, #40]
    mov     w0, #FD_STDERR
    load_address x1, format_op
    bl      _dprintf
Lprint_next:
    add     x20, x20, #1
    cmp     x20, #PROF_OPS
    b.lo    Lprint_op
    ldp     d10, d11, [sp, #(SAVED + 48)]
    ldp     d8, d9, [sp, #(SAVED + 32)]
    ldp     x19, x20, [sp, #(SAVED + 16)]
    ldp     x29, x30, [sp, #SAVED]
    add     sp, sp, #FRAME
    ret
