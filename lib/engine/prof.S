#include "defs.h"

#define VARARGS 0
#define SAVED 48
#define FRAME 144

    .globl  _prof_state
.zerofill __DATA,__bss,_prof_state,PROF_ENTRIES + PROF_OPS * PROF_ENTRY,CACHE_LINE_SHIFT

    .section __DATA,__const
    .p2align 3
prof_names:
    .quad   name_embed, name_rope_table, name_norm, name_prep, name_qkv, name_qknorm_rope
    .quad   name_kv_store, name_attention, name_o_proj, name_residual, name_router, name_gate_up
    .quad   name_silu, name_down, name_final_norm, name_lm_head, name_sampling, name_output

    .section __TEXT,__const
    .p2align 3
prof_units:
    .double 1.0e3
    .double 1.0e9
    .double 100.0

    .section __TEXT,__cstring
name_embed:        .asciz "embed"
name_rope_table:   .asciz "rope table"
name_norm:         .asciz "rmsnorm"
name_prep:         .asciz "act quant"
name_qkv:          .asciz "qkv"
name_qknorm_rope:  .asciz "qk-norm+rope"
name_kv_store:     .asciz "kv store"
name_attention:    .asciz "attention"
name_o_proj:       .asciz "o_proj"
name_residual:     .asciz "residual"
name_router:       .asciz PROF_ROUTER_NAME
name_gate_up:      .asciz "gate+up"
name_silu:         .asciz "silu"
name_down:         .asciz "down"
name_final_norm:   .asciz "final norm"
name_lm_head:      .asciz "lm_head"
name_sampling:     .asciz "sampling"
name_output:       .asciz "output"
format_header:     .asciz "[asm-llm] profile %s: %llu tok, %.2f ms, %.3f ms/tok, main thread pool wait %.2f ms\n"
format_op:         .asciz "  %-13s %9.2f ms %8.3f ms/tok %6.2f %% wait %8.2f ms\n"
format_matmul:     .asciz "  %-13s %9.2f ms %8.3f ms/tok %6.2f %% wait %8.2f ms %7.2f GB/s\n"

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
    load_address x9, _pool_prof
    mrs     x11, cntvct_el0
    load_address x12, _prof_state
    ldp     x13, x14, [x12, #PROF_LAST_TICK]
    ldr     x15, [x9, #POOL_PROF_WAIT]
    stp     x11, x15, [x12, #PROF_LAST_TICK]
    sub     x11, x11, x13
    sub     x15, x15, x14
    ldr     x16, [x12, #PROF_ELEMS]
    str     xzr, [x12, #PROF_ELEMS]
    add     x16, x16, x16, lsl #3
    lsr     x16, x16, #4
    mov     x17, #PROF_ROUTER_BYTES
    cmp     w0, #PROF_ROUTER
    csel    x17, x17, xzr, eq
    add     x16, x16, x17
    add     x12, x12, #PROF_ENTRIES
    add     x12, x12, x0, lsl #PROF_ENTRY_SHIFT
    ldp     x13, x14, [x12, #PROF_TICKS]
    ldp     x10, x17, [x12, #PROF_WAIT]
    add     x13, x13, x11
    add     x14, x14, #1
    add     x10, x10, x15
    add     x17, x17, x16
    stp     x13, x14, [x12, #PROF_TICKS]
    stp     x10, x17, [x12, #PROF_WAIT]
    ret

    .globl  _prof_print
    .p2align 4
_prof_print:
    sub     sp, sp, #FRAME
    stp     x29, x30, [sp, #SAVED]
    add     x29, sp, #SAVED
    stp     x19, x20, [sp, #(SAVED + 16)]
    stp     x21, x22, [sp, #(SAVED + 32)]
    stp     d8, d9, [sp, #(SAVED + 48)]
    stp     d10, d11, [sp, #(SAVED + 64)]
    str     d12, [sp, #(SAVED + 80)]
    str     x23, [sp, #(SAVED + 88)]
    mov     x19, x0
    cmp     x1, #1
    csinc   x1, x1, xzr, hs
    ucvtf   d12, x1
    load_address x20, _prof_state
    mrs     x8, cntfrq_el0
    ucvtf   d0, x8
    load_address x9, prof_units
    ldp     d1, d2, [x9]
    ldr     d11, [x9, #16]
    fdiv    d9, d1, d0
    fdiv    d10, d0, d2
    add     x9, x20, #PROF_ENTRIES
    mov     x10, #PROF_OPS
    mov     x11, #0
Lprint_total:
    ldr     x12, [x9], #PROF_ENTRY
    add     x11, x11, x12
    subs    x10, x10, #1
    b.ne    Lprint_total
    ucvtf   d8, x11
    load_address x9, _pool_prof
    ldr     x10, [x9, #POOL_PROF_WAIT]
    ucvtf   d0, x10
    fmul    d0, d0, d9
    fmul    d2, d8, d9
    fdiv    d3, d2, d12
    fcvtzu  x10, d12
    str     x19, [sp, #VARARGS]
    str     x10, [sp, #(VARARGS + 8)]
    str     d2, [sp, #(VARARGS + 16)]
    str     d3, [sp, #(VARARGS + 24)]
    str     d0, [sp, #(VARARGS + 32)]
    mov     w0, #FD_STDERR
    load_address x1, format_header
    bl      _dprintf
    mov     x21, #0
    add     x22, x20, #PROF_ENTRIES
    load_address x23, prof_names
Lprint_op:
    ldp     x8, x9, [x22, #PROF_TICKS]
    cbz     x9, Lprint_next
    ldp     x10, x11, [x22, #PROF_WAIT]
    ldr     x12, [x23, x21, lsl #3]
    ucvtf   d0, x8
    fmul    d1, d0, d9
    fdiv    d5, d1, d12
    fdiv    d2, d0, d8
    fmul    d2, d2, d11
    ucvtf   d3, x10
    fmul    d3, d3, d9
    str     x12, [sp, #VARARGS]
    str     d1, [sp, #(VARARGS + 8)]
    str     d5, [sp, #(VARARGS + 16)]
    str     d2, [sp, #(VARARGS + 24)]
    str     d3, [sp, #(VARARGS + 32)]
    load_address x1, format_op
    cbz     x11, Lprint_line
    ucvtf   d4, x11
    fdiv    d4, d4, d0
    fmul    d4, d4, d10
    str     d4, [sp, #(VARARGS + 40)]
    load_address x1, format_matmul
Lprint_line:
    mov     w0, #FD_STDERR
    bl      _dprintf
Lprint_next:
    add     x22, x22, #PROF_ENTRY
    add     x21, x21, #1
    cmp     x21, #PROF_OPS
    b.lo    Lprint_op
    ldr     x23, [sp, #(SAVED + 88)]
    ldr     d12, [sp, #(SAVED + 80)]
    ldp     d10, d11, [sp, #(SAVED + 64)]
    ldp     d8, d9, [sp, #(SAVED + 48)]
    ldp     x21, x22, [sp, #(SAVED + 32)]
    ldp     x19, x20, [sp, #(SAVED + 16)]
    ldp     x29, x30, [sp, #SAVED]
    add     sp, sp, #FRAME
    ret
