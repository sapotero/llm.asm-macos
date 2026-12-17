#include "defs.h"

#define MM_ENT_SHIFT 6
#define MM_MAX 16
#define MM_CHUNK 8
#define KV_SLOT_SHIFT 8
#define KV_TOK_SHIFT 12
#define ROPE_TOK_SHIFT 9
#define GROUP_Q_BYTES (GROUP_HEADS * HEAD_DIM * 4)
#define QUANT_GROUP 64
#define SILU_CHUNK 8
#define TOUCH_SHIFT 14
#define TOUCH_CHUNK 64
#define EPS_LO 0xC5AC
#define EPS_HI 0x3727
#define SCALE_LO 0x04F3
#define SCALE_HI 0x3DB5
#define NEG_INF 0xff800000
#define FRAME 96
#define BLOCK_FRAME 112
#define B_TOKENS 96
#define B_WANT 104
#define MM_FRAME 80
#define ATTN_BLOCKS 40
#define ATTN_BLOCK_SHIFT 6
#define SPLIT_KEYS_SHIFT 4
#define SPLIT_MIN 4
#define SPLIT_MAX 32
#define ROWS_TILE 32
#define ROWS_TILE_SHIFT 5
#define ROWS_KEYS 16
#define ROWS_KEYS_SHIFT 4
#define ROWS_GROUPS 256

#define GB_X 0
#define GB_H 8
#define GB_Q 16
#define GB_K 24
#define GB_V 32
#define GB_ATT 40
#define GB_A 48
#define GB_B 56
#define GB_ROPE 64
#define GB_BUFS 9
#define GB_LOGITS 72
#define GB_WANT 80
#define GB_ON 88
#define GB_N 96
#define GB_P 104
#define GB_TOKENS 112
#define GB_SILU 120
#define GB_AP 144
#define GB_KA (GB_AP + 32)
#define GB_SIZE (GB_KA + 64)

#define GP_EMBED 0
#define GP_NORM 1
#define GP_QKV 2
#define GP_QK 3
#define GP_ATTN 4
#define GP_O 6
#define GP_FFN 7
#define GP_GATE_UP 8
#define GP_SILU 9
#define GP_DOWN 10
#define GP_RES 11
#define GP_ENCODE 12
#define GP_IDLE 13
#define GP_LAST 112
#define GP_SIZE 120

    .globl  _g_cancel
    .globl  _g_gpu_prof
.zerofill __DATA,__bss,_g_cancel,4,2
.zerofill __DATA,__bss,_g_gpu_prof,GP_SIZE,3
.zerofill __DATA,__bss,gb,GB_SIZE,4
.zerofill __DATA,__bss,rope_tab,MAX_BLOCK * ROPE_HALF * 8,4
.zerofill __DATA,__bss,mm_ents,MM_MAX << MM_ENT_SHIFT,6
.zerofill __DATA,__bss,mm_state,16,4
.zerofill __DATA,__bss,attn_span,48,4
.zerofill __DATA,__bss,attn_done,N_KV_HEADS * CACHE_LINE,CACHE_LINE_SHIFT
.zerofill __DATA,__bss,attn_parts,N_KV_HEADS * ATTN_BLOCKS * ATTN_PART_BYTES,6

    .text

.macro mov32 reg, val
    movz    \reg, #((\val) & 0xffff)
    movk    \reg, #(((\val) >> 16) & 0xffff), lsl #16
.endm

.macro eps_s0
    mov     w8, #EPS_LO
    movk    w8, #EPS_HI, lsl #16
    fmov    s0, w8
.endm

.macro tokp reg, field, stride
    ldr     \reg, [x19, #\field]
    mov32   x9, \stride
    madd    \reg, x23, x9, \reg
.endm

.macro tok_loop label
    mov     x23, #0
\label:
.endm

.macro tok_next label
    add     x23, x23, #1
    cmp     x23, x22
    b.lo    \label
.endm

.macro mmadd wofs, prep, out, indim, rows
    ldp     x0, x1, [x20, #\wofs]
    ldr     x2, [x20, #(\wofs + 16)]
    ldr     x3, [x19, #\prep]
    ldr     x4, [x19, #\out]
    mov     x5, #\indim
    mov     x6, #\rows
    mov     x7, x22
    bl      mm_add
.endm

.macro prep src, stride, n, dst
    tokp    x0, \src, \stride
    mov     x1, #\n
    tokp    x2, \dst, PREP_SIZE
    bl      _matmul4_prep
.endm

.macro norm w
    tokp    x0, CTX_H, DIM * 4
    tokp    x1, CTX_X, DIM * 4
    ldr     x2, [x20, #\w]
    mov     x3, #DIM
    eps_s0
    bl      _rmsnorm_f32
.endm

.macro add_h_to_x
    tokp    x0, CTX_X, DIM * 4
    tokp    x1, CTX_H, DIM * 4
    mov     x2, #DIM
    bl      _vec_add_f32
.endm

    .p2align 4
mm_add:
    load_address x9, mm_state
    ldp     x10, x11, [x9]
    load_address x12, mm_ents
    add     x12, x12, x10, lsl #MM_ENT_SHIFT
    stp     x0, x1, [x12]
    stp     x2, x3, [x12, #16]
    stp     x4, x5, [x12, #32]
    stp     x6, x7, [x12, #48]
    add     x10, x10, #1
    add     x11, x11, x6
    stp     x10, x11, [x9]
    load_address x13, _prof_state
    ldr     x14, [x13, #PROF_ELEMS]
    madd    x14, x5, x6, x14
    str     x14, [x13, #PROF_ELEMS]
    ret

    .p2align 4
mm_go:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    load_address x9, mm_state
    ldr     x2, [x9, #8]
    load_address x0, mm_job
    load_address x1, mm_ents
    mov     x3, #MM_CHUNK
    bl      _pool_run
    load_address x9, mm_state
    stp     xzr, xzr, [x9]
    ldp     x29, x30, [sp], #16
    ret

    .p2align 4
mm_job:
    sub     sp, sp, #MM_FRAME
    stp     x29, x30, [sp, #64]
    add     x29, sp, #64
    stp     x19, x20, [sp, #32]
    stp     x21, x22, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, #0
Lmm_entry:
    cmp     x22, x21
    b.hs    Lmm_done
    ldr     x6, [x19, #48]
    add     x9, x22, x6
    cmp     x20, x9
    b.hs    Lmm_next
    subs    x7, x20, x22
    csel    x7, x7, xzr, hs
    cmp     x21, x9
    csel    x10, x21, x9, lo
    sub     x10, x10, x22
    ldr     x11, [x19, #40]
    stp     x10, x11, [sp]
    ldr     x11, [x19, #56]
    str     x11, [sp, #16]
    ldp     x0, x1, [x19]
    ldp     x2, x3, [x19, #16]
    mov     x4, #PREP_SIZE
    ldr     x5, [x19, #32]
    bl      _matmul4_rows_batch64
Lmm_next:
    ldr     x6, [x19, #48]
    add     x22, x22, x6
    add     x19, x19, #(1 << MM_ENT_SHIFT)
    b       Lmm_entry
Lmm_done:
    ldp     x21, x22, [sp, #48]
    ldp     x19, x20, [sp, #32]
    ldp     x29, x30, [sp, #64]
    add     sp, sp, #MM_FRAME
    ret

    .p2align 4
attn_job:
    stp     x29, x30, [sp, #-FRAME]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    load_address x22, attn_span
    ldr     x23, [x22]
    ldr     x25, [x22, #16]
    load_address x24, _g_ctx
    ldr     x24, [x24, #CTX_KV_STRIDE]
    load_address x27, attn_parts
    mov     x28, #ATTN_PART_BYTES
Lattn_job:
    cmp     x20, x21
    b.hs    Lattn_done
    udiv    x26, x20, x25
    msub    x9, x26, x25, x20
    mul     x10, x9, x23
    udiv    x10, x10, x25
    madd    x11, x9, x23, x23
    udiv    x11, x11, x25
    sub     x3, x11, x10
    mul     x12, x26, x24
    add     x12, x12, x10, lsl #KV_SLOT_SHIFT
    ldr     x1, [x19, #LR_K_CACHE]
    add     x1, x1, x12
    ldr     x2, [x19, #LR_V_CACHE]
    add     x2, x2, x12
    ldr     x0, [x22, #24]
    mov     x9, #GROUP_Q_BYTES
    madd    x0, x26, x9, x0
    madd    x4, x20, x28, x27
    bl      _attn_block
    load_address x9, attn_done
    add     x9, x9, x26, lsl #CACHE_LINE_SHIFT
    mov     x10, #1
    ldaddal x10, x10, [x9]
    add     x10, x10, #1
    cmp     x10, x25
    b.ne    Lattn_next
    str     xzr, [x9]
    mul     x9, x26, x25
    madd    x0, x9, x28, x27
    mov     x1, x25
    load_address x2, no_sinks
    ldr     x3, [x22, #32]
    mov     x9, #GROUP_Q_BYTES
    madd    x3, x26, x9, x3
    mov     x4, #GROUP_HEADS
    bl      _attn_merge
Lattn_next:
    add     x20, x20, #1
    b       Lattn_job
Lattn_done:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #FRAME
    ret

    .p2align 4
rope_heads:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
Lrope_head:
    mov     x0, x19
    mov     x1, x21
    add     x2, x21, #(ROPE_HALF * 4)
    mov     x3, #ROPE_HALF
    bl      _rope_half_f32
    add     x19, x19, #(HEAD_DIM * 4)
    subs    x20, x20, #1
    b.ne    Lrope_head
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

    .p2align 4
kv_store:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    lsl     x21, x0, #KV_SLOT_SHIFT
    mov     x24, x1
    mov     x22, #0
Lkv_head:
    ldr     x9, [x19, #CTX_KV_STRIDE]
    madd    x23, x9, x22, x21
    ldr     x0, [x19, #CTX_K]
    add     x0, x0, x24
    add     x0, x0, x22, lsl #9
    ldr     x1, [x20, #LR_K_CACHE]
    add     x1, x1, x23
    mov     x2, #HEAD_DIM
    bl      _f32_to_f16
    ldr     x0, [x19, #CTX_V]
    add     x0, x0, x24
    add     x0, x0, x22, lsl #9
    ldr     x1, [x20, #LR_V_CACHE]
    add     x1, x1, x23
    mov     x2, #HEAD_DIM
    bl      _f32_to_f16
    add     x22, x22, #1
    cmp     x22, #N_KV_HEADS
    b.lo    Lkv_head
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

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
    stp     x29, x30, [sp, #-BLOCK_FRAME]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    stp     x0, x3, [sp, #B_TOKENS]
    load_address x19, _g_ctx
    mov     x22, x1
    mov     x26, x2
    load_address x9, gb
    ldr     x8, [x9, #GB_ON]
    cbz     x8, Lcpu_block
    bl      gpu_layers
    cbnz    w0, Lforward_ret
    cmp     x22, #GPU_MIN_BLOCK
    mov     x22, #1
    b.hs    Lhead
    prof_lap PROF_FINAL_NORM
    b       Lforward_done

Lcpu_block:
    tok_loop Lrope_tok
    add     x0, x26, x23
    load_address x1, rope_tab
    add     x1, x1, x23, lsl #ROPE_TOK_SHIFT
    bl      rope_row
    tok_next Lrope_tok
    prof_lap PROF_ROPE_TABLE

    tok_loop Lembed
    ldr     x8, [sp, #B_TOKENS]
    ldrsw   x0, [x8, x23, lsl #2]
    tokp    x1, CTX_X, DIM * 4
    bl      embed_one
    tok_next Lembed
    prof_lap PROF_EMBED

    add     x20, x19, #CTX_LAYERS
    mov     x21, #0
Llayer:
    tok_loop Lattn_norm
    norm    LR_ATTN_NORM
    prof_lap PROF_NORM
    prep    CTX_H, DIM * 4, DIM, CTX_PREP_X
    prof_lap PROF_PREP
    tok_next Lattn_norm
    mmadd   LR_Q_W, CTX_PREP_X, CTX_Q, DIM, Q_DIM
    mmadd   LR_K_W, CTX_PREP_X, CTX_K, DIM, KV_DIM
    mmadd   LR_V_W, CTX_PREP_X, CTX_V, DIM, KV_DIM
    bl      mm_go
    prof_lap PROF_QKV

    tok_loop Lattn_tok
    add     x28, x26, x23
    load_address x24, rope_tab
    add     x24, x24, x23, lsl #ROPE_TOK_SHIFT
    tokp    x0, CTX_Q, Q_DIM * 4
    mov     x1, #N_HEADS
    mov     x2, x24
    bl      rope_heads
    tokp    x0, CTX_K, KV_DIM * 4
    mov     x1, #N_KV_HEADS
    mov     x2, x24
    bl      rope_heads
    tokp    x0, CTX_Q, Q_DIM * 4
    bl      scale_q
    prof_lap PROF_QKNORM_ROPE
    mov     x0, x28
    lsl     x1, x23, #KV_TOK_SHIFT
    bl      kv_store
    prof_lap PROF_KV_STORE

    tokp    x10, CTX_Q, Q_DIM * 4
    tokp    x11, CTX_ATT, Q_DIM * 4
    add     x9, x28, #1
    add     x12, x9, #((1 << ATTN_BLOCK_SHIFT) - 1)
    lsr     x12, x12, #ATTN_BLOCK_SHIFT
    mov     x13, #ATTN_BLOCKS
    cmp     x12, x13
    csel    x12, x12, x13, lo
    load_address x8, attn_span
    stp     x9, xzr, [x8]
    stp     x12, x10, [x8, #16]
    str     x11, [x8, #32]
    load_address x0, attn_job
    mov     x1, x20
    mov     x2, #N_KV_HEADS
    mul     x2, x2, x12
    mov     x3, #1
    bl      _pool_run
    prof_lap PROF_ATTENTION
    prep    CTX_ATT, Q_DIM * 4, Q_DIM, CTX_PREP_ATT
    prof_lap PROF_PREP
    tok_next Lattn_tok

    mmadd   LR_O_W, CTX_PREP_ATT, CTX_H, Q_DIM, DIM
    bl      mm_go
    prof_lap PROF_O_PROJ

    tok_loop Lffn_norm
    add_h_to_x
    prof_lap PROF_RESIDUAL
    norm    LR_FFN_NORM
    prof_lap PROF_NORM
    prep    CTX_H, DIM * 4, DIM, CTX_PREP_X
    prof_lap PROF_PREP
    tok_next Lffn_norm

    mmadd   LR_GATE_W, CTX_PREP_X, CTX_MLP_A, DIM, MLP_DIM
    mmadd   LR_UP_W, CTX_PREP_X, CTX_MLP_B, DIM, MLP_DIM
    bl      mm_go
    prof_lap PROF_GATE_UP
    tok_loop Lmlp_silu
    tokp    x0, CTX_MLP_A, MLP_DIM * 4
    tokp    x1, CTX_MLP_B, MLP_DIM * 4
    mov     x2, #MLP_DIM
    bl      _silu_mul_f32
    prof_lap PROF_SILU
    prep    CTX_MLP_A, MLP_DIM * 4, MLP_DIM, CTX_PREP_MLP
    prof_lap PROF_PREP
    tok_next Lmlp_silu
    mmadd   LR_DOWN_W, CTX_PREP_MLP, CTX_H, MLP_DIM, DIM
    bl      mm_go
    prof_lap PROF_DOWN
    tok_loop Lmlp_res
    add_h_to_x
    tok_next Lmlp_res
    prof_lap PROF_RESIDUAL

    add     x20, x20, #LR_SIZE
    add     x21, x21, #1
    cmp     x21, #N_LAYERS
    b.lo    Llayer
Lhead:
    ldr     x8, [sp, #B_WANT]
    cbz     x8, Lforward_done

    sub     x23, x22, #1
    tokp    x0, CTX_H, DIM * 4
    tokp    x1, CTX_X, DIM * 4
    ldr     x2, [x19, #CTX_NORM]
    mov     x3, #DIM
    eps_s0
    bl      _rmsnorm_f32
    prof_lap PROF_FINAL_NORM
    prep    CTX_H, DIM * 4, DIM, CTX_PREP_X
    prof_lap PROF_PREP
    ldp     x0, x1, [x19, #CTX_HEAD_W]
    ldr     x2, [x19, #CTX_HEAD_B]
    tokp    x3, CTX_PREP_X, PREP_SIZE
    ldr     x4, [x19, #CTX_LOGITS]
    mov     x5, #DIM
    mov32   x6, VOCAB
    mov     x7, #1
    bl      mm_add
    bl      mm_go
    prof_lap PROF_LM_HEAD

Lforward_done:
    mov     w0, #0
Lforward_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #BLOCK_FRAME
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
embed_one:
    load_address x9, _g_ctx
    mov     x3, x1
    mov     x8, x0
    ldr     x0, [x9, #CTX_EMB_W]
    mov     x10, #(DIM / 2)
    madd    x0, x8, x10, x0
    mov     x10, #(DIM / QUANT_GROUP * 2)
    ldr     x1, [x9, #CTX_EMB_S]
    madd    x1, x8, x10, x1
    ldr     x2, [x9, #CTX_EMB_B]
    madd    x2, x8, x10, x2
    mov     x4, #DIM
    mov     x5, #QUANT_GROUP
    b       _embed_row4

    .p2align 4
scale_q:
    mov     w8, #SCALE_LO
    movk    w8, #SCALE_HI, lsl #16
    dup     v0.4s, w8
    mov     x9, #(Q_DIM / 4)
Lscale_q:
    ldr     q1, [x0]
    fmul    v1.4s, v1.4s, v0.4s
    str     q1, [x0], #16
    subs    x9, x9, #1
    b.ne    Lscale_q
    ret

    .globl  _model_gpu_init
    .p2align 4
_model_gpu_init:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    load_address x9, _g_ctx
    add     x0, x9, #CTX_SHARD
    add     x1, x9, #CTX_SHARD_LEN
    mov     x2, #N_SHARDS
    ldp     x3, x10, [x9, #CTX_ARENA]
    add     x4, x3, x10
    bl      _gpu_init
    cbnz    w0, Lmgi_fail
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
    mov     x8, #1
    str     x8, [x20, #GB_ON]
    load_address x20, _g_ctx
    mov     x19, #0
Lmgi_touch:
    ldr     x1, [x20, x19, lsl #3]
    add     x8, x20, #CTX_SHARD_LEN
    ldr     x2, [x8, x19, lsl #3]
    lsr     x2, x2, #TOUCH_SHIFT
    load_address x0, touch_job
    mov     x3, #TOUCH_CHUNK
    bl      _pool_run
    add     x19, x19, #1
    cmp     x19, #N_SHARDS
    b.lo    Lmgi_touch
    mov     w0, #0
    b       Lmgi_ret
Lmgi_nomem:
    mov     w0, #FD_STDERR
    load_address x1, msg_gpu_nomem
    bl      _dprintf
Lmgi_fail:
    mov     w0, #1
Lmgi_ret:
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .p2align 4
touch_job:
    add     x9, x0, x1, lsl #TOUCH_SHIFT
    sub     x10, x2, x1
Ltouch_page:
    cbz     x10, Ltouch_done
    ldrb    w11, [x9]
    add     x9, x9, #(1 << TOUCH_SHIFT)
    sub     x10, x10, #1
    b       Ltouch_page
Ltouch_done:
    ret

    .globl  _model_block_logits
    .p2align 4
_model_block_logits:
    load_address x9, gb
    ldr     x0, [x9, #GB_LOGITS]
    ret

    .globl  _model_block_len
    .p2align 4
_model_block_len:
    load_address x9, gb
    ldr     x8, [x9, #GB_ON]
    cbz     x8, Lblen_cpu
    mov     x9, #GPU_SMALL_BLOCK
    mov     x10, #GPU_MAX_BLOCK
    cmp     x0, #GPU_MIN_BLOCK
    csel    x9, x10, x9, hs
    cmp     x0, x9
    csel    x0, x0, x9, lo
    ret
Lblen_cpu:
    mov     x9, #MAX_BLOCK
    cmp     x0, x9
    csel    x0, x0, x9, lo
    cmp     x0, #MIN_BLOCK
    csinc   x0, x0, xzr, hs
    ret

.macro job_enter
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    load_address x19, gb
    mov     x20, x0
    mov     x21, x1
    mov     x22, x2
.endm

.macro job_loop label
\label:
    cmp     x21, x22
    b.hs    \label\()_done
.endm

.macro job_next label
    add     x21, x21, #1
    b       \label
\label\()_done:
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
.endm

.macro gtok reg, field, stride
    ldr     \reg, [x19, #\field]
    mov32   x9, \stride
    madd    \reg, x21, x9, \reg
.endm

.macro prun job, total
    load_address x0, \job
    mov     x2, \total
    mov     x3, #1
    bl      _pool_run
.endm

.macro gstamp idx
    mov     x0, #\idx
    bl      gb_stamp
.endm

.macro gcommit
    gstamp  GP_ENCODE
    bl      _gpu_commit
.endm

.macro gsync idx
    bl      _gpu_wait
    cbnz    w0, gpu_fail
    gstamp  \idx
.endm

.macro gwait idx
    gcommit
    gsync   \idx
.endm

.macro gmm wofs, xb, xs, ob, os, rows, indim, fn=_gpu_matmul4_64h
    ldp     x0, x1, [x20, #\wofs]
    ldr     x2, [x20, #(\wofs + 16)]
    ldr     x3, [x19, #\xb]
    mov     x4, #\xs
    ldr     x5, [x19, #\ob]
    mov     x6, #\os
    mov     x7, #\rows
    mov     x8, #\indim
    stp     x8, x22, [sp]
    bl      \fn
    cbnz    w0, gpu_fail
.endm

.macro gsilu a, b, len, rows
    ldr     x8, [x19, #\a]
    ldr     x9, [x19, #\b]
    mov     x10, #\len
    add     x1, x19, #GB_SILU
    stp     x8, x9, [x1]
    str     x10, [x1, #16]
    load_address x0, gb_silu_job
    mov     x2, \rows
    mov     x3, #SILU_CHUNK
    bl      _pool_run
.endm

    .p2align 4
gb_stamp:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    mov     x19, x0
    mov     w0, #SYS_CLOCK_UPTIME_RAW
    bl      _clock_gettime_nsec_np
    load_address x9, _g_gpu_prof
    ldr     x10, [x9, #GP_LAST]
    str     x0, [x9, #GP_LAST]
    sub     x10, x0, x10
    ldr     x11, [x9, x19, lsl #3]
    add     x11, x11, x10
    str     x11, [x9, x19, lsl #3]
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .p2align 4
gb_embed_job:
    job_enter
    job_loop Lge
    ldr     x8, [x19, #GB_TOKENS]
    ldrsw   x0, [x8, x21, lsl #2]
    gtok    x1, GB_X, DIM * 4
    bl      embed_one
    ldr     x8, [x19, #GB_P]
    add     x0, x8, x21
    gtok    x1, GB_ROPE, ROPE_HALF * 8
    bl      rope_row
    job_next Lge

    .p2align 4
gb_norm_job:
    job_enter
    job_loop Lgn
    gtok    x0, GB_H, DIM * 4
    gtok    x1, GB_X, DIM * 4
    mov     x2, x20
    mov     x3, #DIM
    eps_s0
    bl      _rmsnorm_f32
    job_next Lgn

    .p2align 4
gb_qk_job:
    job_enter
    job_loop Lgq
    gtok    x23, GB_Q, Q_DIM * 4
    gtok    x24, GB_ROPE, ROPE_HALF * 8
    mov     x0, x23
    mov     x1, #N_HEADS
    mov     x2, x24
    bl      rope_heads
    gtok    x0, GB_K, KV_DIM * 4
    mov     x1, #N_KV_HEADS
    mov     x2, x24
    bl      rope_heads
    mov     x0, x23
    bl      scale_q
    mov     x23, #0
Lgq_head:
    load_address x9, _g_ctx
    ldr     x24, [x9, #CTX_KV_STRIDE]
    mul     x24, x24, x23
    ldr     x8, [x19, #GB_P]
    add     x8, x8, x21
    add     x24, x24, x8, lsl #KV_SLOT_SHIFT
    gtok    x0, GB_K, KV_DIM * 4
    add     x0, x0, x23, lsl #9
    ldr     x1, [x20, #LR_K_CACHE]
    add     x1, x1, x24
    mov     x2, #HEAD_DIM
    bl      _f32_to_f16
    gtok    x0, GB_V, KV_DIM * 4
    add     x0, x0, x23, lsl #9
    ldr     x1, [x20, #LR_V_CACHE]
    add     x1, x1, x24
    mov     x2, #HEAD_DIM
    bl      _f32_to_f16
    add     x23, x23, #1
    cmp     x23, #N_KV_HEADS
    b.lo    Lgq_head
    job_next Lgq

    .p2align 4
gb_attn:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    add     x0, x19, #GB_KA
    ldr     x8, [x19, #GB_Q]
    ldp     x9, x10, [x20, #LR_K_CACHE]
    stp     x8, x9, [x0]
    ldr     x11, [x19, #GB_ATT]
    stp     x10, x11, [x0, #16]
    add     x1, x19, #GB_AP
    ldr     x8, [x19, #GB_P]
    stp     w22, w8, [x1]
    load_address x9, _g_ctx
    ldr     x9, [x9, #CTX_KV_STRIDE]
    lsr     x9, x9, #1
    mov     w10, #GROUP_HEADS
    stp     w9, w10, [x1, #8]
    add     x2, x22, #31
    lsr     x2, x2, #5
    mov     x3, #N_HEADS
    bl      _gpu_attn_prompt
    cbnz    w0, gpu_fail
    ldp     x29, x30, [sp], #16
    ret

    .p2align 4
gb_attn1:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    add     x0, x19, #GB_KA
    ldr     x8, [x19, #GB_Q]
    ldp     x9, x10, [x20, #LR_K_CACHE]
    stp     x8, x9, [x0]
    ldr     x11, [x19, #GB_ATT]
    mov32   x12, Q_DIM * 4
    mul     x12, x12, x22
    add     x11, x11, x12
    add     x8, x8, x12
    stp     x10, x11, [x0, #16]
    str     x8, [x0, #32]
    add     x1, x19, #GB_AP
    load_address x9, _g_ctx
    ldr     x9, [x9, #CTX_KV_STRIDE]
    lsr     x9, x9, #1
    mov     w10, #N_KV_HEADS
    stp     w9, w10, [x1, #8]
    ldr     x8, [x19, #GB_P]
    cmp     x22, #1
    b.ne    Lattn_rows
    add     x8, x8, #1
    lsr     x2, x8, #SPLIT_KEYS_SHIFT
    mov     x9, #SPLIT_MIN
    cmp     x2, x9
    csel    x2, x2, x9, hi
    mov     x9, #SPLIT_MAX
    cmp     x2, x9
    csel    x2, x2, x9, lo
    stp     w8, w2, [x1]
    mul     x2, x2, x10
    bl      _gpu_attn_split
    b       Lattn_join
Lattn_rows:
    mov     x9, #GROUP_HEADS
    mul     x9, x9, x22
    add     x9, x9, #(ROWS_TILE - 1)
    lsr     x9, x9, #ROWS_TILE_SHIFT
    mov     x11, #(ROWS_GROUPS / N_KV_HEADS)
    udiv    x11, x11, x9
    add     x12, x8, x22
    add     x12, x12, #(ROWS_KEYS - 1)
    lsr     x12, x12, #ROWS_KEYS_SHIFT
    add     x13, x12, x11
    sub     x13, x13, #1
    udiv    x13, x13, x11
    add     x11, x12, x13
    sub     x11, x11, #1
    udiv    x11, x11, x13
    stp     w22, w11, [x1]
    stp     w8, w13, [x1, #16]
    mul     x2, x9, x11
    mov     x3, #N_KV_HEADS
    bl      _gpu_attn_rows
Lattn_join:
    cbnz    w0, gpu_fail
    bl      _gpu_barrier
    add     x0, x19, #GB_KA
    ldp     x8, x9, [x0, #24]
    ldr     x10, [x19, #GB_ATT]
    stp     x8, x9, [x0]
    str     x10, [x0, #16]
    add     x1, x19, #GB_AP
    mov     x2, #N_HEADS
    mul     x2, x2, x22
    bl      _gpu_attn_join
    cbnz    w0, gpu_fail
    ldp     x29, x30, [sp], #16
    ret

    .p2align 4
gb_mm:
    cmp     x22, #1
    b.ne    Lmm_rows
    b       _gpu_matmul4_64h
Lmm_rows:
    b       _gpu_matmul4_64q

    .p2align 4
gb_rn:
    add     x0, x19, #GB_KA
    ldp     x8, x9, [x19, #GB_X]
    stp     x8, x9, [x0]
    str     x2, [x0, #16]
    mov     w8, #DIM
    stp     w8, w3, [x0, #24]
    eps_s0
    str     s0, [x0, #32]
    add     x1, x0, #24
    mov     x2, x22
    b       _gpu_rmsnorm_rows

    .p2align 4
gb_rq:
    add     x0, x19, #GB_KA
    ldp     x8, x9, [x19, #GB_Q]
    stp     x8, x9, [x0]
    ldr     x8, [x19, #GB_V]
    ldr     x9, [x19, #GB_ROPE]
    stp     x8, x9, [x0, #16]
    ldr     x8, [x19, #GB_P]
    ldp     x10, x11, [x20, #LR_K_CACHE]
    add     x10, x10, x8, lsl #KV_SLOT_SHIFT
    add     x11, x11, x8, lsl #KV_SLOT_SHIFT
    stp     x10, x11, [x0, #32]
    mov     w8, #N_HEADS
    mov     w9, #N_KV_HEADS
    stp     w8, w9, [x0, #48]
    load_address x9, _g_ctx
    ldr     x9, [x9, #CTX_KV_STRIDE]
    lsr     x9, x9, #1
    mov     w10, #SCALE_LO
    movk    w10, #SCALE_HI, lsl #16
    stp     w9, w10, [x0, #56]
    add     x1, x0, #48
    mov     x2, #(N_HEADS + 2 * N_KV_HEADS)
    mov     x3, x22
    b       _gpu_rope_rows

    .p2align 4
gb_sm:
    add     x0, x19, #GB_A
    add     x1, x19, #GB_KA
    mov     w8, #MLP_DIM
    mul     w8, w8, w22
    str     w8, [x1]
    add     x2, x8, #255
    lsr     x2, x2, #8
    b       _gpu_silu

    .p2align 4
gb_ffn_job:
    job_enter
    job_loop Lgf
    gtok    x0, GB_X, DIM * 4
    gtok    x1, GB_H, DIM * 4
    mov     x2, #DIM
    bl      _vec_add_f32
    gtok    x0, GB_H, DIM * 4
    gtok    x1, GB_X, DIM * 4
    ldr     x2, [x20, #LR_FFN_NORM]
    mov     x3, #DIM
    eps_s0
    bl      _rmsnorm_f32
    job_next Lgf

    .p2align 4
gb_silu_job:
    ldr     x9, [x0, #16]
    ldp     x10, x11, [x0]
    mul     x12, x1, x9
    sub     x2, x2, x1
    mul     x2, x2, x9
    add     x0, x10, x12, lsl #2
    add     x1, x11, x12, lsl #2
    b       _silu_mul_f32

    .p2align 4
gb_res_job:
    job_enter
    job_loop Lgr
    gtok    x0, GB_X, DIM * 4
    gtok    x1, GB_H, DIM * 4
    mov     x2, #DIM
    bl      _vec_add_f32
    job_next Lgr

    .p2align 4
gpu_layers:
    sub     sp, sp, #64
    stp     x29, x30, [sp, #16]
    add     x29, sp, #16
    stp     x19, x20, [sp, #32]
    stp     x21, x22, [sp, #48]
    load_address x19, gb
    mov     x22, x1
    stp     x1, x2, [x19, #GB_N]
    str     x0, [x19, #GB_TOKENS]
    str     x3, [x19, #GB_WANT]
    gstamp  GP_IDLE
    prun    gb_embed_job, x22
    gstamp  GP_EMBED
    load_address x20, _g_ctx
    add     x20, x20, #CTX_LAYERS
    mov     x21, #0
    cmp     x22, #GPU_MIN_BLOCK
    b.lo    Lg_one
Lg_layer:
    ldr     x1, [x20, #LR_ATTN_NORM]
    prun    gb_norm_job, x22
    gstamp  GP_NORM
    bl      _gpu_begin
    gmm     LR_Q_W, GB_H, DIM, GB_Q, Q_DIM, Q_DIM, DIM
    gmm     LR_K_W, GB_H, DIM, GB_K, KV_DIM, KV_DIM, DIM
    gmm     LR_V_W, GB_H, DIM, GB_V, KV_DIM, KV_DIM, DIM
    gwait   GP_QKV
    mov     x1, x20
    prun    gb_qk_job, x22
    gstamp  GP_QK
    bl      _gpu_begin
    bl      gb_attn
    gwait   GP_ATTN
    bl      _gpu_begin
    gmm     LR_O_W, GB_ATT, Q_DIM, GB_H, DIM, DIM, Q_DIM
    gwait   GP_O
    mov     x1, x20
    prun    gb_ffn_job, x22
    gstamp  GP_FFN
    bl      _gpu_begin
    gmm     LR_GATE_W, GB_H, DIM, GB_A, MLP_DIM, MLP_DIM, DIM
    gmm     LR_UP_W, GB_H, DIM, GB_B, MLP_DIM, MLP_DIM, DIM
    gwait   GP_GATE_UP
    gsilu   GB_A, GB_B, MLP_DIM, x22
    gstamp  GP_SILU
    bl      _gpu_begin
    gmm     LR_DOWN_W, GB_A, MLP_DIM, GB_H, DIM, DIM, MLP_DIM
    gwait   GP_DOWN
Lg_res:
    prun    gb_res_job, x22
    gstamp  GP_RES
    load_address x8, _g_cancel
    ldr     w8, [x8]
    mov     w0, #1
    cbnz    w8, Lg_ret
    add     x20, x20, #LR_SIZE
    add     x21, x21, #1
    cmp     x21, #N_LAYERS
    b.lo    Lg_layer
    load_address x8, _g_ctx
    ldr     x0, [x8, #CTX_X]
    ldr     x1, [x19, #GB_X]
    sub     x9, x22, #1
    mov     x10, #(DIM * 4)
    madd    x1, x9, x10, x1
    mov     x2, #(DIM * 4)
    bl      _memcpy
    mov     w0, #0
Lg_ret:
    ldp     x21, x22, [sp, #48]
    ldp     x19, x20, [sp, #32]
    ldp     x29, x30, [sp, #16]
    add     sp, sp, #64
    ret
Lg_one:
    bl      _gpu_begin
Lg_one_layer:
    ldr     x2, [x20, #LR_ATTN_NORM]
    cmp     x21, #0
    cset    w3, ne
    bl      gb_rn
    cbnz    w0, gpu_fail
    bl      _gpu_barrier
    gmm     LR_Q_W, GB_H, DIM, GB_Q, Q_DIM, Q_DIM, DIM, gb_mm
    gmm     LR_K_W, GB_H, DIM, GB_K, KV_DIM, KV_DIM, DIM, gb_mm
    gmm     LR_V_W, GB_H, DIM, GB_V, KV_DIM, KV_DIM, DIM, gb_mm
    bl      _gpu_barrier
    bl      gb_rq
    cbnz    w0, gpu_fail
    bl      _gpu_barrier
    bl      gb_attn1
    bl      _gpu_barrier
    gmm     LR_O_W, GB_ATT, Q_DIM, GB_H, DIM, DIM, Q_DIM, gb_mm
    bl      _gpu_barrier
    ldr     x2, [x20, #LR_FFN_NORM]
    mov     w3, #1
    bl      gb_rn
    cbnz    w0, gpu_fail
    bl      _gpu_barrier
    gmm     LR_GATE_W, GB_H, DIM, GB_A, MLP_DIM, MLP_DIM, DIM, gb_mm
    gmm     LR_UP_W, GB_H, DIM, GB_B, MLP_DIM, MLP_DIM, DIM, gb_mm
    bl      _gpu_barrier
    bl      gb_sm
    cbnz    w0, gpu_fail
    bl      _gpu_barrier
    gmm     LR_DOWN_W, GB_A, MLP_DIM, GB_H, DIM, DIM, MLP_DIM, gb_mm
    bl      _gpu_barrier
    add     x20, x20, #LR_SIZE
    add     x21, x21, #1
    cmp     x21, #N_LAYERS
    b.lo    Lg_one_layer
    ldr     x8, [x19, #GB_WANT]
    cbz     x8, Lg_commit
    load_address x20, _g_ctx
    ldr     x2, [x20, #CTX_NORM]
    mov     w3, #1
    bl      gb_rn
    cbnz    w0, gpu_fail
    bl      _gpu_barrier
    ldp     x0, x1, [x20, #CTX_HEAD_W]
    ldr     x2, [x20, #CTX_HEAD_B]
    mov     x4, #DIM
    mov32   x6, VOCAB
    mov     x7, x6
    ldr     x8, [x19, #GB_WANT]
    cmp     x8, #1
    b.ne    Lg_rows
    ldr     x3, [x19, #GB_H]
    sub     x9, x22, #1
    mov     x10, #(DIM * 4)
    madd    x3, x9, x10, x3
    ldr     x5, [x20, #CTX_LOGITS]
    mov     x8, #DIM
    mov     x9, #1
    stp     x8, x9, [sp]
    bl      _gpu_matmul4_64
    b       Lg_head
Lg_rows:
    ldr     x3, [x19, #GB_H]
    ldr     x5, [x19, #GB_LOGITS]
    mov     x8, #DIM
    stp     x8, x22, [sp]
    bl      _gpu_matmul4_64q
Lg_head:
    cbnz    w0, gpu_fail
Lg_commit:
    gwait   GP_QKV
    mov     w0, #0
    b       Lg_ret

    .p2align 4
gpu_fail:
    mov     w0, #FD_STDERR
    load_address x1, msg_gpu_fail
    bl      _dprintf
    mov     w0, #1
    bl      _exit

    .section __TEXT,__cstring,cstring_literals
msg_gpu_fail:
    .asciz  "[asm-llm] gpu: dispatch failed\n"
msg_gpu_nomem:
    .asciz  "[asm-llm] gpu: disabled, cannot allocate the GPU block buffers\n"

    .section __TEXT,__const
    .p2align 3
gb_sizes:
    .quad   DIM * 4, DIM * 4, Q_DIM * 4, KV_DIM * 4, KV_DIM * 4, Q_DIM * 4
    .quad   MLP_DIM * 4, MLP_DIM * 4, ROPE_HALF * 8
    .p2align 4
no_sinks:
    .rept   ATTN_GROUP_HEADS
    .long   NEG_INF
    .endr
