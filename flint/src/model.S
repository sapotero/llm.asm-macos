#include "defs.h"

#define MM_ENT_SHIFT 6
#define MM_MAX 16
#define MM_CHUNK 8
#define ROUTER_CHUNK 2
#define HEAD_BYTES 512
#define KV_SLOT_SHIFT 8
#define EXPERT_W_SHIFT 19
#define EXPERT_S_SHIFT 16
#define PREP_SHIFT 15
#define EXP_VEC_SHIFT 11
#define EXP_OUT_SHIFT 13
#define ROPE_TOK_SHIFT 9
#define KV_TOK_SHIFT 11
#define X_TOK_SHIFT 13
#define Q_TOK_SHIFT 14
#define TOP_SHIFT 6
#define TOP_W 32
#define ROUTER_TIE_HI 0x3b80
#define POS_SHIFT 5
#define ROUTER_SHIFT 10
#define SILU_CHUNK 8
#define TOUCH_SHIFT 14
#define TOUCH_CHUNK 64
#define EPS_LO 0x37BD
#define EPS_HI 0x3586
#define SCALE_LO 0x04F3
#define SCALE_HI 0x3DB5
#define VOCAB_LO 0x4A80
#define VOCAB_HI 0x2
#define STAGE_NORM 49
#define FRAME 96
#define BLOCK_FRAME 112
#define B_TOKENS 96
#define B_WANT 104
#define MM_FRAME 80
#define ATTN_GROUP_SHIFT 12
#define ATTN_BLOCKS 40
#define ATTN_BLOCK_SHIFT 6

#define GB_X 0
#define GB_H 8
#define GB_Q 16
#define GB_K 24
#define GB_V 32
#define GB_ATT 40
#define GB_EIN 48
#define GB_EA 56
#define GB_EB 64
#define GB_EOUT 72
#define GB_SA 80
#define GB_SB 88
#define GB_ROPE 96
#define GB_KH 104
#define GB_VH 112
#define GB_TOP 120
#define GB_POS 128
#define GB_ROUTER 136
#define GB_BUFS 18
#define GB_ON 144
#define GB_N 152
#define GB_P 160
#define GB_TOKENS 168
#define GB_SILU 176
#define GB_CNT 208
#define GB_OFF (GB_CNT + N_EXPERTS * 4)
#define GB_AP (GB_OFF + N_EXPERTS * 4 + 16)
#define GB_SIZE (GB_AP + ATTN_ARGS)
#define GB_HEAD_STRIDE (GPU_MAX_BLOCK << KV_SLOT_SHIFT)

#define GP_EMBED 0
#define GP_NORM 1
#define GP_QKV 2
#define GP_QK 3
#define GP_ATTN 4
#define GP_STORE 5
#define GP_O 6
#define GP_FFN 7
#define GP_GROUP 8
#define GP_GATE_UP 9
#define GP_SILU 10
#define GP_DOWN 11
#define GP_RES 12
#define GP_ENCODE 13
#define GP_IDLE 14
#define GP_LAST 120
#define GP_SIZE 128

    .globl  _g_tap
    .globl  _g_cancel
    .globl  _g_gpu_prof
.zerofill __DATA,__bss,_g_tap,8,3
.zerofill __DATA,__bss,_g_cancel,4,2
.zerofill __DATA,__bss,_g_gpu_prof,GP_SIZE,3
.zerofill __DATA,__bss,gb,GB_SIZE,4
.zerofill __DATA,__bss,rope_tab,MAX_BLOCK * ROPE_HALF * 8,4
.zerofill __DATA,__bss,router_in,8,3
.zerofill __DATA,__bss,mm_ents,MM_MAX << MM_ENT_SHIFT,6
.zerofill __DATA,__bss,mm_state,16,4
.zerofill __DATA,__bss,attn_span,48,4
.zerofill __DATA,__bss,attn_done,N_KV_HEADS * CACHE_LINE,CACHE_LINE_SHIFT
.zerofill __DATA,__bss,attn_parts,N_KV_HEADS * ATTN_BLOCKS * ATTN_PART_BYTES,6

    .text

.macro eps_s0
    mov     w8, #EPS_LO
    movk    w8, #EPS_HI, lsl #16
    fmov    s0, w8
.endm

.macro tokp reg, field, stride
    ldr     \reg, [x19, #\field]
    mov     x9, #(\stride)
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

.macro expert_add wofs, prep, preg, out, oshift, indim, rows
    ldr     x0, [x20, #\wofs]
    add     x0, x0, x25, lsl #EXPERT_W_SHIFT
    ldr     x1, [x20, #(\wofs + 8)]
    add     x1, x1, x25, lsl #EXPERT_S_SHIFT
    ldr     x2, [x20, #(\wofs + 16)]
    add     x2, x2, x25, lsl #EXPERT_S_SHIFT
    ldr     x3, [x19, #\prep]
    add     x3, x3, \preg, lsl #PREP_SHIFT
    ldr     x4, [x19, #\out]
    add     x4, x4, x24, lsl #\oshift
    mov     x5, #\indim
    mov     x6, #\rows
    mov     x7, #1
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
    bl      _matmul4_rows_batch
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
router_job:
    ldr     x9, [x0, #LR_ROUTER]
    sub     x3, x2, x1
    add     x0, x9, x1, lsl #12
    load_address x10, _g_ctx
    ldr     x12, [x10, #CTX_ROUTER]
    add     x2, x12, x1, lsl #2
    load_address x10, router_in
    ldr     x1, [x10]
    mov     x4, #DIM
    b       _dot_bf16_rows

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
    ldp     x23, x24, [x22]
    ldr     x25, [x22, #16]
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
    ldr     x12, [x19, #LR_KV_STRIDE]
    madd    x12, x26, x12, x24
    add     x12, x12, x10, lsl #KV_SLOT_SHIFT
    ldr     x1, [x19, #LR_K_CACHE]
    add     x1, x1, x12
    ldr     x2, [x19, #LR_V_CACHE]
    add     x2, x2, x12
    ldr     x0, [x22, #24]
    add     x0, x0, x26, lsl #ATTN_GROUP_SHIFT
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
    ldr     x2, [x19, #LR_SINKS]
    add     x2, x2, x26, lsl #5
    ldr     x3, [x22, #32]
    add     x3, x3, x26, lsl #ATTN_GROUP_SHIFT
    mov     x4, #ATTN_GROUP_HEADS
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
heads_norm:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
Lheads_one:
    mov     x0, x19
    mov     x1, x19
    mov     x2, x21
    mov     x3, #HEAD_DIM
    eps_s0
    bl      _rmsnorm_f32
    cbnz    x22, Lheads_next
    mov     x0, x19
    mov     x1, x23
    add     x2, x23, #(ROPE_HALF * 4)
    mov     x3, #ROPE_HALF
    bl      _rope_half_f32
Lheads_next:
    add     x19, x19, #HEAD_BYTES
    subs    x20, x20, #1
    b.ne    Lheads_one
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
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
    ldr     x9, [x20, #LR_KV_STRIDE]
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

    .p2align 4
tap:
    load_address x8, _g_tap
    ldr     x8, [x8]
    cbz     x8, Ltap_none
    br      x8
Ltap_none:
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
    cmp     x22, #GPU_MIN_BLOCK
    b.lo    Lcpu_block
    bl      gpu_layers
    cbnz    w0, Lforward_ret
    mov     x22, #1
    b       Lhead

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
    sub     x23, x22, #1
    mov     x0, #-1
    tokp    x1, CTX_X, DIM * 4
    bl      tap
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
    tokp    x0, CTX_Q, Q_DIM * 4
    mov     x1, #N_HEADS
    ldr     x2, [x20, #LR_Q_NORM]
    ldr     x3, [x20, #LR_FULL]
    load_address x4, rope_tab
    add     x4, x4, x23, lsl #ROPE_TOK_SHIFT
    bl      heads_norm
    tokp    x0, CTX_K, KV_DIM * 4
    mov     x1, #N_KV_HEADS
    ldr     x2, [x20, #LR_K_NORM]
    ldr     x3, [x20, #LR_FULL]
    load_address x4, rope_tab
    add     x4, x4, x23, lsl #ROPE_TOK_SHIFT
    bl      heads_norm
    tokp    x0, CTX_Q, Q_DIM * 4
    bl      scale_q
    prof_lap PROF_QKNORM_ROPE

    ldr     x8, [x20, #LR_FULL]
    mov     x0, x28
    cbnz    x8, Lkv_last
    mov     x9, #WINDOW
    udiv    x10, x28, x9
    msub    x27, x10, x9, x28
    mov     x0, x27
    lsl     x1, x23, #KV_TOK_SHIFT
    bl      kv_store
    add     x0, x27, #WINDOW
Lkv_last:
    lsl     x1, x23, #KV_TOK_SHIFT
    bl      kv_store
    prof_lap PROF_KV_STORE

    tokp    x10, CTX_Q, Q_DIM * 4
    tokp    x11, CTX_ATT, Q_DIM * 4
    load_address x8, attn_span
    stp     x10, x11, [x8, #24]
    ldr     x8, [x20, #LR_FULL]
    add     x9, x28, #1
    mov     x10, #0
    cbnz    x8, Lattn_span
    mov     x11, #WINDOW
    cmp     x9, x11
    csel    x9, x9, x11, lo
    udiv    x12, x28, x11
    msub    x10, x12, x11, x28
    add     x10, x10, #(WINDOW + 1)
    sub     x10, x10, x9
    lsl     x10, x10, #KV_SLOT_SHIFT
Lattn_span:
    add     x11, x9, #((1 << ATTN_BLOCK_SHIFT) - 1)
    lsr     x11, x11, #ATTN_BLOCK_SHIFT
    mov     x12, #ATTN_BLOCKS
    cmp     x11, x12
    csel    x11, x11, x12, lo
    load_address x8, attn_span
    stp     x9, x10, [x8]
    str     x11, [x8, #16]
    load_address x0, attn_job
    mov     x1, x20
    mov     x2, #N_KV_HEADS
    mul     x2, x2, x11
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
    ldr     x8, [x20, #LR_MOE]
    cbnz    x8, Lmoe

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
    b       Llayer_end

Lmoe:
    tok_loop Lroute
    tokp    x8, CTX_H, DIM * 4
    load_address x9, router_in
    str     x8, [x9]
    load_address x0, router_job
    mov     x1, x20
    mov     x2, #N_EXPERTS
    mov     x3, #ROUTER_CHUNK
    bl      _pool_run
    ldr     x0, [x19, #CTX_ROUTER]
    mov     x1, #N_EXPERTS
    bl      _sigmoid_f32
    ldr     x0, [x19, #CTX_ROUTER]
    tokp    x1, CTX_TOP_IDX, CACHE_LINE
    tokp    x2, CTX_TOP_W, CACHE_LINE
    mov     x3, #N_EXPERTS
    mov     x4, #TOP_EXPERTS
    bl      _topk_route
    tok_next Lroute
    prof_lap PROF_ROUTER

    tok_loop Lexp_tok
    mov     x24, #0
Lexp_up:
    tokp    x8, CTX_TOP_IDX, CACHE_LINE
    ldrsw   x25, [x8, x24, lsl #2]
    expert_add LR_GATE_W, CTX_PREP_X, x23, CTX_EXP_A, EXP_VEC_SHIFT, DIM, EXPERT_DIM
    expert_add LR_UP_W, CTX_PREP_X, x23, CTX_EXP_B, EXP_VEC_SHIFT, DIM, EXPERT_DIM
    add     x24, x24, #1
    cmp     x24, #TOP_EXPERTS
    b.lo    Lexp_up
    cbnz    x23, Lexp_up_go
    mmadd   LR_SH_GATE_W, CTX_PREP_X, CTX_MLP_A, DIM, SHARED_DIM
    mmadd   LR_SH_UP_W, CTX_PREP_X, CTX_MLP_B, DIM, SHARED_DIM
Lexp_up_go:
    bl      mm_go
    prof_lap PROF_GATE_UP
    cbnz    x23, Lexp_silu
    tok_loop Lsh_silu
    tokp    x0, CTX_MLP_A, SHARED_DIM * 4
    tokp    x1, CTX_MLP_B, SHARED_DIM * 4
    mov     x2, #SHARED_DIM
    bl      _silu_mul_f32
    prof_lap PROF_SILU
    prep    CTX_MLP_A, SHARED_DIM * 4, SHARED_DIM, CTX_PREP_MLP
    prof_lap PROF_PREP
    tok_next Lsh_silu
    mov     x23, #0

Lexp_silu:
    ldr     x0, [x19, #CTX_EXP_A]
    ldr     x1, [x19, #CTX_EXP_B]
    mov     x2, #(TOP_EXPERTS * EXPERT_DIM)
    bl      _silu_mul_f32
    prof_lap PROF_SILU
    mov     x24, #0
Lexp_prep:
    ldr     x0, [x19, #CTX_EXP_A]
    add     x0, x0, x24, lsl #EXP_VEC_SHIFT
    mov     x1, #EXPERT_DIM
    ldr     x2, [x19, #CTX_PREP_EXP]
    add     x2, x2, x24, lsl #PREP_SHIFT
    bl      _matmul4_prep
    add     x24, x24, #1
    cmp     x24, #TOP_EXPERTS
    b.lo    Lexp_prep
    prof_lap PROF_PREP

    mov     x24, #0
Lexp_down:
    tokp    x8, CTX_TOP_IDX, CACHE_LINE
    ldrsw   x25, [x8, x24, lsl #2]
    expert_add LR_DOWN_W, CTX_PREP_EXP, x24, CTX_EXP_OUT, EXP_OUT_SHIFT, EXPERT_DIM, DIM
    add     x24, x24, #1
    cmp     x24, #TOP_EXPERTS
    b.lo    Lexp_down
    cbnz    x23, Lexp_down_go
    mmadd   LR_SH_DOWN_W, CTX_PREP_MLP, CTX_H, SHARED_DIM, DIM
Lexp_down_go:
    bl      mm_go
    prof_lap PROF_DOWN

    add_h_to_x
    mov     x24, #0
Lexp_sum:
    tokp    x0, CTX_X, DIM * 4
    ldr     x1, [x19, #CTX_EXP_OUT]
    add     x1, x1, x24, lsl #EXP_OUT_SHIFT
    mov     x2, #DIM
    tokp    x8, CTX_TOP_W, CACHE_LINE
    ldr     s0, [x8, x24, lsl #2]
    bl      _saxpy_f32
    add     x24, x24, #1
    cmp     x24, #TOP_EXPERTS
    b.lo    Lexp_sum
    prof_lap PROF_RESIDUAL
    tok_next Lexp_tok

Llayer_end:
    sub     x23, x22, #1
    mov     x0, x21
    tokp    x1, CTX_X, DIM * 4
    bl      tap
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
    mov     x0, #STAGE_NORM
    tokp    x1, CTX_H, DIM * 4
    bl      tap
    prof_lap PROF_FINAL_NORM
    prep    CTX_H, DIM * 4, DIM, CTX_PREP_X
    prof_lap PROF_PREP
    ldp     x0, x1, [x19, #CTX_HEAD_W]
    ldr     x2, [x19, #CTX_HEAD_B]
    tokp    x3, CTX_PREP_X, PREP_SIZE
    ldr     x4, [x19, #CTX_LOGITS]
    mov     x5, #DIM
    movz    x6, #VOCAB_LO
    movk    x6, #VOCAB_HI, lsl #16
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
    add     x0, x0, x8, lsl #11
    ldr     x1, [x9, #CTX_EMB_S]
    add     x1, x1, x8, lsl #7
    ldr     x2, [x9, #CTX_EMB_B]
    add     x2, x2, x8, lsl #7
    mov     x4, #DIM
    b       _embed_row8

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
    ldr     x3, [x9, #CTX_K_FULL]
    ldp     x4, x10, [x9, #CTX_ARENA]
    add     x4, x4, x10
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

    .globl  _model_block_len
    .p2align 4
_model_block_len:
    load_address x9, gb
    ldr     x8, [x9, #GB_ON]
    cbz     x8, Lblen_cpu
    cmp     x0, #GPU_MIN_BLOCK
    b.lo    Lblen_cpu
    mov     x9, #GPU_MAX_BLOCK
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

.macro gtok reg, field, shift
    ldr     \reg, [x19, #\field]
    add     \reg, \reg, x21, lsl #\shift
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

.macro gmm wofs, xb, xs, ob, os, rows, indim
    ldp     x0, x1, [x20, #\wofs]
    ldr     x2, [x20, #(\wofs + 16)]
    ldr     x3, [x19, #\xb]
    mov     x4, #\xs
    ldr     x5, [x19, #\ob]
    mov     x6, #\os
    mov     x7, #\rows
    mov     x8, #\indim
    stp     x8, x22, [sp]
    bl      _gpu_matmul4
    cbnz    w0, gpu_fail
.endm

.macro gexp wofs, xb, xsh, xs, ob, osh, os, rows, indim
    ldp     x0, x1, [x20, #\wofs]
    ldr     x2, [x20, #(\wofs + 16)]
    add     x0, x0, x23, lsl #EXPERT_W_SHIFT
    add     x1, x1, x23, lsl #EXPERT_S_SHIFT
    add     x2, x2, x23, lsl #EXPERT_S_SHIFT
    ldr     x3, [x19, #\xb]
    add     x3, x3, x24, lsl #\xsh
    mov     x4, #\xs
    ldr     x5, [x19, #\ob]
    add     x5, x5, x24, lsl #\osh
    mov     x6, #\os
    mov     x7, #\rows
    mov     x8, #\indim
    stp     x8, x25, [sp]
    bl      _gpu_matmul4
    cbnz    w0, gpu_fail
.endm

.macro expert_span skip
    add     x9, x19, #GB_OFF
    add     x9, x9, x23, lsl #2
    ldp     w24, w25, [x9]
    sub     w25, w25, w24
    cbz     w25, \skip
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
gb_tap:
    load_address x9, gb
    ldr     x1, [x9, #GB_X]
    ldr     x10, [x9, #GB_N]
    sub     x10, x10, #1
    add     x1, x1, x10, lsl #X_TOK_SHIFT
    b       tap

    .p2align 4
gb_embed_job:
    job_enter
    job_loop Lge
    ldr     x8, [x19, #GB_TOKENS]
    ldrsw   x0, [x8, x21, lsl #2]
    gtok    x1, GB_X, X_TOK_SHIFT
    bl      embed_one
    ldr     x8, [x19, #GB_P]
    add     x0, x8, x21
    gtok    x1, GB_ROPE, ROPE_TOK_SHIFT
    bl      rope_row
    job_next Lge

    .p2align 4
gb_norm_job:
    job_enter
    job_loop Lgn
    gtok    x0, GB_H, X_TOK_SHIFT
    gtok    x1, GB_X, X_TOK_SHIFT
    mov     x2, x20
    mov     x3, #DIM
    eps_s0
    bl      _rmsnorm_f32
    job_next Lgn

    .p2align 4
gb_qk_job:
    job_enter
    job_loop Lgq
    gtok    x23, GB_Q, Q_TOK_SHIFT
    gtok    x24, GB_ROPE, ROPE_TOK_SHIFT
    mov     x0, x23
    mov     x1, #N_HEADS
    ldr     x2, [x20, #LR_Q_NORM]
    ldr     x3, [x20, #LR_FULL]
    mov     x4, x24
    bl      heads_norm
    gtok    x0, GB_K, KV_TOK_SHIFT
    mov     x1, #N_KV_HEADS
    ldr     x2, [x20, #LR_K_NORM]
    ldr     x3, [x20, #LR_FULL]
    mov     x4, x24
    bl      heads_norm
    mov     x0, x23
    bl      scale_q
    mov     x23, #0
Lgq_head:
    mov     x24, #GB_HEAD_STRIDE
    mul     x24, x24, x23
    add     x24, x24, x21, lsl #KV_SLOT_SHIFT
    gtok    x0, GB_K, KV_TOK_SHIFT
    add     x0, x0, x23, lsl #9
    ldr     x1, [x19, #GB_KH]
    add     x1, x1, x24
    mov     x2, #HEAD_DIM
    bl      _f32_to_f16
    gtok    x0, GB_V, KV_TOK_SHIFT
    add     x0, x0, x23, lsl #9
    ldr     x1, [x19, #GB_VH]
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
    add     x6, x19, #GB_AP
    ldr     x8, [x19, #GB_P]
    ldr     x9, [x20, #LR_FULL]
    mov     x10, x8
    mov     x11, #0
    mov     x12, #0
    cbnz    x9, Lgat_args
    mov     x11, #(WINDOW - 1)
    cmp     x8, x11
    csel    x10, x8, x11, lo
    cbz     x10, Lgat_args
    sub     x13, x8, #1
    mov     x14, #WINDOW
    udiv    x15, x13, x14
    msub    x12, x15, x14, x13
    add     x12, x12, #(WINDOW + 1)
    sub     x12, x12, x10
Lgat_args:
    stp     w22, w10, [x6]
    mov     x14, #(GB_HEAD_STRIDE / 2)
    stp     w11, w14, [x6, #8]
    ldr     x13, [x20, #LR_KV_STRIDE]
    lsr     x13, x13, #1
    mov     w14, #ATTN_GROUP_HEADS
    stp     w13, w14, [x6, #16]
    ldr     x9, [x20, #LR_SINKS]
    ldp     q0, q1, [x9]
    ldp     q2, q3, [x9, #32]
    ldp     q4, q5, [x9, #64]
    ldp     q6, q7, [x9, #96]
    stp     q0, q1, [x6, #32]
    stp     q2, q3, [x6, #64]
    stp     q4, q5, [x6, #96]
    stp     q6, q7, [x6, #128]
    lsl     x12, x12, #KV_SLOT_SHIFT
    ldr     x0, [x19, #GB_Q]
    ldr     x1, [x19, #GB_KH]
    ldr     x2, [x19, #GB_VH]
    ldr     x3, [x20, #LR_K_CACHE]
    add     x3, x3, x12
    ldr     x4, [x20, #LR_V_CACHE]
    add     x4, x4, x12
    ldr     x5, [x19, #GB_ATT]
    mov     x7, #N_KV_HEADS
    bl      _gpu_attn
    cbnz    w0, gpu_fail
    ldp     x29, x30, [sp], #16
    ret

    .p2align 4
gb_put:
    lsl     x10, x0, #KV_SLOT_SHIFT
    ldr     x11, [x20, #LR_KV_STRIDE]
    ldr     x12, [x20, #LR_K_CACHE]
    add     x12, x12, x10
    ldr     x13, [x20, #LR_V_CACHE]
    add     x13, x13, x10
    ldr     x14, [x19, #GB_KH]
    add     x14, x14, x21, lsl #KV_SLOT_SHIFT
    ldr     x15, [x19, #GB_VH]
    add     x15, x15, x21, lsl #KV_SLOT_SHIFT
    mov     x16, #GB_HEAD_STRIDE
    mov     x9, #N_KV_HEADS
Lput_head:
    mov     x2, x14
    mov     x3, x12
    mov     x4, x15
    mov     x5, x13
    mov     x1, #(HEAD_DIM * 2 / 32)
Lput_row:
    ldp     q0, q1, [x2], #32
    stp     q0, q1, [x3], #32
    ldp     q2, q3, [x4], #32
    stp     q2, q3, [x5], #32
    subs    x1, x1, #1
    b.ne    Lput_row
    add     x12, x12, x11
    add     x13, x13, x11
    add     x14, x14, x16
    add     x15, x15, x16
    subs    x9, x9, #1
    b.ne    Lput_head
    ret

    .p2align 4
gb_store_job:
    job_enter
    job_loop Lgs
    ldr     x8, [x19, #GB_P]
    add     x0, x8, x21
    ldr     x9, [x20, #LR_FULL]
    cbnz    x9, Lgs_put
    ldr     x10, [x19, #GB_N]
    add     x11, x21, #WINDOW
    cmp     x11, x10
    b.lo    Lgs_next
    mov     x12, #WINDOW
    udiv    x13, x0, x12
    msub    x23, x13, x12, x0
    mov     x0, x23
    bl      gb_put
    add     x0, x23, #WINDOW
Lgs_put:
    bl      gb_put
Lgs_next:
    job_next Lgs

    .p2align 4
gb_ffn_job:
    job_enter
    job_loop Lgf
    gtok    x0, GB_X, X_TOK_SHIFT
    gtok    x1, GB_H, X_TOK_SHIFT
    mov     x2, #DIM
    bl      _vec_add_f32
    gtok    x0, GB_H, X_TOK_SHIFT
    gtok    x1, GB_X, X_TOK_SHIFT
    ldr     x2, [x20, #LR_FFN_NORM]
    mov     x3, #DIM
    eps_s0
    bl      _rmsnorm_f32
    job_next Lgf

    .p2align 4
gb_top_job:
    job_enter
    job_loop Lgt
    sub     sp, sp, #64
    gtok    x0, GB_ROUTER, ROUTER_SHIFT
    mov     x1, #N_EXPERTS
    mov     x2, #(TOP_EXPERTS + 1)
    mov     x3, sp
    add     x4, sp, #32
    mov     x5, #0
    bl      _topk_f32
    ldp     s0, s1, [sp, #((TOP_EXPERTS - 1) * 4)]
    add     sp, sp, #64
    fsub    s0, s0, s1
    movz    w9, #ROUTER_TIE_HI, lsl #16
    fmov    s1, w9
    fcmp    s0, s1
    b.hs    Lgt_sel
    ldr     x0, [x20, #LR_ROUTER]
    gtok    x1, GB_H, X_TOK_SHIFT
    gtok    x2, GB_ROUTER, ROUTER_SHIFT
    mov     x3, #N_EXPERTS
    mov     x4, #DIM
    bl      _dot_bf16_rows
Lgt_sel:
    gtok    x0, GB_ROUTER, ROUTER_SHIFT
    mov     x1, #N_EXPERTS
    bl      _sigmoid_f32
    gtok    x0, GB_ROUTER, ROUTER_SHIFT
    gtok    x1, GB_TOP, TOP_SHIFT
    add     x2, x1, #TOP_W
    mov     x3, #N_EXPERTS
    mov     x4, #TOP_EXPERTS
    bl      _topk_route
    job_next Lgt

    .p2align 4
gb_group:
    load_address x9, gb
    add     x10, x9, #GB_CNT
    add     x11, x9, #GB_OFF
    ldr     x12, [x9, #GB_N]
    mov     x13, #0
Lgrp_zero:
    str     xzr, [x10, x13, lsl #3]
    add     x13, x13, #1
    cmp     x13, #(N_EXPERTS / 2)
    b.lo    Lgrp_zero
    ldr     x14, [x9, #GB_TOP]
    mov     x13, #0
Lgrp_count:
    mov     x15, #0
Lgrp_count_slot:
    ldrsw   x16, [x14, x15, lsl #2]
    ldr     w17, [x10, x16, lsl #2]
    add     w17, w17, #1
    str     w17, [x10, x16, lsl #2]
    add     x15, x15, #1
    cmp     x15, #TOP_EXPERTS
    b.lo    Lgrp_count_slot
    add     x14, x14, #(1 << TOP_SHIFT)
    add     x13, x13, #1
    cmp     x13, x12
    b.lo    Lgrp_count
    mov     x13, #0
    mov     w15, #0
Lgrp_scan:
    ldr     w16, [x10, x13, lsl #2]
    str     w15, [x11, x13, lsl #2]
    str     w15, [x10, x13, lsl #2]
    add     w15, w15, w16
    add     x13, x13, #1
    cmp     x13, #N_EXPERTS
    b.lo    Lgrp_scan
    str     w15, [x11, x13, lsl #2]
    ldr     x14, [x9, #GB_TOP]
    ldr     x1, [x9, #GB_POS]
    mov     x13, #0
Lgrp_place:
    mov     x15, #0
Lgrp_place_slot:
    ldrsw   x16, [x14, x15, lsl #2]
    ldr     w17, [x10, x16, lsl #2]
    str     w17, [x1, x15, lsl #2]
    add     w17, w17, #1
    str     w17, [x10, x16, lsl #2]
    add     x15, x15, #1
    cmp     x15, #TOP_EXPERTS
    b.lo    Lgrp_place_slot
    add     x14, x14, #(1 << TOP_SHIFT)
    add     x1, x1, #(1 << POS_SHIFT)
    add     x13, x13, #1
    cmp     x13, x12
    b.lo    Lgrp_place
    ret

    .p2align 4
gb_gather_job:
    job_enter
    job_loop Lgg
    mov     x23, #0
Lgg_slot:
    gtok    x8, GB_POS, POS_SHIFT
    ldrsw   x8, [x8, x23, lsl #2]
    ldr     x0, [x19, #GB_EIN]
    add     x0, x0, x8, lsl #X_TOK_SHIFT
    gtok    x1, GB_H, X_TOK_SHIFT
    mov     x2, #(DIM * 4)
    bl      _memcpy
    add     x23, x23, #1
    cmp     x23, #TOP_EXPERTS
    b.lo    Lgg_slot
    job_next Lgg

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
    gtok    x0, GB_X, X_TOK_SHIFT
    gtok    x1, GB_H, X_TOK_SHIFT
    mov     x2, #DIM
    bl      _vec_add_f32
    ldr     x8, [x20, #LR_MOE]
    cbz     x8, Lgr_next
    mov     x23, #0
Lgr_slot:
    gtok    x8, GB_POS, POS_SHIFT
    ldrsw   x8, [x8, x23, lsl #2]
    ldr     x1, [x19, #GB_EOUT]
    add     x1, x1, x8, lsl #X_TOK_SHIFT
    gtok    x0, GB_X, X_TOK_SHIFT
    mov     x2, #DIM
    gtok    x8, GB_TOP, TOP_SHIFT
    add     x8, x8, #TOP_W
    ldr     s0, [x8, x23, lsl #2]
    bl      _saxpy_f32
    add     x23, x23, #1
    cmp     x23, #TOP_EXPERTS
    b.lo    Lgr_slot
Lgr_next:
    job_next Lgr

    .p2align 4
gpu_layers:
    sub     sp, sp, #96
    stp     x29, x30, [sp, #16]
    add     x29, sp, #16
    stp     x19, x20, [sp, #32]
    stp     x21, x22, [sp, #48]
    stp     x23, x24, [sp, #64]
    str     x25, [sp, #80]
    load_address x19, gb
    mov     x22, x1
    stp     x1, x2, [x19, #GB_N]
    str     x0, [x19, #GB_TOKENS]
    gstamp  GP_IDLE
    prun    gb_embed_job, x22
    mov     x0, #-1
    bl      gb_tap
    gstamp  GP_EMBED
    load_address x20, _g_ctx
    add     x20, x20, #CTX_LAYERS
    mov     x21, #0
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
    gcommit
    mov     x1, x20
    prun    gb_store_job, x22
    gstamp  GP_STORE
    gsync   GP_O
    mov     x1, x20
    prun    gb_ffn_job, x22
    gstamp  GP_FFN
    ldr     x8, [x20, #LR_MOE]
    cbnz    x8, Lg_moe
    bl      _gpu_begin
    gmm     LR_GATE_W, GB_H, DIM, GB_EIN, MLP_DIM, MLP_DIM, DIM
    gmm     LR_UP_W, GB_H, DIM, GB_EOUT, MLP_DIM, MLP_DIM, DIM
    gwait   GP_GATE_UP
    gsilu   GB_EIN, GB_EOUT, MLP_DIM, x22
    gstamp  GP_SILU
    bl      _gpu_begin
    gmm     LR_DOWN_W, GB_EIN, MLP_DIM, GB_H, DIM, DIM, MLP_DIM
    gwait   GP_DOWN
    b       Lg_res
Lg_moe:
    bl      _gpu_begin
    ldr     x0, [x20, #LR_ROUTER]
    ldr     x1, [x19, #GB_H]
    ldr     x2, [x19, #GB_ROUTER]
    mov     x3, x22
    mov     x4, #N_EXPERTS
    mov     x5, #DIM
    bl      _gpu_router
    cbnz    w0, gpu_fail
    gwait   GP_FFN
    bl      _gpu_begin
    gmm     LR_SH_GATE_W, GB_H, DIM, GB_SA, SHARED_DIM, SHARED_DIM, DIM
    gmm     LR_SH_UP_W, GB_H, DIM, GB_SB, SHARED_DIM, SHARED_DIM, DIM
    gcommit
    mov     x1, x20
    prun    gb_top_job, x22
    gstamp  GP_FFN
    bl      gb_group
    prun    gb_gather_job, x22
    gstamp  GP_GROUP
    gsync   GP_GATE_UP
    bl      _gpu_begin
    mov     x23, #0
Lg_up:
    expert_span Lg_up_next
    gexp    LR_GATE_W, GB_EIN, X_TOK_SHIFT, DIM, GB_EA, EXP_VEC_SHIFT, EXPERT_DIM, EXPERT_DIM, DIM
    gexp    LR_UP_W, GB_EIN, X_TOK_SHIFT, DIM, GB_EB, EXP_VEC_SHIFT, EXPERT_DIM, EXPERT_DIM, DIM
Lg_up_next:
    add     x23, x23, #1
    cmp     x23, #N_EXPERTS
    b.lo    Lg_up
    gcommit
    gsilu   GB_SA, GB_SB, SHARED_DIM, x22
    gstamp  GP_SILU
    gsync   GP_GATE_UP
    mov     x9, #TOP_EXPERTS
    mul     x11, x22, x9
    gsilu   GB_EA, GB_EB, EXPERT_DIM, x11
    gstamp  GP_SILU
    bl      _gpu_begin
    mov     x23, #0
Lg_down:
    expert_span Lg_down_next
    gexp    LR_DOWN_W, GB_EA, EXP_VEC_SHIFT, EXPERT_DIM, GB_EOUT, X_TOK_SHIFT, DIM, DIM, EXPERT_DIM
Lg_down_next:
    add     x23, x23, #1
    cmp     x23, #N_EXPERTS
    b.lo    Lg_down
    gmm     LR_SH_DOWN_W, GB_SA, SHARED_DIM, GB_H, DIM, DIM, SHARED_DIM
    gwait   GP_DOWN
Lg_res:
    mov     x1, x20
    prun    gb_res_job, x22
    gstamp  GP_RES
    mov     x0, x21
    bl      gb_tap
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
    add     x1, x1, x9, lsl #X_TOK_SHIFT
    mov     x2, #(DIM * 4)
    bl      _memcpy
    mov     w0, #0
Lg_ret:
    ldr     x25, [sp, #80]
    ldp     x23, x24, [sp, #64]
    ldp     x21, x22, [sp, #48]
    ldp     x19, x20, [sp, #32]
    ldp     x29, x30, [sp, #16]
    add     sp, sp, #96
    ret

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
    .quad   TOP_EXPERTS * DIM * 4, TOP_EXPERTS * EXPERT_DIM * 4, TOP_EXPERTS * EXPERT_DIM * 4, TOP_EXPERTS * DIM * 4
    .quad   SHARED_DIM * 4, SHARED_DIM * 4, ROPE_HALF * 8, KV_DIM * 2, KV_DIM * 2
    .quad   1 << TOP_SHIFT, 1 << POS_SHIFT, N_EXPERTS * 4
