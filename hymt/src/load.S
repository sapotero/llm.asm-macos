#include "defs.h"

#define ctx x19
#define TABLE_ENTRY 32
#define PATH_BUF_SIZE 1024
#define PATTERN_BUF_SIZE 512
#define PREFIX_BUF_SIZE 64
#define DECIMAL 10
#define OFFSETS_KEY_LEN 16
#define HEADER_LEN_AT 24
#define DATA_ALIGN 64
#define READ_CHUNK 0x40000000
#define LAYER_CACHE (N_KV_HEADS * HEAD_DIM * 2)
#define Q_BYTES (Q_DIM * DIM / 2)
#define Q_GROUP_BYTES (Q_DIM * DIM / 64 * 2)
#define KV_BYTES (KV_DIM * DIM / 2)
#define KV_GROUP_BYTES (KV_DIM * DIM / 64 * 2)
#define MLP_BYTES (MLP_DIM * DIM / 2)
#define MLP_GROUP_BYTES (MLP_DIM * DIM / 64 * 2)
#define VOCAB_BYTES (VOCAB * DIM / 2)
#define VOCAB_GROUP_BYTES (VOCAB * DIM / 64 * 2)

    .globl  _g_ctx
.zerofill __DATA,__bss,_g_ctx,CTX_SIZE,CACHE_LINE_SHIFT
.zerofill __DATA,__bss,path_buf,PATH_BUF_SIZE,4
.zerofill __DATA,__bss,pattern_buf,PATTERN_BUF_SIZE,4
.zerofill __DATA,__bss,prefix_buf,PREFIX_BUF_SIZE,4

    .section __TEXT,__cstring
file_fmt:
    .asciz  "%s/model.safetensors"
prefix_fmt:
    .asciz  "model.layers.%ld."
pattern_fmt:
    .asciz  "\"%s%s\":{"
offsets_key:
    .asciz  "\"data_offsets\":["
empty_str:
    .asciz  ""
error_fmt:
    .asciz  "error: %s\n"
error_file_fmt:
    .asciz  "error: cannot open or map %s\n"
error_tensor_fmt:
    .asciz  "error: tensor %s%s: %s\n"
msg_args:
    .asciz  "context length or thread count out of range"
msg_memory:
    .asciz  "cannot allocate the work memory"
msg_count:
    .asciz  "tensor count differs from 804"
msg_missing:
    .asciz  "not found in the file header"
msg_offsets:
    .asciz  "bad data_offsets"
msg_length:
    .asciz  "byte length differs from the expected length"
n_embed_w:
    .asciz  "model.embed_tokens.weight"
n_embed_s:
    .asciz  "model.embed_tokens.scales"
n_embed_b:
    .asciz  "model.embed_tokens.biases"
n_norm:
    .asciz  "model.norm.weight"
n_attn_norm:
    .asciz  "input_layernorm.weight"
n_ffn_norm:
    .asciz  "post_attention_layernorm.weight"
n_q_norm:
    .asciz  "self_attn.query_layernorm.weight"
n_k_norm:
    .asciz  "self_attn.key_layernorm.weight"
n_q_w:
    .asciz  "self_attn.q_proj.weight"
n_q_s:
    .asciz  "self_attn.q_proj.scales"
n_q_b:
    .asciz  "self_attn.q_proj.biases"
n_k_w:
    .asciz  "self_attn.k_proj.weight"
n_k_s:
    .asciz  "self_attn.k_proj.scales"
n_k_b:
    .asciz  "self_attn.k_proj.biases"
n_v_w:
    .asciz  "self_attn.v_proj.weight"
n_v_s:
    .asciz  "self_attn.v_proj.scales"
n_v_b:
    .asciz  "self_attn.v_proj.biases"
n_o_w:
    .asciz  "self_attn.o_proj.weight"
n_o_s:
    .asciz  "self_attn.o_proj.scales"
n_o_b:
    .asciz  "self_attn.o_proj.biases"
n_gate_w:
    .asciz  "mlp.gate_proj.weight"
n_gate_s:
    .asciz  "mlp.gate_proj.scales"
n_gate_b:
    .asciz  "mlp.gate_proj.biases"
n_up_w:
    .asciz  "mlp.up_proj.weight"
n_up_s:
    .asciz  "mlp.up_proj.scales"
n_up_b:
    .asciz  "mlp.up_proj.biases"
n_down_w:
    .asciz  "mlp.down_proj.weight"
n_down_s:
    .asciz  "mlp.down_proj.scales"
n_down_b:
    .asciz  "mlp.down_proj.biases"

.macro tensor name, bytes, dest, expand
    .quad   \name, \bytes, \dest, \expand
.endm

    .section __DATA,__const
    .p2align 3
global_table:
    tensor  n_embed_w, VOCAB_BYTES, CTX_EMB_W, 0
    tensor  n_embed_s, VOCAB_GROUP_BYTES, CTX_EMB_S, 0
    tensor  n_embed_b, VOCAB_GROUP_BYTES, CTX_EMB_B, 0
    tensor  n_norm, DIM * 2, CTX_NORM, DIM
global_table_end:
layer_table:
    tensor  n_attn_norm, DIM * 2, LR_ATTN_NORM, DIM
    tensor  n_ffn_norm, DIM * 2, LR_FFN_NORM, DIM
    tensor  n_q_norm, HEAD_DIM * 2, LR_Q_NORM, HEAD_DIM
    tensor  n_k_norm, HEAD_DIM * 2, LR_K_NORM, HEAD_DIM
    tensor  n_q_w, Q_BYTES, LR_Q_W, 0
    tensor  n_q_s, Q_GROUP_BYTES, LR_Q_S, 0
    tensor  n_q_b, Q_GROUP_BYTES, LR_Q_B, 0
    tensor  n_k_w, KV_BYTES, LR_K_W, 0
    tensor  n_k_s, KV_GROUP_BYTES, LR_K_S, 0
    tensor  n_k_b, KV_GROUP_BYTES, LR_K_B, 0
    tensor  n_v_w, KV_BYTES, LR_V_W, 0
    tensor  n_v_s, KV_GROUP_BYTES, LR_V_S, 0
    tensor  n_v_b, KV_GROUP_BYTES, LR_V_B, 0
    tensor  n_o_w, Q_BYTES, LR_O_W, 0
    tensor  n_o_s, Q_GROUP_BYTES, LR_O_S, 0
    tensor  n_o_b, Q_GROUP_BYTES, LR_O_B, 0
    tensor  n_gate_w, MLP_BYTES, LR_GATE_W, 0
    tensor  n_gate_s, MLP_GROUP_BYTES, LR_GATE_S, 0
    tensor  n_gate_b, MLP_GROUP_BYTES, LR_GATE_B, 0
    tensor  n_up_w, MLP_BYTES, LR_UP_W, 0
    tensor  n_up_s, MLP_GROUP_BYTES, LR_UP_S, 0
    tensor  n_up_b, MLP_GROUP_BYTES, LR_UP_B, 0
    tensor  n_down_w, MLP_BYTES, LR_DOWN_W, 0
    tensor  n_down_s, MLP_GROUP_BYTES, LR_DOWN_S, 0
    tensor  n_down_b, MLP_GROUP_BYTES, LR_DOWN_B, 0
layer_table_end:
rope_base:
    .double ROPE_BASE
.macro mov32 reg, val
    movz    \reg, #((\val) & 0xffff)
    movk    \reg, #(((\val) >> 16) & 0xffff), lsl #16
.endm

.macro slot offset, size
    str     x24, [ctx, #\offset]
    mov32   x8, \size
    add     x24, x24, x8
.endm

.macro resolve table, table_end, dest, prefix
    load_address x0, \table
    load_address x1, \table_end
    mov     x2, \dest
    load_address x3, \prefix
    bl      Lresolve
    cbnz    w0, Lload_fail
.endm

    .text

    .globl  _model_load
    .p2align 4
_model_load:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    sub     sp, sp, #32
    load_address ctx, _g_ctx
    mov     x20, x0
    mov     x21, x1
    mov     x22, x2
    sub     x8, x21, #1
    mov32   x9, MAX_CTX
    cmp     x8, x9
    b.hs    Lload_error_args
    sub     x8, x22, #1
    cmp     x8, #MAX_THREADS
    b.hs    Lload_error_args
    str     x21, [ctx, #CTX_CTX]
    str     x22, [ctx, #CTX_THREADS]
    str     xzr, [ctx, #CTX_TENSORS]

    load_address x0, path_buf
    mov     x1, #PATH_BUF_SIZE
    load_address x2, file_fmt
    str     x20, [sp]
    bl      _snprintf
    load_address x0, path_buf
    mov     w1, #SYS_O_RDONLY
    bl      _open
    tbnz    w0, #31, Lload_error_file
    mov     w25, w0
    mov     x1, #0
    mov     w2, #SYS_SEEK_END
    bl      _lseek
    mov     x26, x0
    mov     w0, w25
    add     x1, sp, #HEADER_LEN_AT
    mov     x2, #8
    mov     x3, #0
    bl      _pread
    cmp     x0, #8
    b.ne    Lload_error_file
    ldr     x8, [sp, #HEADER_LEN_AT]
    sub     x9, x26, #8
    cmp     x8, x9
    b.hi    Lload_error_file
    str     x26, [ctx, #CTX_FILE_LEN]
    add     x8, x8, #8
    neg     x8, x8
    and     x27, x8, #(DATA_ALIGN - 1)

    mov     x24, #0
    bl      Lload_layout
    mov     x0, #0
    mov     x1, x24
    mov     w2, #SYS_PROT_READ_WRITE
    mov     w3, #SYS_MAP_ANON_PRIVATE
    mov     w4, #-1
    mov     x5, #0
    bl      _mmap
    cmn     x0, #1
    b.eq    Lload_error_memory
    str     x0, [ctx, #CTX_ARENA]
    str     x24, [ctx, #CTX_ARENA_SIZE]
    mov     x24, x0
    bl      Lload_layout

    ldr     x28, [ctx, #CTX_FILE]
    mov     x23, #0
Lload_read:
    mov     w0, w25
    add     x1, x28, x23
    sub     x2, x26, x23
    mov     x9, #READ_CHUNK
    cmp     x2, x9
    csel    x2, x2, x9, lo
    mov     x3, x23
    bl      _pread
    cmp     x0, #0
    b.le    Lload_error_file
    add     x23, x23, x0
    cmp     x23, x26
    b.lo    Lload_read
    mov     w0, w25
    bl      _close

    mov     x23, #0
    ldr     x25, [ctx, #CTX_ROPE_FREQ]
Lload_rope_loop:
    scvtf   d1, x23
    mov     x8, #-ROPE_HALF
    scvtf   d2, x8
    fdiv    d1, d1, d2
    adrp    x8, rope_base@PAGE
    ldr     d0, [x8, rope_base@PAGEOFF]
    bl      _pow
    fcvt    s0, d0
    str     s0, [x25, x23, lsl #2]
    add     x23, x23, #1
    cmp     x23, #ROPE_HALF
    b.lo    Lload_rope_loop

    resolve global_table, global_table_end, ctx, empty_str

    mov     x23, #0
    add     x25, ctx, #CTX_LAYERS
    ldr     x26, [ctx, #CTX_K_CACHE]
    ldr     x27, [ctx, #CTX_V_CACHE]
    ldr     x28, [ctx, #CTX_KV_STRIDE]
    mov     x9, #N_KV_HEADS
    mul     x28, x28, x9
Lload_layer_loop:
    load_address x0, prefix_buf
    mov     x1, #PREFIX_BUF_SIZE
    load_address x2, prefix_fmt
    str     x23, [sp]
    bl      _snprintf
    resolve layer_table, layer_table_end, x25, prefix_buf
    stp     x26, x27, [x25, #LR_K_CACHE]
    add     x26, x26, x28
    add     x27, x27, x28
    add     x25, x25, #LR_SIZE
    add     x23, x23, #1
    cmp     x23, #N_LAYERS
    b.lo    Lload_layer_loop

    ldr     x8, [ctx, #CTX_TENSORS]
    cmp     x8, #N_TENSORS
    b.ne    Lload_error_count
    mov     w0, #0
Lload_return:
    add     sp, sp, #32
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

Lload_error_file:
    load_address x8, path_buf
    str     x8, [sp]
    mov     w0, #FD_STDERR
    load_address x1, error_file_fmt
    bl      _dprintf
    b       Lload_fail
Lload_error_args:
    load_address x8, msg_args
    b       Lload_error_message
Lload_error_memory:
    load_address x8, msg_memory
    b       Lload_error_message
Lload_error_count:
    load_address x8, msg_count
Lload_error_message:
    str     x8, [sp]
    mov     w0, #FD_STDERR
    load_address x1, error_fmt
    bl      _dprintf
Lload_fail:
    mov     w0, #1
    b       Lload_return

    .p2align 4
Lload_layout:
    add     x9, x24, x27
    str     x9, [ctx, #CTX_FILE]
    add     x9, x9, x26
    add     x9, x9, #(DATA_ALIGN - 1)
    and     x24, x9, #-DATA_ALIGN
    slot    CTX_X, MAX_BLOCK * DIM * 4
    slot    CTX_H, MAX_BLOCK * DIM * 4
    slot    CTX_Q, MAX_BLOCK * Q_DIM * 4 + (ATTN_GROUP_HEADS - GROUP_HEADS) * HEAD_DIM * 4
    slot    CTX_K, MAX_BLOCK * KV_DIM * 4
    slot    CTX_V, MAX_BLOCK * KV_DIM * 4
    slot    CTX_ATT, MAX_BLOCK * Q_DIM * 4
    slot    CTX_MLP_A, MAX_BLOCK * MLP_DIM * 4
    slot    CTX_MLP_B, MAX_BLOCK * MLP_DIM * 4
    slot    CTX_LOGITS, VOCAB * 4
    slot    CTX_PREP_X, MAX_BLOCK * PREP_SIZE
    slot    CTX_PREP_ATT, MAX_BLOCK * PREP_SIZE
    slot    CTX_PREP_MLP, MAX_BLOCK * PREP_SIZE
    slot    CTX_ROPE_FREQ, ROPE_HALF * 4
    slot    CTX_F32_NEXT, F32_REGION
    mov     x9, #(HEAD_DIM * 2)
    mul     x9, x21, x9
    str     x9, [ctx, #CTX_KV_STRIDE]
    mov32   x9, N_LAYERS * LAYER_CACHE
    mul     x9, x21, x9
    str     x24, [ctx, #CTX_K_CACHE]
    add     x24, x24, x9
    str     x24, [ctx, #CTX_V_CACHE]
    add     x24, x24, x9
    ret

    .p2align 4
Lresolve:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    sub     sp, sp, #32
    load_address ctx, _g_ctx
    mov     x20, x0
    mov     x21, x1
    mov     x22, x2
    mov     x23, x3
Lresolve_loop:
    cmp     x20, x21
    b.hs    Lresolve_done
    load_address x0, pattern_buf
    mov     x1, #PATTERN_BUF_SIZE
    load_address x2, pattern_fmt
    ldr     x8, [x20]
    stp     x23, x8, [sp]
    bl      _snprintf
    sxtw    x1, w0
    load_address x0, pattern_buf
    bl      Lfind
    cbz     x0, Lresolve_missing
    cmn     x0, #1
    b.eq    Lresolve_offsets
    ldr     x9, [x20, #8]
    cmp     x1, x9
    b.ne    Lresolve_length
    ldr     x9, [ctx, #CTX_TENSORS]
    add     x9, x9, #1
    str     x9, [ctx, #CTX_TENSORS]
    ldr     x11, [x20, #16]
    ldr     x10, [x20, #24]
    cbnz    x10, Lresolve_expand
    str     x0, [x22, x11]
    b       Lresolve_next
Lresolve_expand:
    ldr     x12, [ctx, #CTX_F32_NEXT]
    str     x12, [x22, x11]
    mov     x13, #0
Lresolve_expand_loop:
    ldrh    w14, [x0, x13, lsl #1]
    lsl     w14, w14, #16
    str     w14, [x12, x13, lsl #2]
    add     x13, x13, #1
    cmp     x13, x10
    b.lo    Lresolve_expand_loop
    add     x12, x12, x10, lsl #2
    str     x12, [ctx, #CTX_F32_NEXT]
Lresolve_next:
    add     x20, x20, #TABLE_ENTRY
    b       Lresolve_loop
Lresolve_done:
    mov     w0, #0
Lresolve_return:
    add     sp, sp, #32
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
Lresolve_missing:
    load_address x24, msg_missing
    b       Lresolve_error
Lresolve_offsets:
    load_address x24, msg_offsets
    b       Lresolve_error
Lresolve_length:
    load_address x24, msg_length
Lresolve_error:
    ldr     x8, [x20]
    stp     x23, x8, [sp]
    str     x24, [sp, #16]
    mov     w0, #FD_STDERR
    load_address x1, error_tensor_fmt
    bl      _dprintf
    mov     w0, #1
    b       Lresolve_return

    .p2align 4
Lfind:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    sub     sp, sp, #16
    mov     x19, x0
    mov     x20, x1
    load_address x22, _g_ctx
    ldr     x23, [x22, #CTX_FILE]
    ldr     x26, [x22, #CTX_FILE_LEN]
    ldr     x24, [x23]
    add     x25, x23, #8
    mov     x0, x25
    mov     x1, x24
    mov     x2, x19
    mov     x3, x20
    bl      _memmem
    cbz     x0, Lfind_return
    add     x8, x25, x24
    sub     x1, x8, x0
    load_address x2, offsets_key
    mov     x3, #OFFSETS_KEY_LEN
    bl      _memmem
    cbz     x0, Lfind_bad
    add     x0, x0, #OFFSETS_KEY_LEN
    mov     x1, sp
    mov     w2, #DECIMAL
    bl      _strtoull
    mov     x19, x0
    ldr     x8, [sp]
    ldrb    w9, [x8]
    cmp     w9, #','
    b.ne    Lfind_bad
    add     x0, x8, #1
    mov     x1, sp
    mov     w2, #DECIMAL
    bl      _strtoull
    cmp     x0, x19
    b.lo    Lfind_bad
    sub     x9, x26, #8
    sub     x9, x9, x24
    cmp     x0, x9
    b.hi    Lfind_bad
    sub     x1, x0, x19
    add     x0, x25, x24
    add     x0, x0, x19
    b       Lfind_return
Lfind_bad:
    mov     x0, #-1
Lfind_return:
    add     sp, sp, #16
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret
