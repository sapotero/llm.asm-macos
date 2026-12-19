#include "defs.h"

#define ctx x19
#define TABLE_ENTRY 24
#define PATH_BUF_SIZE 1024
#define PATTERN_BUF_SIZE 512
#define PREFIX_BUF_SIZE 64
#define DECIMAL 10
#define OFFSETS_KEY_LEN 16
#define HEADER_LEN_AT 24
#define DATA_ALIGN 64
#define READ_CHUNK 0x40000000
#define VEC_BYTES (DIM * 2)
#define ATT_BYTES (DIM * DIM * 2)
#define MLP_BYTES (MLP_DIM * DIM * 2)

    .globl  _g_ctx
.zerofill __DATA,__bss,_g_ctx,CTX_SIZE,CACHE_LINE_SHIFT
.zerofill __DATA,__bss,path_buf,PATH_BUF_SIZE,4
.zerofill __DATA,__bss,pattern_buf,PATTERN_BUF_SIZE,4
.zerofill __DATA,__bss,prefix_buf,PREFIX_BUF_SIZE,4

    .section __TEXT,__cstring
file_fmt:
    .asciz  "%s/weights.safetensors"
prefix_fmt:
    .asciz  "encoder.blocks.%ld."
dprefix_fmt:
    .asciz  "decoder.blocks.%ld."
pattern_fmt:
    .asciz  "\"%s%s\":{"
offsets_key:
    .asciz  "\"data_offsets\":["
encoder_prefix:
    .asciz  "encoder."
decoder_prefix:
    .asciz  "decoder."
error_fmt:
    .asciz  "error: %s\n"
error_file_fmt:
    .asciz  "error: cannot open or map %s\n"
error_tensor_fmt:
    .asciz  "error: tensor %s%s: %s\n"
msg_memory:
    .asciz  "cannot allocate the weight memory"
msg_count:
    .asciz  "tensor count differs from 586"
msg_missing:
    .asciz  "not found in the file header"
msg_offsets:
    .asciz  "bad data_offsets"
msg_length:
    .asciz  "byte length differs from the expected length"
n_conv1_w:
    .asciz  "conv1.weight"
n_conv1_b:
    .asciz  "conv1.bias"
n_conv2_w:
    .asciz  "conv2.weight"
n_conv2_b:
    .asciz  "conv2.bias"
n_ln_post_w:
    .asciz  "ln_post.weight"
n_ln_post_b:
    .asciz  "ln_post.bias"
n_attn_ln_w:
    .asciz  "attn_ln.weight"
n_attn_ln_b:
    .asciz  "attn_ln.bias"
n_q_w:
    .asciz  "attn.query.weight"
n_q_b:
    .asciz  "attn.query.bias"
n_k_w:
    .asciz  "attn.key.weight"
n_v_w:
    .asciz  "attn.value.weight"
n_v_b:
    .asciz  "attn.value.bias"
n_o_w:
    .asciz  "attn.out.weight"
n_o_b:
    .asciz  "attn.out.bias"
n_mlp_ln_w:
    .asciz  "mlp_ln.weight"
n_mlp_ln_b:
    .asciz  "mlp_ln.bias"
n_mlp1_w:
    .asciz  "mlp1.weight"
n_mlp1_b:
    .asciz  "mlp1.bias"
n_mlp2_w:
    .asciz  "mlp2.weight"
n_mlp2_b:
    .asciz  "mlp2.bias"
n_tok_emb:
    .asciz  "token_embedding.weight"
n_pos_emb:
    .asciz  "positional_embedding"
n_ln_w:
    .asciz  "ln.weight"
n_ln_b:
    .asciz  "ln.bias"
n_x_ln_w:
    .asciz  "cross_attn_ln.weight"
n_x_ln_b:
    .asciz  "cross_attn_ln.bias"
n_x_q_w:
    .asciz  "cross_attn.query.weight"
n_x_q_b:
    .asciz  "cross_attn.query.bias"
n_x_k_w:
    .asciz  "cross_attn.key.weight"
n_x_v_w:
    .asciz  "cross_attn.value.weight"
n_x_v_b:
    .asciz  "cross_attn.value.bias"
n_x_o_w:
    .asciz  "cross_attn.out.weight"
n_x_o_b:
    .asciz  "cross_attn.out.bias"

.macro tensor name, bytes, dest
    .quad   \name, \bytes, \dest
.endm

    .section __DATA,__const
    .p2align 3
global_table:
    tensor  n_conv1_w, DIM * 3 * N_MELS * 2, CTX_CONV1_W
    tensor  n_conv1_b, VEC_BYTES, CTX_CONV1_B
    tensor  n_conv2_w, DIM * 3 * DIM * 2, CTX_CONV2_W
    tensor  n_conv2_b, VEC_BYTES, CTX_CONV2_B
    tensor  n_ln_post_w, VEC_BYTES, CTX_LN_POST_W
    tensor  n_ln_post_b, VEC_BYTES, CTX_LN_POST_B
global_table_end:
decoder_table:
    tensor  n_tok_emb, N_VOCAB * VEC_BYTES, CTX_TOK_EMB
    tensor  n_pos_emb, N_TEXT_CTX * VEC_BYTES, CTX_POS_EMB
    tensor  n_ln_w, VEC_BYTES, CTX_DLN_W
    tensor  n_ln_b, VEC_BYTES, CTX_DLN_B
decoder_table_end:
layer_table:
    tensor  n_attn_ln_w, VEC_BYTES, LR_ATTN_LN_W
    tensor  n_attn_ln_b, VEC_BYTES, LR_ATTN_LN_B
    tensor  n_q_w, ATT_BYTES, LR_Q_W
    tensor  n_q_b, VEC_BYTES, LR_Q_B
    tensor  n_k_w, ATT_BYTES, LR_K_W
    tensor  n_v_w, ATT_BYTES, LR_V_W
    tensor  n_v_b, VEC_BYTES, LR_V_B
    tensor  n_o_w, ATT_BYTES, LR_O_W
    tensor  n_o_b, VEC_BYTES, LR_O_B
    tensor  n_mlp_ln_w, VEC_BYTES, LR_MLP_LN_W
    tensor  n_mlp_ln_b, VEC_BYTES, LR_MLP_LN_B
    tensor  n_mlp1_w, MLP_BYTES, LR_MLP1_W
    tensor  n_mlp1_b, MLP_DIM * 2, LR_MLP1_B
    tensor  n_mlp2_w, MLP_BYTES, LR_MLP2_W
    tensor  n_mlp2_b, VEC_BYTES, LR_MLP2_B
layer_table_end:
    tensor  n_x_ln_w, VEC_BYTES, XR_LN_W
    tensor  n_x_ln_b, VEC_BYTES, XR_LN_B
    tensor  n_x_q_w, ATT_BYTES, XR_Q_W
    tensor  n_x_q_b, VEC_BYTES, XR_Q_B
    tensor  n_x_k_w, ATT_BYTES, XR_K_W
    tensor  n_x_v_w, ATT_BYTES, XR_V_W
    tensor  n_x_v_b, VEC_BYTES, XR_V_B
    tensor  n_x_o_w, ATT_BYTES, XR_O_W
    tensor  n_x_o_b, VEC_BYTES, XR_O_B
cross_table_end:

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

    add     x24, x27, x26
    add     x24, x24, #(DATA_ALIGN - 1)
    and     x24, x24, #-DATA_ALIGN
    mov     x0, #0
    mov     x1, x24
    mov     w2, #SYS_PROT_READ_WRITE
    mov     w3, #SYS_MAP_ANON_PRIVATE
    mov     w4, #-1
    mov     x5, #0
    bl      _mmap
    cmn     x0, #1
    b.eq    Lload_error_memory
    stp     x0, x24, [ctx, #CTX_ARENA]
    add     x28, x0, x27
    str     x28, [ctx, #CTX_FILE]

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

    resolve global_table, global_table_end, ctx, encoder_prefix

    mov     x23, #0
    add     x25, ctx, #CTX_LAYERS
Lload_layer_loop:
    load_address x0, prefix_buf
    mov     x1, #PREFIX_BUF_SIZE
    load_address x2, prefix_fmt
    str     x23, [sp]
    bl      _snprintf
    resolve layer_table, layer_table_end, x25, prefix_buf
    add     x25, x25, #LR_SIZE
    add     x23, x23, #1
    cmp     x23, #N_LAYERS
    b.lo    Lload_layer_loop

    resolve decoder_table, decoder_table_end, ctx, decoder_prefix
    mov     x23, #0
    mov     x25, #CTX_DLAYERS
    add     x25, ctx, x25
Lload_dlayer_loop:
    load_address x0, prefix_buf
    mov     x1, #PREFIX_BUF_SIZE
    load_address x2, dprefix_fmt
    str     x23, [sp]
    bl      _snprintf
    resolve layer_table, cross_table_end, x25, prefix_buf
    add     x25, x25, #DR_SIZE
    add     x23, x23, #1
    cmp     x23, #DEC_LAYERS
    b.lo    Lload_dlayer_loop

    ldr     x8, [ctx, #CTX_TENSORS]
    cmp     x8, #N_TENSORS
    b.ne    Lload_error_count
    bl      _model_gpu_init
    cbnz    w0, Lload_return
    bl      _model_dec_init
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
    str     x0, [x22, x11]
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
