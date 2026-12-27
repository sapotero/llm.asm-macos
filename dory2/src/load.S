#include "defs.h"

#define ctx x19
#define PATH_BUF_SIZE 1024
#define TOUCH_SHIFT 14
#define TOUCH_CHUNK 64
#define TE_NAME 0
#define TE_SLOT 8
#define TE_TYPE 16
#define TE_COUNT 24
#define TE_HF 32
#define TE_SIZE 40
#define KEY_BUF_SIZE 256
#define PREFIX_BUF_SIZE 32
#define DTYPE_KEY_LEN 9
#define OFFSETS_KEY_LEN 16
#define DT_BF16 0x4642
#define DT_U8 0x3855
#define DT_F8 0x3846
#define DT_F32 0x3346
#define E4M3_ONE_BITS 0x3C000000
#define E4M3_SUBNORMAL_BITS 0x3B000000
#define FIND_KEY_LEN 48
#define FIND_DTYPE 56
#define FIND_END 64
#define DECIMAL 10
#define BLK_TAG 0x2e6b6c62
#define BLK_TAG_LEN 4
#define ALIGN_KEY_LEN 17
#define GGUF_U32 4
#define CH_STAR 42
#define CH_DOT 46
#define CH_ZERO 48
#define CH_M 77
#define FREQ_STEP_BITS 0xBD135D8E
#define COND_SHIFT 10
#define LOCAL_TENSORS 16
#define LOCAL_INFOS 24
#define LOCALS 48

#if COND_DIM * 4 != 1 << COND_SHIFT
#error "COND_SHIFT does not match COND_DIM"
#endif

    .globl  _g_ctx
    .globl  _g_loops
.zerofill __DATA,__bss,_g_ctx,CTX_SIZE,CACHE_LINE_SHIFT
.zerofill __DATA,__bss,_g_loops,8,3
.zerofill __DATA,__bss,path_buf,PATH_BUF_SIZE,4
.zerofill __DATA,__bss,cond,MAX_LOOPS * COND_DIM * 4,4
.zerofill __DATA,__bss,scratch,3 * COND_DIM * 4,4
.zerofill __DATA,__bss,shard_path,PATH_BUF_SIZE,4
.zerofill __DATA,__bss,key_buf,KEY_BUF_SIZE,4
.zerofill __DATA,__bss,prefix_buf,PREFIX_BUF_SIZE,4
.zerofill __DATA,__bss,lut8,256 * 4,4

    .section __TEXT,__cstring
path_fmt:
    .ascii  "%s/"
    .asciz  WEIGHTS_FILE
error_fmt:
    .asciz  "error: %s\n"
error_file_fmt:
    .asciz  "error: cannot open or map %s, run scripts/download.sh\n"
error_format_fmt:
    .asciz  "error: %s is not a complete Dory2.0-4B weight set this build reads\n"
error_tensor_fmt:
    .asciz  "error: tensor %s%s has a dtype, size or alignment this build does not read\n"
shard_fmt:
    .ascii  "%s/"
    .asciz  SHARD_FILE
prefix_fmt:
    .asciz  "model.layers.%ld."
key_fmt:
    .asciz  "\"%s%s%s\":{"
dtype_key:
    .asciz  "\"dtype\":\""
offsets_key:
    .asciz  "\"data_offsets\":["
suffix_scale:
    .asciz  "_scale"
suffix_scale2:
    .asciz  "_scale_2"
empty_str:
    .asciz  ""
msg_args:
    .asciz  "context length or thread count out of range"
msg_loops:
    .asciz  "loop count out of range, --loops and LOOPS take 1 to 4"
msg_memory:
    .asciz  "cannot allocate the work memory"
env_loops:
    .asciz  "LOOPS"
key_alignment:
    .asciz  "general.alignment"

    .section __TEXT,__const
    .p2align 2
hundred:
    .float  100.0
twenty:
    .float  20.0
lut4:
    .float  0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
kv_sizes:
    .byte   1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
pattern:
    .ascii  LAYER_PATTERN

.macro tensor name, hf, slot, type, count
    .section __TEXT,__cstring
8:
    .asciz  "\name"
9:
    .asciz  "\hf"
    .section __DATA,__const
    .quad   8b, \slot, \type, \count, 9b
.endm

.macro linear name, hf, slot, in, out
    tensor  \name\().weight, \hf\().weight, \slot, GGUF_BF16, (\in)*(\out)
    tensor  \name\().bias, \hf\().bias, (\slot)+8, GGUF_F32, \out
.endm

.macro shared
    tensor  attn_norm.weight, norm.weight, LR_NORM, GGUF_F32, DIM
    linear  loop_gamma, loop_conditioning.gamma_head, LR_GAMMA, COND_DIM, DIM
    linear  loop_beta, loop_conditioning.beta_head, LR_BETA, COND_DIM, DIM
    linear  loop_gate, loop_conditioning.gate_head, LR_GATE, COND_DIM, DIM
    linear  loop_adapter_gate, loop_conditioning.adapter_gate, LR_ADAPTER_GATE, COND_DIM, COND_DIM
    tensor  loop_adapter_down.weight, loop_conditioning.down_proj.weight, LR_ADAPTER_DOWN, GGUF_BF16, DIM*COND_DIM
    tensor  loop_adapter_up.weight, loop_conditioning.up_proj.weight, LR_ADAPTER_UP, GGUF_BF16, COND_DIM*DIM
    .quad   0
.endm

    .section __DATA,__const
    .p2align 3
global_table:
    tensor  token_embd.weight, model.embed_tokens.weight, CTX_EMB, GGUF_BF16, VOCAB*DIM
    tensor  output.weight, lm_head.weight, CTX_HEAD, GGUF_BF16, VOCAB*DIM
    tensor  output_norm.weight, model.norm_f.weight, CTX_NORM, GGUF_F32, DIM
    linear  loop_cond_up, model.loop_conditioner.mlp.0, CTX_COND_UP, 2*COND_DIM, COND_DIM
    linear  loop_cond_down, model.loop_conditioner.mlp.2, CTX_COND_DOWN, COND_DIM, COND_DIM
    linear  loop_entry_gamma, model.loop_seam.entry_gamma, CTX_ENTRY_GAMMA, COND_DIM, DIM
    linear  loop_entry_beta, model.loop_seam.entry_beta, CTX_ENTRY_BETA, COND_DIM, DIM
    linear  loop_exit_gate, model.loop_seam.exit_gate, CTX_EXIT_GATE, COND_DIM, DIM
    linear  loop_input_mix, model.loop_seam.input_mix, CTX_INPUT_MIX, COND_DIM, DIM
    linear  state_update, model.state_update.proj, CTX_UPDATE, DIM, DIM
    tensor  loop_entry_norm.weight, model.loop_seam.entry_norm.weight, CTX_ENTRY_NORM, GGUF_F32, DIM
    tensor  state_alpha.weight, model.state_update.base_alpha_raw, CTX_ALPHA, GGUF_F32, DIM
    .quad   0
mlp_table:
    tensor  ffn_up.weight, mixer.up_proj.weight, LR_UP, GGUF_BF16, DIM*MLP_DIM
    tensor  ffn_down.weight, mixer.down_proj.weight, LR_DOWN, GGUF_BF16, MLP_DIM*DIM
    shared
attn_table:
    tensor  attn_q.weight, mixer.q_proj.weight, LR_Q, GGUF_BF16, DIM*N_HEADS*HEAD_DIM
    tensor  attn_k.weight, mixer.k_proj.weight, LR_K, GGUF_BF16, DIM*KV_DIM
    tensor  attn_v.weight, mixer.v_proj.weight, LR_V, GGUF_BF16, DIM*KV_DIM
    tensor  attn_output.weight, mixer.o_proj.weight, LR_O, GGUF_BF16, N_HEADS*HEAD_DIM*DIM
    shared
gdp_table:
    tensor  attn_q.weight, mixer.q_proj.weight, LR_Q, GGUF_BF16, DIM*GDP_KEYS
    tensor  attn_k.weight, mixer.k_proj.weight, LR_K, GGUF_BF16, DIM*GDP_STEPS*GDP_KEYS
    tensor  attn_v.weight, mixer.v_proj.weight, LR_V, GGUF_BF16, DIM*GDP_STEPS*DIM
    tensor  attn_gate.weight, mixer.z_proj.weight, LR_Z, GGUF_BF16, DIM*DIM
    tensor  ssm_alpha.weight, mixer.a_proj.weight, LR_A, GGUF_BF16, DIM*GDP_HEADS
    tensor  ssm_beta.weight, mixer.b_proj.weight, LR_B, GGUF_BF16, DIM*GDP_STEPS*GDP_HEADS
    tensor  ssm_a, mixer.A_log, LR_DECAY, GGUF_F32, GDP_HEADS
    tensor  ssm_dt.bias, mixer.dt_bias, LR_DT, GGUF_F32, GDP_HEADS
    tensor  ssm_conv1d.weight, mixer.conv1d.weight, LR_CONV, GGUF_F32, CONV_TAPS*GDP_MIX
    tensor  ssm_norm.weight, mixer.norm.weight, LR_GROUP_NORM, GGUF_F32, DIM
    tensor  ssm_out.weight, mixer.out_proj.weight, LR_O, GGUF_BF16, DIM*DIM
    shared

.macro mov32 reg, val
    movz    \reg, #((\val) & 0xffff)
    movk    \reg, #(((\val) >> 16) & 0xffff), lsl #16
.endm

.macro slot offset, size
    str     x24, [ctx, #\offset]
    mov32   x8, \size
    add     x24, x24, x8
.endm

.macro rd64 reg
    add     x9, x25, #8
    cmp     x9, x26
    b.hi    Lload_error_format
    ldr     \reg, [x25]
    mov     x25, x9
.endm

.macro rd32 reg
    add     x9, x25, #4
    cmp     x9, x26
    b.hi    Lload_error_format
    ldr     \reg, [x25]
    mov     x25, x9
.endm

.macro skipn reg
    sub     x9, x26, x25
    cmp     \reg, x9
    b.hi    Lload_error_format
    add     x25, x25, \reg
.endm

    .text

    .globl  _model_load
    .p2align 4
_model_load:
    stp     x29, x30, [sp, #-144]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    stp     d8, d9, [sp, #96]
    stp     d10, d11, [sp, #112]
    sub     sp, sp, #LOCALS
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

    load_address x8, _g_loops
    ldr     x23, [x8]
    cbnz    x23, Lload_loops
    load_address x0, env_loops
    bl      _getenv
    mov     x23, #DEFAULT_LOOPS
    cbz     x0, Lload_loops
    bl      _atoi
    sxtw    x23, w0
Lload_loops:
    sub     x8, x23, #1
    cmp     x8, #MAX_LOOPS
    b.hs    Lload_error_loops
    str     x23, [ctx, #CTX_LOOPS]
    mov     x8, #N_REC
    mul     x8, x8, x23
    add     x8, x8, #(N_IN + N_OUT)
    str     x8, [ctx, #CTX_VLAYERS]

    load_address x0, path_buf
    mov     x1, #PATH_BUF_SIZE
    load_address x2, path_fmt
    str     x20, [sp]
    bl      _snprintf
    load_address x0, path_buf
    mov     w1, #SYS_O_RDONLY
    bl      _open
    tbnz    w0, #31, Lload_shards
    mov     w25, w0
    mov     x1, #0
    mov     w2, #SYS_SEEK_END
    bl      _lseek
    mov     x26, x0
    mov     x0, #0
    mov     x1, x26
    mov     w2, #SYS_PROT_READ
    mov     w3, #SYS_MAP_SHARED
    mov     w4, w25
    mov     x5, #0
    bl      _mmap
    mov     x27, x0
    mov     w0, w25
    bl      _close
    cmn     x27, #1
    b.eq    Lload_error_file
    str     x27, [ctx, #CTX_FILE]
    str     x26, [ctx, #CTX_FILE_SIZE]
    mov     x8, #1
    str     x8, [ctx, #CTX_FILES]

    mov     x25, x27
    add     x26, x27, x26
    rd32    w8
    mov32   w9, GGUF_MAGIC
    cmp     w8, w9
    b.ne    Lload_error_format
    rd32    w8
    cmp     w8, #GGUF_VERSION
    b.ne    Lload_error_format
    rd64    x23
    rd64    x22
    str     x23, [sp, #LOCAL_TENSORS]
    mov     x28, #GGUF_ALIGN
Lload_kv:
    cbz     x22, Lload_kv_done
    rd64    x10
    mov     x11, x25
    skipn   x10
    rd32    w12
    cmp     x10, #ALIGN_KEY_LEN
    ccmp    w12, #GGUF_U32, #0, eq
    b.ne    Lload_kv_skip
    mov     x0, x11
    mov     x1, x10
    load_address x2, key_alignment
    bl      Lname_eq
    cbz     w0, Lload_kv_skip
    add     x9, x25, #4
    cmp     x9, x26
    b.hi    Lload_error_format
    ldr     w28, [x25]
    cbz     x28, Lload_error_format
Lload_kv_skip:
    bl      Lskip_value
    sub     x22, x22, #1
    b       Lload_kv
Lload_kv_done:
    str     x25, [sp, #LOCAL_INFOS]
    mov     x24, #0

Lload_pass:
    ldr     x23, [sp, #LOCAL_TENSORS]
    ldr     x25, [sp, #LOCAL_INFOS]
Lload_info:
    cbz     x23, Lload_infos_done
    rd64    x10
    mov     x11, x25
    skipn   x10
    rd32    w12
    cmp     w12, #GGUF_MAX_DIMS
    b.hi    Lload_error_format
    mov     x13, #1
Lload_dim:
    cbz     w12, Lload_dims_done
    rd64    x14
    umulh   x9, x13, x14
    cbnz    x9, Lload_error_format
    mul     x13, x13, x14
    sub     w12, w12, #1
    b       Lload_dim
Lload_dims_done:
    rd32    w14
    rd64    x15
    cbz     x24, Lload_info_next
    load_address x6, global_table
    mov     x7, ctx
    cmp     x10, #BLK_TAG_LEN
    b.ls    Lload_find
    ldr     w0, [x11]
    mov32   w1, BLK_TAG
    cmp     w0, w1
    b.ne    Lload_find
    mov     x1, #BLK_TAG_LEN
    mov     x2, #0
Lload_digit:
    cmp     x1, x10
    b.hs    Lload_error_format
    ldrb    w0, [x11, x1]
    add     x1, x1, #1
    sub     w3, w0, #CH_ZERO
    cmp     w3, #9
    b.hi    Lload_digits_done
    mov     x4, #10
    madd    x2, x2, x4, x3
    cmp     x2, #N_LAYERS
    b.hs    Lload_error_format
    b       Lload_digit
Lload_digits_done:
    cmp     w0, #CH_DOT
    b.ne    Lload_error_format
    cmp     x1, #(BLK_TAG_LEN + 1)
    b.eq    Lload_error_format
    add     x11, x11, x1
    sub     x10, x10, x1
    bl      Lkind_table
    mov     x7, #LR_SIZE
    madd    x7, x2, x7, ctx
    add     x7, x7, #CTX_LAYERS
Lload_find:
    ldr     x2, [x6, #TE_NAME]
    cbz     x2, Lload_error_format
    mov     x0, x11
    mov     x1, x10
    bl      Lname_eq
    cbnz    w0, Lload_found
    add     x6, x6, #TE_SIZE
    b       Lload_find
Lload_found:
    ldp     x2, x3, [x6, #TE_SLOT]
    ldr     x4, [x6, #TE_COUNT]
    cmp     x14, x3
    b.ne    Lload_error_format
    cmp     x13, x4
    b.ne    Lload_error_format
    lsl     x4, x4, #1
    cmp     x3, #GGUF_BF16
    b.eq    Lload_bytes
    lsl     x4, x4, #1
Lload_bytes:
    sub     x5, x26, x24
    cmp     x15, x5
    b.hi    Lload_error_format
    sub     x5, x5, x15
    cmp     x4, x5
    b.hi    Lload_error_format
    add     x5, x24, x15
    str     x5, [x7, x2]
Lload_info_next:
    sub     x23, x23, #1
    b       Lload_info
Lload_infos_done:
    cbnz    x24, Lload_verify
    sub     x8, x25, x27
    add     x8, x8, x28
    sub     x8, x8, #1
    udiv    x8, x8, x28
    mul     x8, x8, x28
    add     x24, x27, x8
    cmp     x24, x26
    b.hs    Lload_error_format
    b       Lload_pass

Lload_shards:
    mov     x0, x20
    bl      Lshards
    cmp     w0, #1
    b.eq    Lload_return
    b.hi    Lload_error_file
    load_address x0, path_buf
    mov     x1, x20
    mov     x2, #PATH_BUF_SIZE
    bl      _strlcpy

Lload_verify:
    load_address x6, global_table
    mov     x7, ctx
    mov     x5, #0
    bl      Lrequire
    cbnz    w0, Lload_error_format
    mov     x23, #0
Lload_verify_layer:
    mov     x2, x23
    bl      Lkind_table
    mov     x7, #LR_SIZE
    madd    x7, x23, x7, ctx
    add     x7, x7, #CTX_LAYERS
    cmp     x23, #N_IN
    cset    x5, lo
    bl      Lrequire
    cbnz    w0, Lload_error_format
    add     x23, x23, #1
    cmp     x23, #N_LAYERS
    b.lo    Lload_verify_layer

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

    ldr     x8, [ctx, #CTX_IDENTITY]
    mov     x9, #GPU_MAX_BLOCK
    fmov    v0.4s, #1.0
Lload_identity:
    mov     x10, #(HEAD_DIM / 8)
Lload_identity_cos:
    str     q0, [x8], #16
    subs    x10, x10, #1
    b.ne    Lload_identity_cos
    add     x8, x8, #(HEAD_DIM / 2 * 4)
    subs    x9, x9, #1
    b.ne    Lload_identity

    mov     x22, #0
Lcond:
    ldr     x8, [ctx, #CTX_LOOPS]
    add     x9, x22, #1
    scvtf   s8, x9
    scvtf   s9, x8
    fdiv    s8, s8, s9
    mov     x9, #MAX_LOOPS
    scvtf   s10, x9
    fdiv    s9, s9, s10
    load_address x25, scratch
    mov     x26, #0
Lcond_value:
    load_address x8, hundred
    ldr     s10, [x8]
    fmul    s10, s10, s8
    mov     x27, #0
Lcond_freq:
    scvtf   s0, x27
    mov32   w8, FREQ_STEP_BITS
    fmov    s1, w8
    fmul    s0, s0, s1
    bl      _expf
    fmul    s11, s10, s0
    fmov    s0, s11
    bl      _cosf
    str     s0, [x25, x27, lsl #2]
    fmov    s0, s11
    bl      _sinf
    add     x8, x25, #(COND_DIM / 2 * 4)
    str     s0, [x8, x27, lsl #2]
    add     x27, x27, #1
    cmp     x27, #(COND_DIM / 2)
    b.lo    Lcond_freq
    add     x25, x25, #(COND_DIM * 4)
    fmov    s8, s9
    add     x26, x26, #1
    cmp     x26, #2
    b.lo    Lcond_value
    add     x0, ctx, #CTX_COND_UP
    load_address x1, scratch
    mov     x2, x25
    mov     x3, #COND_DIM
    mov     x4, #(2 * COND_DIM)
    bl      Llinear
    mov     x26, #COND_DIM
Lcond_silu:
    ldr     s8, [x25]
    fneg    s0, s8
    bl      _expf
    fmov    s1, #1.0
    fadd    s0, s0, s1
    fdiv    s0, s8, s0
    str     s0, [x25], #4
    subs    x26, x26, #1
    b.ne    Lcond_silu
    add     x0, ctx, #CTX_COND_DOWN
    sub     x1, x25, #(COND_DIM * 4)
    load_address x2, cond
    add     x2, x2, x22, lsl #COND_SHIFT
    mov     x3, #COND_DIM
    mov     x4, #COND_DIM
    bl      Llinear
    add     x22, x22, #1
    ldr     x8, [ctx, #CTX_LOOPS]
    cmp     x22, x8
    b.lo    Lcond

    mov32   x8, CTX_VL
    add     x23, ctx, x8
    mov     x24, #0
    ldr     x25, [ctx, #CTX_CONSTS]
    ldr     x26, [ctx, #CTX_K_SLIDE]
    mov32   x8, STATE_LAYERS
    add     x26, x26, x8
    mov     x27, #0
Lvl:
    mov     x20, x24
    mov     x22, #-1
    mov     x13, #GB_HIN
    stp     xzr, xzr, [x23, #VR_ENTER]
    subs    x8, x24, #N_IN
    b.lo    Lvl_known
    ldr     x9, [ctx, #CTX_LOOPS]
    mov     x10, #N_REC
    mul     x11, x9, x10
    sub     x22, x9, #1
    sub     x20, x24, x11
    add     x20, x20, #N_REC
    mov     x13, #GB_ST
    cmp     x8, x11
    b.hs    Lvl_known
    udiv    x22, x8, x10
    msub    x12, x22, x10, x8
    add     x20, x12, #N_IN
    mov     x13, #GB_H
    mov     x14, #SM_SIZE
    madd    x14, x22, x14, ctx
    add     x14, x14, #CTX_SEAMS
    cbnz    x12, Lvl_exit
    str     x14, [x23, #VR_ENTER]
Lvl_exit:
    cmp     x12, #(N_REC - 1)
    b.ne    Lvl_known
    str     x14, [x23, #VR_EXIT]
Lvl_known:
    str     x13, [x23, #VR_RES]
    mov     x8, #LR_SIZE
    madd    x28, x20, x8, ctx
    add     x28, x28, #CTX_LAYERS
    str     x28, [x23, #VR_LR]
    load_address x8, pattern
    ldrb    w8, [x8, x20]
    str     x8, [x23, #VR_KIND]
    cmp     w8, #CH_STAR
    b.eq    Lvl_attn
    cmp     w8, #CH_M
    b.ne    Lvl_cond
    mov32   x10, GDP_STATE
    add     x11, x26, x10
    stp     x26, x11, [x23, #VR_STATE]
    mov32   x10, VSTATE
    add     x26, x26, x10
    ldr     x9, [ctx, #CTX_K_SLIDE]
    mov32   x10, 2 * SLIDE_REGION
    add     x9, x9, x10
    cmp     x26, x9
    b.hi    Lload_error_format
    b       Lvl_cond
Lvl_attn:
    ldr     x9, [ctx, #CTX_KV_STRIDE]
    mov     x10, #N_KV_HEADS
    mul     x9, x9, x10
    mul     x9, x9, x27
    add     x27, x27, #1
    ldp     x10, x11, [ctx, #CTX_K_CACHE]
    add     x10, x10, x9
    add     x11, x11, x9
    stp     x10, x11, [x23, #VR_STATE]
Lvl_cond:
    tbnz    x22, #63, Lvl_plain
    load_address x21, cond
    add     x21, x21, x22, lsl #COND_SHIFT
    mov32   x8, DIM * 4
    add     x9, x25, x8
    stp     x25, x9, [x23, #VR_SCALE]
    add     x9, x9, x8
    add     x10, x9, x8
    stp     x9, x10, [x23, #VR_GATE]
    add     x0, x28, #LR_GAMMA
    mov     x1, x21
    mov     x2, x25
    mov     x3, #DIM
    mov     x4, #COND_DIM
    bl      Llinear
    mov     x0, x25
    ldr     x1, [x28, #LR_NORM]
    mov     x2, #DIM
    bl      Lone_plus
    add     x0, x28, #LR_BETA
    mov     x1, x21
    ldr     x2, [x23, #VR_BIAS]
    mov     x3, #DIM
    mov     x4, #COND_DIM
    bl      Llinear
    add     x0, x28, #LR_GATE
    mov     x1, x21
    ldr     x2, [x23, #VR_GATE]
    mov     x3, #DIM
    mov     x4, #COND_DIM
    bl      Llinear
    ldr     x0, [x23, #VR_GATE]
    mov     x1, #0
    mov     x2, #DIM
    bl      Lone_plus
    add     x0, x28, #LR_ADAPTER_GATE
    mov     x1, x21
    ldr     x2, [x23, #VR_ADAPTER]
    mov     x3, #COND_DIM
    mov     x4, #COND_DIM
    bl      Llinear
    mov32   x8, VC_BYTES
    add     x25, x25, x8
    b       Lvl_next
Lvl_plain:
    ldr     x8, [x28, #LR_NORM]
    ldr     x9, [ctx, #CTX_ZEROS]
    stp     x8, x9, [x23, #VR_SCALE]
    stp     xzr, xzr, [x23, #VR_GATE]
Lvl_next:
    add     x23, x23, #VR_SIZE
    add     x24, x24, #1
    ldr     x8, [ctx, #CTX_VLAYERS]
    cmp     x24, x8
    b.lo    Lvl

    mov     x22, #0
    add     x23, ctx, #CTX_SEAMS
Lseam:
    load_address x21, cond
    add     x21, x21, x22, lsl #COND_SHIFT
    mov32   x8, DIM * 4
    add     x9, x25, x8
    stp     x25, x9, [x23, #SM_ENTRY_SCALE]
    add     x9, x9, x8
    add     x10, x9, x8
    stp     x9, x10, [x23, #SM_INPUT_MIX]
    cmp     x22, #0
    mov     x8, #GB_HIN
    mov     x9, #GB_ST
    csel    x8, x8, x9, eq
    str     x8, [x23, #SM_FROM]
    add     x0, ctx, #CTX_ENTRY_GAMMA
    mov     x1, x21
    mov     x2, x25
    mov     x3, #DIM
    mov     x4, #COND_DIM
    bl      Llinear
    mov     x0, x25
    ldr     x1, [ctx, #CTX_ENTRY_NORM]
    mov     x2, #DIM
    bl      Lone_plus
    add     x0, ctx, #CTX_ENTRY_BETA
    mov     x1, x21
    ldr     x2, [x23, #SM_ENTRY_BIAS]
    mov     x3, #DIM
    mov     x4, #COND_DIM
    bl      Llinear
    add     x0, ctx, #CTX_INPUT_MIX
    mov     x1, x21
    ldr     x2, [x23, #SM_INPUT_MIX]
    mov     x3, #DIM
    mov     x4, #COND_DIM
    bl      Llinear
    add     x0, ctx, #CTX_EXIT_GATE
    mov     x1, x21
    ldr     x2, [x23, #SM_EXIT_SCALE]
    mov     x3, #DIM
    mov     x4, #COND_DIM
    bl      Llinear
    ldr     x0, [x23, #SM_EXIT_SCALE]
    ldr     x1, [ctx, #CTX_ALPHA]
    cmp     x22, #0
    cset    x8, eq
    scvtf   s0, x8
    bl      Lexit_scale
    mov32   x8, SM_BYTES
    add     x25, x25, x8
    add     x23, x23, #SM_SIZE
    add     x22, x22, #1
    ldr     x8, [ctx, #CTX_LOOPS]
    cmp     x22, x8
    b.lo    Lseam
    mov     w0, #0
Lload_return:
    add     sp, sp, #LOCALS
    ldp     d10, d11, [sp, #112]
    ldp     d8, d9, [sp, #96]
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #144
    ret

Lload_error_file:
    load_address x1, error_file_fmt
    b       Lload_error_path
Lload_error_format:
    load_address x1, error_format_fmt
Lload_error_path:
    load_address x8, path_buf
    b       Lload_error_print
Lload_error_args:
    load_address x8, msg_args
    b       Lload_error_message
Lload_error_loops:
    load_address x8, msg_loops
    b       Lload_error_message
Lload_error_memory:
    load_address x8, msg_memory
Lload_error_message:
    load_address x1, error_fmt
Lload_error_print:
    str     x8, [sp]
    mov     w0, #FD_STDERR
    bl      _dprintf
    mov     w0, #1
    b       Lload_return

    .p2align 4
Lname_eq:
    mov     x3, #0
Lname_byte:
    ldrb    w4, [x2, x3]
    cmp     x3, x1
    b.eq    Lname_end
    ldrb    w5, [x0, x3]
    cmp     w4, w5
    b.ne    Lname_differ
    add     x3, x3, #1
    b       Lname_byte
Lname_end:
    cmp     w4, #0
    cset    w0, eq
    ret
Lname_differ:
    mov     w0, #0
    ret

    .p2align 4
Lskip_value:
    cmp     w12, #GGUF_STRING
    b.eq    Lskip_string
    cmp     w12, #GGUF_ARRAY
    b.eq    Lskip_array
    cmp     w12, #GGUF_MAX_TYPE
    b.hi    Lload_error_format
    load_address x13, kv_sizes
    ldrb    w13, [x13, w12, uxtw]
    skipn   x13
    ret
Lskip_string:
    rd64    x13
    skipn   x13
    ret
Lskip_array:
    rd32    w12
    rd64    x14
    cmp     w12, #GGUF_STRING
    b.eq    Lskip_strings
    cmp     w12, #GGUF_MAX_TYPE
    b.hi    Lload_error_format
    load_address x13, kv_sizes
    ldrb    w13, [x13, w12, uxtw]
    cbz     x13, Lload_error_format
    umulh   x15, x14, x13
    cbnz    x15, Lload_error_format
    mul     x13, x14, x13
    skipn   x13
    ret
Lskip_strings:
    cbz     x14, Lskip_done
    rd64    x13
    skipn   x13
    sub     x14, x14, #1
    b       Lskip_strings
Lskip_done:
    ret

    .p2align 4
Lkind_table:
    load_address x0, pattern
    ldrb    w0, [x0, x2]
    load_address x6, gdp_table
    cmp     w0, #CH_M
    b.eq    Lkind_ret
    load_address x6, attn_table
    cmp     w0, #CH_STAR
    b.eq    Lkind_ret
    load_address x6, mlp_table
Lkind_ret:
    ret

    .p2align 4
Lrequire:
    ldr     x2, [x6, #TE_NAME]
    cbz     x2, Lrequire_ok
    ldr     x3, [x6, #TE_SLOT]
    ldr     x4, [x7, x3]
    add     x6, x6, #TE_SIZE
    cbnz    x4, Lrequire
    cbz     x5, Lrequire_missing
    sub     x3, x3, #LR_GAMMA
    cmp     x3, #(LR_ADAPTER_UP - LR_GAMMA)
    b.ls    Lrequire
Lrequire_missing:
    mov     w0, #1
    ret
Lrequire_ok:
    mov     w0, #0
    ret

    .p2align 4
Lload_layout:
    slot    CTX_ZEROS, DIM * 4
    slot    CTX_IDENTITY, GPU_MAX_BLOCK * HEAD_DIM * 4
    slot    CTX_CONSTS, CONST_BYTES
    slot    CTX_LOGITS, VOCAB * 4
    slot    CTX_K_SLIDE, SLIDE_REGION
    slot    CTX_V_SLIDE, SLIDE_REGION
    mov     x9, #(HEAD_DIM * 2)
    mul     x9, x21, x9
    str     x9, [ctx, #CTX_KV_STRIDE]
    load_address x8, pattern
    ldr     x11, [ctx, #CTX_LOOPS]
    mov     x12, #0
    mov     x10, #0
Llayout_count:
    ldrb    w13, [x8, x12]
    cmp     w13, #CH_STAR
    b.ne    Llayout_next
    sub     x13, x12, #N_IN
    cmp     x13, #N_REC
    csinc   x13, x11, xzr, lo
    add     x10, x10, x13
Llayout_next:
    add     x12, x12, #1
    cmp     x12, #N_LAYERS
    b.lo    Llayout_count
    mov     x8, #N_KV_HEADS
    mul     x9, x9, x8
    mul     x9, x9, x10
    str     x24, [ctx, #CTX_K_CACHE]
    add     x24, x24, x9
    str     x24, [ctx, #CTX_V_CACHE]
    add     x24, x24, x9
    ret

    .p2align 4
Llinear:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    ldr     x19, [x0, #8]
    mov     x20, x2
    mov     x21, x3
    ldr     x0, [x0]
    tst     x0, #QW_TAG
    b.ne    Llinear_quant
    bl      _dot_bf16_rows
Llinear_bias:
    ldr     s0, [x20]
    ldr     s1, [x19], #4
    fadd    s0, s0, s1
    str     s0, [x20], #4
    subs    x21, x21, #1
    b.ne    Llinear_bias
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
Llinear_quant:
    bl      Lqrows
    b       Llinear_bias

    .p2align 4
Lqrows:
    and     x5, x0, #QW_TAG
    bic     x0, x0, #QW_TAG
    ldp     x6, x7, [x0, #QW_W]
    ldr     s4, [x0, #QW_SCALE2]
    load_address x8, lut8
    load_address x9, lut4
Lqrows_row:
    movi    d0, #0
    mov     x10, #0
Lqrows_block:
    movi    d2, #0
    ldrb    w11, [x7], #1
    cmp     x5, #QW_FP8
    b.ne    Lqrows_fp4
    lsl     w11, w11, #23
    fmov    s1, w11
    mov     x12, #32
Lqrows_byte:
    ldrb    w13, [x6], #1
    ldr     s3, [x8, x13, lsl #2]
    ldr     s5, [x1, x10, lsl #2]
    fmadd   s2, s3, s5, s2
    add     x10, x10, #1
    subs    x12, x12, #1
    b.ne    Lqrows_byte
    b       Lqrows_scaled
Lqrows_fp4:
    ldr     s1, [x8, x11, lsl #2]
    fmul    s1, s1, s4
    mov     x12, #8
Lqrows_pair:
    ldrb    w13, [x6], #1
    and     w14, w13, #15
    lsr     w13, w13, #4
    ldr     s3, [x9, x14, lsl #2]
    ldr     s5, [x1, x10, lsl #2]
    fmadd   s2, s3, s5, s2
    add     x10, x10, #1
    ldr     s3, [x9, x13, lsl #2]
    ldr     s5, [x1, x10, lsl #2]
    fmadd   s2, s3, s5, s2
    add     x10, x10, #1
    subs    x12, x12, #1
    b.ne    Lqrows_pair
Lqrows_scaled:
    fmadd   s0, s2, s1, s0
    cmp     x10, x4
    b.lo    Lqrows_block
    str     s0, [x2], #4
    subs    x3, x3, #1
    b.ne    Lqrows_row
    ret

    .p2align 4
Lshards:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x20, x21, [sp, #16]
    stp     x22, x23, [sp, #32]
    stp     x24, x25, [sp, #48]
    stp     x27, x28, [sp, #64]
    sub     sp, sp, #16
    mov     x20, x0
    mov     x21, #0
Lshards_map:
    load_address x0, shard_path
    mov     x1, #PATH_BUF_SIZE
    load_address x2, shard_fmt
    add     x8, x21, #1
    stp     x20, x8, [sp]
    bl      _snprintf
    load_address x0, shard_path
    mov     w1, #SYS_O_RDONLY
    bl      _open
    tbnz    w0, #31, Lshards_no_file
    mov     w22, w0
    mov     x1, #0
    mov     w2, #SYS_SEEK_END
    bl      _lseek
    mov     x23, x0
    mov     x0, #0
    mov     x1, x23
    mov     w2, #SYS_PROT_READ
    mov     w3, #SYS_MAP_SHARED
    mov     w4, w22
    mov     x5, #0
    bl      _mmap
    mov     x24, x0
    mov     w0, w22
    bl      _close
    cmn     x24, #1
    b.eq    Lshards_file
    cmp     x23, #8
    b.lo    Lshards_format
    ldr     x8, [x24]
    sub     x9, x23, #8
    cmp     x8, x9
    b.hi    Lshards_format
    add     x8, ctx, x21, lsl #3
    str     x24, [x8, #CTX_FILE]
    str     x23, [x8, #CTX_FILE_SIZE]
    add     x21, x21, #1
    cmp     x21, #N_SHARDS
    b.lo    Lshards_map

    mov     x0, #0
    mov32   x1, SIDE_BYTES
    mov     w2, #SYS_PROT_READ_WRITE
    mov     w3, #SYS_MAP_ANON_PRIVATE
    mov     w4, #-1
    mov     x5, #0
    bl      _mmap
    cmn     x0, #1
    b.eq    Lshards_memory
    mov32   x8, SIDE_BYTES
    str     x0, [ctx, #(CTX_FILE + N_SHARDS * 8)]
    str     x8, [ctx, #(CTX_FILE_SIZE + N_SHARDS * 8)]
    mov     x9, #MAX_FILES
    str     x9, [ctx, #CTX_FILES]
    mov     x27, x0
    add     x28, x0, x8

    load_address x8, lut8
    mov     w9, #0
Lshards_lut:
    and     w10, w9, #0x7f
    lsl     w10, w10, #20
    mov32   w11, E4M3_ONE_BITS
    add     w10, w10, w11
    tst     w9, #0x78
    b.ne    Lshards_lut_sign
    and     w10, w9, #7
    scvtf   s0, w10
    mov32   w11, E4M3_SUBNORMAL_BITS
    fmov    s1, w11
    fmul    s0, s0, s1
    fmov    w10, s0
Lshards_lut_sign:
    and     w11, w9, #0x80
    orr     w10, w10, w11, lsl #24
    str     w10, [x8, x9, lsl #2]
    add     w9, w9, #1
    cmp     w9, #256
    b.lo    Lshards_lut

    load_address x0, global_table
    mov     x1, ctx
    load_address x2, empty_str
    bl      Ltable
    cbnz    w0, Lshards_ret
    mov     x21, #0
Lshards_layer:
    load_address x0, prefix_buf
    mov     x1, #PREFIX_BUF_SIZE
    load_address x2, prefix_fmt
    str     x21, [sp]
    bl      _snprintf
    mov     x2, x21
    bl      Lkind_table
    mov     w22, w0
    mov     x0, x6
    mov     x23, #LR_SIZE
    madd    x23, x21, x23, ctx
    add     x23, x23, #CTX_LAYERS
    mov     x1, x23
    load_address x2, prefix_buf
    bl      Ltable
    cbnz    w0, Lshards_ret
    cmp     w22, #CH_M
    b.ne    Lshards_layer_next
    ldr     x24, [x23, #LR_DECAY]
    cbz     x24, Lshards_layer_next
    mov     x25, #GDP_HEADS
Lshards_decay:
    ldr     s0, [x24]
    bl      _expf
    fneg    s0, s0
    str     s0, [x24], #4
    subs    x25, x25, #1
    b.ne    Lshards_decay
Lshards_layer_next:
    add     x21, x21, #1
    cmp     x21, #N_LAYERS
    b.lo    Lshards_layer
    ldr     x8, [ctx, #CTX_EMB]
    tst     x8, #QW_TAG
    b.ne    Lshards_format
    mov     w0, #0
Lshards_ret:
    add     sp, sp, #16
    ldp     x27, x28, [sp, #64]
    ldp     x24, x25, [sp, #48]
    ldp     x22, x23, [sp, #32]
    ldp     x20, x21, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
Lshards_no_file:
    mov     w0, #2
    cbz     x21, Lshards_ret
Lshards_file:
    load_address x1, error_file_fmt
    b       Lshards_print
Lshards_format:
    load_address x1, error_format_fmt
Lshards_print:
    load_address x8, shard_path
    b       Lshards_error
Lshards_memory:
    load_address x1, error_fmt
    load_address x8, msg_memory
Lshards_error:
    str     x8, [sp]
    mov     w0, #FD_STDERR
    bl      _dprintf
    mov     w0, #1
    b       Lshards_ret

.macro dtype_is code, else
    mov     w8, #\code
    cmp     w2, w8
    b.ne    \else
.endm

    .p2align 4
Ltable:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x20, x21, [sp, #16]
    stp     x22, x23, [sp, #32]
    stp     x24, x25, [sp, #48]
    str     x26, [sp, #64]
    sub     sp, sp, #16
    mov     x20, x0
    mov     x21, x1
    mov     x22, x2
Ltable_entry:
    ldr     x8, [x20, #TE_NAME]
    cbz     x8, Ltable_ok
    load_address x3, empty_str
    bl      Lfind
    cbz     x0, Ltable_next
    ldp     x9, x10, [x20, #TE_SLOT]
    ldr     x11, [x20, #TE_COUNT]
    tst     x0, #QW_TAG
    b.ne    Ltable_bad
    cmp     x10, #GGUF_BF16
    b.eq    Ltable_matrix
    dtype_is DT_BF16, Ltable_bad
    cmp     x1, x11, lsl #1
    b.ne    Ltable_bad
    add     x12, x27, x11, lsl #2
    cmp     x12, x28
    b.hi    Ltable_bad
    str     x27, [x21, x9]
Ltable_expand:
    ldrh    w13, [x0], #2
    lsl     w13, w13, #16
    str     w13, [x27], #4
    subs    x11, x11, #1
    b.ne    Ltable_expand
    b       Ltable_next
Ltable_matrix:
    dtype_is DT_BF16, Ltable_quant
    cmp     x1, x11, lsl #1
    b.ne    Ltable_bad
    str     x0, [x21, x9]
    b       Ltable_next
Ltable_quant:
    mov     x23, x0
    mov     x24, #QW_FP8
    lsr     x25, x11, #5
    mov     w26, #DT_U8
    mov     w8, #DT_F8
    cmp     w2, w8
    b.eq    Ltable_weights
    dtype_is DT_U8, Ltable_bad
    mov     x24, #QW_FP4
    lsr     x25, x11, #4
    mov     w26, #DT_F8
    lsr     x11, x11, #1
Ltable_weights:
    cmp     x1, x11
    b.ne    Ltable_bad
    add     x12, x27, #QW_SIZE
    cmp     x12, x28
    b.hi    Ltable_bad
    load_address x3, suffix_scale
    bl      Lfind
    cbz     x0, Ltable_bad
    cmp     w2, w26
    b.ne    Ltable_bad
    cmp     x1, x25
    b.ne    Ltable_bad
    stp     x23, x0, [x27, #QW_W]
    cmp     x24, #QW_FP4
    b.ne    Ltable_store
    load_address x3, suffix_scale2
    bl      Lfind
    cbz     x0, Ltable_bad
    dtype_is DT_F32, Ltable_bad
    cmp     x1, #4
    b.ne    Ltable_bad
    ldr     w8, [x0]
    str     w8, [x27, #QW_SCALE2]
Ltable_store:
    ldr     x9, [x20, #TE_SLOT]
    orr     x8, x27, x24
    str     x8, [x21, x9]
    add     x27, x27, #QW_SIZE
Ltable_next:
    add     x20, x20, #TE_SIZE
    b       Ltable_entry
Ltable_ok:
    mov     w0, #0
Ltable_ret:
    add     sp, sp, #16
    ldr     x26, [sp, #64]
    ldp     x24, x25, [sp, #48]
    ldp     x22, x23, [sp, #32]
    ldp     x20, x21, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret
Ltable_bad:
    ldr     x8, [x20, #TE_HF]
    stp     x22, x8, [sp]
    mov     w0, #FD_STDERR
    load_address x1, error_tensor_fmt
    bl      _dprintf
    mov     w0, #1
    b       Ltable_ret

    .p2align 4
Lfind:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x23, x24, [sp, #16]
    stp     x25, x26, [sp, #32]
    sub     sp, sp, #32
    ldr     x8, [x20, #TE_HF]
    stp     x22, x8, [sp]
    str     x3, [sp, #16]
    load_address x0, key_buf
    mov     x1, #KEY_BUF_SIZE
    load_address x2, key_fmt
    bl      _snprintf
    sxtw    x0, w0
    str     x0, [x29, #FIND_KEY_LEN]
    mov     x23, #0
Lfind_shard:
    add     x8, ctx, x23, lsl #3
    ldr     x24, [x8, #CTX_FILE]
    ldr     x25, [x24], #8
    mov     x0, x24
    mov     x1, x25
    load_address x2, key_buf
    ldr     x3, [x29, #FIND_KEY_LEN]
    bl      _memmem
    cbnz    x0, Lfind_hit
    add     x23, x23, #1
    cmp     x23, #N_SHARDS
    b.lo    Lfind_shard
    mov     x0, #0
    b       Lfind_ret
Lfind_hit:
    mov     x26, x0
    add     x8, x24, x25
    sub     x1, x8, x26
    load_address x2, dtype_key
    mov     x3, #DTYPE_KEY_LEN
    bl      _memmem
    cbz     x0, Lfind_bad
    ldrh    w8, [x0, #DTYPE_KEY_LEN]
    str     x8, [x29, #FIND_DTYPE]
    mov     x0, x26
    add     x8, x24, x25
    sub     x1, x8, x26
    load_address x2, offsets_key
    mov     x3, #OFFSETS_KEY_LEN
    bl      _memmem
    cbz     x0, Lfind_bad
    add     x0, x0, #OFFSETS_KEY_LEN
    add     x1, x29, #FIND_END
    mov     w2, #DECIMAL
    bl      _strtoull
    mov     x26, x0
    ldr     x8, [x29, #FIND_END]
    ldrb    w9, [x8]
    cmp     w9, #','
    b.ne    Lfind_bad
    add     x0, x8, #1
    add     x1, x29, #FIND_END
    mov     w2, #DECIMAL
    bl      _strtoull
    cmp     x0, x26
    b.lo    Lfind_bad
    add     x8, ctx, x23, lsl #3
    ldr     x9, [x8, #CTX_FILE_SIZE]
    sub     x9, x9, #8
    sub     x9, x9, x25
    cmp     x0, x9
    b.hi    Lfind_bad
    sub     x1, x0, x26
    add     x0, x24, x25
    add     x0, x0, x26
    ldr     x2, [x29, #FIND_DTYPE]
Lfind_ret:
    add     sp, sp, #32
    ldp     x25, x26, [sp, #32]
    ldp     x23, x24, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret
Lfind_bad:
    mov     x0, #1
    mov     x1, #0
    mov     x2, #0
    b       Lfind_ret

    .p2align 4
Lone_plus:
    fmov    s2, #1.0
Lone_plus_next:
    ldr     s0, [x0]
    fadd    s0, s0, s2
    cbz     x1, Lone_plus_store
    ldr     s1, [x1], #4
    fmul    s0, s0, s1
Lone_plus_store:
    str     s0, [x0], #4
    subs    x2, x2, #1
    b.ne    Lone_plus_next
    ret

    .p2align 4
Lexit_scale:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    stp     d8, d9, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, #DIM
    fmov    s8, s0
Lexit_scale_next:
    ldr     s9, [x20], #4
    load_address x8, twenty
    ldr     s1, [x8]
    fcmp    s9, s1
    b.gt    Lexit_scale_store
    fmov    s0, s9
    bl      _expf
    fmov    s1, #1.0
    fadd    s0, s0, s1
    bl      _logf
    fmov    s9, s0
Lexit_scale_store:
    ldr     s0, [x19]
    fadd    s0, s0, s8
    fmul    s0, s0, s9
    str     s0, [x19], #4
    subs    x21, x21, #1
    b.ne    Lexit_scale_next
    ldp     d8, d9, [sp, #48]
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

    .globl  _load_gpu_init
    .p2align 4
_load_gpu_init:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    load_address x20, _g_ctx
    add     x0, x20, #CTX_FILE
    add     x1, x20, #CTX_FILE_SIZE
    ldr     x2, [x20, #CTX_FILES]
    ldp     x3, x10, [x20, #CTX_ARENA]
    add     x4, x3, x10
    bl      _gpu_init
    cbnz    w0, Lgpu_ret
    mov     x19, #0
Lgpu_touch:
    add     x8, x20, x19, lsl #3
    ldr     x1, [x8, #CTX_FILE]
    ldr     x2, [x8, #CTX_FILE_SIZE]
    lsr     x2, x2, #TOUCH_SHIFT
    load_address x0, touch_job
    mov     x3, #TOUCH_CHUNK
    bl      _pool_run
    add     x19, x19, #1
    ldr     x8, [x20, #CTX_FILES]
    cmp     x19, x8
    b.lo    Lgpu_touch
    mov     w0, #0
Lgpu_ret:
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
