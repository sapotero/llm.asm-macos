#include "defs.h"

#define ctx x19
#define PATH_BUF_SIZE 1024
#define SLIDE_LAYER (N_KV_HEADS * SLIDE_CAP * HEAD_DIM * 2)
#define TOUCH_SHIFT 14
#define TOUCH_CHUNK 64

    .globl  _g_ctx
.zerofill __DATA,__bss,_g_ctx,CTX_SIZE,CACHE_LINE_SHIFT
.zerofill __DATA,__bss,path_buf,PATH_BUF_SIZE,4

    .section __TEXT,__cstring
path_fmt:
    .ascii  "%s/"
    .asciz  WEIGHTS_FILE
error_fmt:
    .asciz  "error: %s\n"
error_file_fmt:
    .asciz  "error: cannot open or map %s, run make weights\n"
error_format_fmt:
    .asciz  "error: %s is not a complete weights file of this build, run make weights\n"
msg_args:
    .asciz  "context length or thread count out of range"
msg_memory:
    .asciz  "cannot allocate the work memory"

    .section __TEXT,__const
    .p2align 3
magic:
    .ascii  WEIGHTS_MAGIC

.macro mov32 reg, val
    movz    \reg, #((\val) & 0xffff)
    movk    \reg, #(((\val) >> 16) & 0xffff), lsl #16
.endm

.macro slot offset, size
    str     x24, [ctx, #\offset]
    mov32   x8, \size
    add     x24, x24, x8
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

    load_address x0, path_buf
    mov     x1, #PATH_BUF_SIZE
    load_address x2, path_fmt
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
    cmp     x26, #HDR_BYTES
    b.lo    Lload_error_format
    ldr     x8, [x27, #HDR_MAGIC]
    load_address x9, magic
    ldr     x9, [x9]
    cmp     x8, x9
    b.ne    Lload_error_format
    ldr     x8, [x27, #HDR_SIZE]
    cmp     x8, x26
    b.ne    Lload_error_format
    stp     x27, x26, [ctx, #CTX_FILE]

    mov     x9, #0
Lload_shard_loop:
    add     x10, x27, x9, lsl #3
    ldr     x11, [x10, #HDR_SHARD]
    ldr     x12, [x10, #HDR_SHARD_LEN]
    tst     x11, #(FILE_ALIGN - 1)
    b.ne    Lload_error_format
    adds    x13, x11, x12
    b.cs    Lload_error_format
    cmp     x13, x26
    b.hi    Lload_error_format
    add     x11, x11, x27
    add     x10, ctx, x9, lsl #3
    str     x11, [x10, #CTX_SHARD]
    str     x12, [x10, #CTX_SHARD_LEN]
    add     x9, x9, #1
    cmp     x9, #N_SHARDS
    b.lo    Lload_shard_loop

    add     x0, x27, #HDR_GLOBAL
    add     x1, ctx, #CTX_EMB_W
    mov     x2, #N_GLOBAL
    bl      Lrebase
    cbnz    x2, Lload_error_format
    add     x0, x27, #HDR_LAYERS
    add     x1, ctx, #CTX_LAYERS
    mov     x23, #N_LAYERS
Lload_table_loop:
    mov     x2, #LR_TENSORS
    bl      Lrebase
    cbnz    x2, Lload_error_format
    add     x1, x1, #(LR_SIZE - LR_TENSORS * 8)
    subs    x23, x23, #1
    b.ne    Lload_table_loop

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

    mov     x23, #0
    ldr     x25, [ctx, #CTX_ROPE_FREQ]
Lload_rope_loop:
    scvtf   d1, x23
    mov     x8, #-ROPE_HALF
    scvtf   d2, x8
    fdiv    d1, d1, d2
    mov32   x8, ROPE_THETA
    scvtf   d0, x8
    bl      _pow
    fcvt    s0, d0
    str     s0, [x25, x23, lsl #2]
    add     x23, x23, #1
    cmp     x23, #ROPE_HALF
    b.lo    Lload_rope_loop

    mov     x23, #0
    add     x25, ctx, #CTX_LAYERS
    ldp     x26, x27, [ctx, #CTX_K_CACHE]
    ldr     x28, [ctx, #CTX_KV_STRIDE]
    mov     x9, #N_KV_HEADS
    mul     x28, x28, x9
    ldp     x9, x10, [ctx, #CTX_K_SLIDE]
    add     x9, x9, #SLIDE_HDR
    add     x10, x10, #SLIDE_HDR
    mov32   x11, SLIDE_LAYER
Lload_cache_loop:
    and     x12, x23, #(GLOBAL_PERIOD - 1)
    cmp     x12, #(GLOBAL_PERIOD - 1)
    b.eq    Lload_cache_full
    stp     x9, x10, [x25, #LR_K_CACHE]
    add     x9, x9, x11
    add     x10, x10, x11
    b       Lload_cache_next
Lload_cache_full:
    stp     x26, x27, [x25, #LR_K_CACHE]
    add     x26, x26, x28
    add     x27, x27, x28
Lload_cache_next:
    add     x25, x25, #LR_SIZE
    add     x23, x23, #1
    cmp     x23, #N_LAYERS
    b.lo    Lload_cache_loop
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
Lrebase:
    ldr     x8, [x0], #8
    cmp     x8, x26
    b.hs    Lrebase_ret
    tst     x8, #(FILE_ALIGN - 1)
    b.ne    Lrebase_ret
    add     x8, x8, x27
    str     x8, [x1], #8
    subs    x2, x2, #1
    b.ne    Lrebase
Lrebase_ret:
    ret

    .p2align 4
Lload_layout:
    slot    CTX_ROPE_FREQ, ROPE_HALF * 4
    slot    CTX_LOGITS, VOCAB * 4
    slot    CTX_K_SLIDE, SLIDE_REGION
    slot    CTX_V_SLIDE, SLIDE_REGION
    mov     x9, #(HEAD_DIM * 2)
    mul     x9, x21, x9
    str     x9, [ctx, #CTX_KV_STRIDE]
    mov     x10, #(N_FULL_LAYERS * N_KV_HEADS)
    mul     x9, x9, x10
    str     x24, [ctx, #CTX_K_CACHE]
    add     x24, x24, x9
    str     x24, [ctx, #CTX_V_CACHE]
    add     x24, x24, x9
    ret

    .globl  _load_gpu_init
    .p2align 4
_load_gpu_init:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    load_address x20, _g_ctx
    add     x0, x20, #CTX_SHARD
    add     x1, x20, #CTX_SHARD_LEN
    mov     x2, #N_SHARDS
    ldp     x3, x10, [x20, #CTX_ARENA]
    add     x4, x3, x10
    bl      _gpu_init
    cbnz    w0, Lgpu_ret
    mov     x19, #0
Lgpu_touch:
    add     x8, x20, x19, lsl #3
    ldr     x1, [x8, #CTX_SHARD]
    ldr     x2, [x8, #CTX_SHARD_LEN]
    lsr     x2, x2, #TOUCH_SHIFT
    load_address x0, touch_job
    mov     x3, #TOUCH_CHUNK
    bl      _pool_run
    add     x19, x19, #1
    cmp     x19, #N_SHARDS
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
