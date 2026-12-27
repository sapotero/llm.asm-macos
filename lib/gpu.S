#include "lib.h"

#define S_NEWQUEUE 0
#define S_STRUTF8 1
#define S_NEWLIB 2
#define S_NEWFN 3
#define S_NEWPSO 4
#define S_NOCOPY 5
#define S_RELEASE 6
#define S_DESC 7
#define S_UTF8 8
#define S_CMDBUF 9
#define S_ENCODER 10
#define S_SETPSO 11
#define S_SETBUF 12
#define S_SETBYTES 13
#define S_DISPATCH 14
#define S_END 15
#define S_COMMIT 16
#define S_WAIT 17
#define S_ERROR 18
#define S_NEW 19
#define S_NEWRSET 20
#define S_ADDALLOC 21
#define S_REQRES 22
#define S_ADDRSET 23
#define S_BARRIER 24

#define G_DEV 0
#define G_QUEUE 8
#define G_MM 16
#define G_MV 24
#define G_AT 32
#define G_RT 40
#define G_MS 48
#define G_RN 56
#define G_RQ 64
#define G_SM 72
#define G_AS 80
#define G_AJ 88
#define G_MH 96
#define G_AP 104
#define G_AR 112
#define G_NR 120
#define G_RR 128
#define G_MQ 136
#define G_RK 144
#define G_MF 152
#define G_NL 160
#define G_AF 168
#define G_LM 176
#define G_A1 184
#define G_M1 192
#define G_APW 200
#define G_AR16 208
#define G_PN 216
#define G_QN 224
#define G_GM 232
#define G_TC 240
#define G_MV256 248
#define G_MB 256
#define G_MVB 264
#define G_GN 272
#define G_CV 280
#define G_GD 288
#define G_SE 296
#define G_CK 304
#define G_AS3 312
#define G_MB8 320
#define G_MV8 328
#define G_MB4 336
#define G_MV4 344
#define G_MP 352
#define G_MP8 360
#define G_MP4 368
#define G_CB 376
#define G_ENC 384
#define G_POOL 392
#define G_NBUF 400
#define G_SEL 408
#define G_RSET 608
#define G_BUFS 616
#define BUF_ENTRY 24
#define MAX_BUFS 64
#define G_SIZE (G_BUFS + BUF_ENTRY * MAX_BUFS)

#define MV_MAX_BATCH 1
#define MS_MAX_BATCH 16
#define MQ_MAX_BATCH 8
#define N_KERNELS 45
#define DISPATCH_CONCURRENT 1
#define PROT_RW 3
#define MAP_ANON_PRIVATE 0x1002

.macro msg sel
    ldr     x1, [x19, #G_SEL + 8 * \sel]
    bl      _objc_msgSend
.endm

.zerofill __DATA,__bss,gpu_state,G_SIZE,4

    .section __TEXT,__const
sel_names:
    .asciz  "newCommandQueue"
    .asciz  "stringWithUTF8String:"
    .asciz  "newLibraryWithSource:options:error:"
    .asciz  "newFunctionWithName:"
    .asciz  "newComputePipelineStateWithFunction:error:"
    .asciz  "newBufferWithBytesNoCopy:length:options:deallocator:"
    .asciz  "release"
    .asciz  "localizedDescription"
    .asciz  "UTF8String"
    .asciz  "commandBuffer"
    .asciz  "computeCommandEncoderWithDispatchType:"
    .asciz  "setComputePipelineState:"
    .asciz  "setBuffer:offset:atIndex:"
    .asciz  "setBytes:length:atIndex:"
    .asciz  "dispatchThreadgroups:threadsPerThreadgroup:"
    .asciz  "endEncoding"
    .asciz  "commit"
    .asciz  "waitUntilCompleted"
    .asciz  "error"
    .asciz  "new"
    .asciz  "newResidencySetWithDescriptor:error:"
    .asciz  "addAllocation:"
    .asciz  "requestResidency"
    .asciz  "addResidencySet:"
    .asciz  "memoryBarrierWithScope:"
    .byte   0
kernel_names:
    .asciz  "mm"
    .asciz  "mv"
    .asciz  "attn"
    .asciz  "rt"
    .asciz  "ms"
    .asciz  "rn"
    .asciz  "rq"
    .asciz  "sm"
    .asciz  "as"
    .asciz  "aj"
    .asciz  "mh"
    .asciz  "ap"
    .asciz  "ar"
    .asciz  "nr"
    .asciz  "rr"
    .asciz  "mq"
    .asciz  "rk"
    .asciz  "mf"
    .asciz  "nl"
    .asciz  "af"
    .asciz  "lm"
    .asciz  "a1"
    .asciz  "m1"
    .asciz  "apw"
    .asciz  "ar16"
    .asciz  "pn"
    .asciz  "qn"
    .asciz  "gm"
    .asciz  "tc"
    .asciz  "mv256"
    .asciz  "mb"
    .asciz  "mvb"
    .asciz  "gn"
    .asciz  "cv"
    .asciz  "gd"
    .asciz  "se"
    .asciz  "ck"
    .asciz  "as3"
    .asciz  "mb8"
    .asciz  "mv8"
    .asciz  "mb4"
    .asciz  "mv4"
    .asciz  "mp"
    .asciz  "mp8"
    .asciz  "mp4"
metal_src:
    .incbin "gpu.metal"
    .byte   0

    .section __TEXT,__cstring
nsstring_name:
    .asciz  "NSString"
rset_desc_name:
    .asciz  "MTLResidencySetDescriptor"
msg_no_device:
    .asciz  "[asm-llm] gpu: disabled, no Metal device\n"
msg_compile:
    .asciz  "[asm-llm] gpu: disabled, shader compile failed\n"
msg_pipeline:
    .asciz  "[asm-llm] gpu: disabled, pipeline %s failed\n"
msg_shard:
    .asciz  "[asm-llm] gpu: disabled, cannot wrap shard %ld as a no-copy buffer\n"
msg_cache:
    .asciz  "[asm-llm] gpu: disabled, cannot wrap the %lu-byte KV cache range as a no-copy buffer\n"
msg_unbound:
    .asciz  "gpu: %p is not inside a GPU buffer\n"
msg_cmdbuf:
    .asciz  "gpu: command buffer failed: %s\n"

    .text
    .p2align 2

Lnsstr:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x20, [sp, #16]
    mov     x20, x0
    load_address x0, nsstring_name
    bl      _objc_getClass
    mov     x2, x20
    msg     S_STRUTF8
    ldr     x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

Lerrstr:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    msg     S_DESC
    msg     S_UTF8
    ldp     x29, x30, [sp], #16
    ret

Lprint1:
    sub     sp, sp, #32
    stp     x29, x30, [sp, #16]
    add     x29, sp, #16
    str     x1, [sp]
    mov     x1, x0
    mov     w0, #FD_STDERR
    bl      _dprintf
    ldp     x29, x30, [sp, #16]
    add     sp, sp, #32
    ret

Lwrap:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x20, x21, [sp, #16]
    mov     x20, x0
    mov     x21, x1
    ldr     x8, [x19, #G_NBUF]
    cmp     x8, #MAX_BUFS
    b.hs    Lwrap_nil
    mov     x2, x0
    mov     x3, x1
    mov     x4, #0
    mov     x5, #0
    ldr     x0, [x19, #G_DEV]
    msg     S_NOCOPY
    cbz     x0, Lwrap_ret
    ldr     x8, [x19, #G_NBUF]
    mov     x9, #BUF_ENTRY
    madd    x9, x8, x9, x19
    add     x9, x9, #G_BUFS
    stp     x20, x21, [x9]
    str     x0, [x9, #16]
    add     x8, x8, #1
    str     x8, [x19, #G_NBUF]
    mov     x20, x0
    mov     x2, x0
    ldr     x0, [x19, #G_RSET]
    msg     S_ADDALLOC
    ldr     x0, [x19, #G_RSET]
    msg     S_COMMIT
    ldr     x0, [x19, #G_RSET]
    msg     S_REQRES
    mov     x0, x20
Lwrap_ret:
    ldp     x20, x21, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
Lwrap_nil:
    mov     x0, #0
    b       Lwrap_ret

Lfind:
    ldr     x8, [x19, #G_NBUF]
    add     x9, x19, #G_BUFS
Lfind_loop:
    cbz     x8, Lfind_miss
    ldp     x10, x11, [x9]
    sub     x1, x0, x10
    cmp     x1, x11
    b.lo    Lfind_hit
    add     x9, x9, #BUF_ENTRY
    sub     x8, x8, #1
    b       Lfind_loop
Lfind_hit:
    ldr     x0, [x9, #16]
    ret
Lfind_miss:
    mov     x0, #0
    ret

    .globl  _gpu_init
    .p2align 2
_gpu_init:
    stp     x29, x30, [sp, #-128]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x0, x1, [sp, #80]
    stp     x2, x3, [sp, #96]
    str     x4, [sp, #112]
    load_address x19, gpu_state
    load_address x20, sel_names
    add     x21, x19, #G_SEL
Linit_sel:
    ldrb    w8, [x20]
    cbz     w8, Linit_sel_done
    mov     x0, x20
    bl      _sel_registerName
    str     x0, [x21], #8
    mov     x0, x20
    bl      _strlen
    add     x20, x20, x0
    add     x20, x20, #1
    b       Linit_sel
Linit_sel_done:
    bl      _objc_autoreleasePoolPush
    str     x0, [sp, #72]
    bl      _MTLCreateSystemDefaultDevice
    str     x0, [x19, #G_DEV]
    cbz     x0, Linit_no_device
    msg     S_NEWQUEUE
    str     x0, [x19, #G_QUEUE]
    load_address x0, rset_desc_name
    bl      _objc_getClass
    msg     S_NEW
    mov     x20, x0
    mov     x2, x0
    ldr     x0, [x19, #G_DEV]
    mov     x3, #0
    msg     S_NEWRSET
    str     x0, [x19, #G_RSET]
    mov     x2, x0
    ldr     x0, [x19, #G_QUEUE]
    msg     S_ADDRSET
    mov     x0, x20
    msg     S_RELEASE
    load_address x0, metal_src
    bl      Lnsstr
    mov     x2, x0
    ldr     x0, [x19, #G_DEV]
    mov     x3, #0
    str     xzr, [sp, #64]
    add     x4, sp, #64
    msg     S_NEWLIB
    mov     x20, x0
    cbz     x0, Linit_compile
    load_address x21, kernel_names
    add     x22, x19, #G_MM
    mov     x23, #N_KERNELS
Linit_pipe:
    mov     x0, x21
    bl      Lnsstr
    mov     x2, x0
    mov     x0, x20
    msg     S_NEWFN
    mov     x24, x0
    cbz     x0, Linit_pipe_fail
    mov     x2, x0
    ldr     x0, [x19, #G_DEV]
    add     x3, sp, #64
    msg     S_NEWPSO
    str     x0, [x22], #8
    mov     x0, x24
    msg     S_RELEASE
    ldur    x8, [x22, #-8]
    cbz     x8, Linit_pipe_fail
    mov     x0, x21
    bl      _strlen
    add     x21, x21, x0
    add     x21, x21, #1
    subs    x23, x23, #1
    b.ne    Linit_pipe
    mov     x0, x20
    msg     S_RELEASE
    bl      _getpagesize
    sub     x24, x0, #1
    ldp     x21, x23, [sp, #80]
    mov     x22, #0
Linit_shard:
    ldr     x8, [sp, #96]
    cmp     x22, x8
    b.hs    Linit_cache
    ldr     x0, [x21, x22, lsl #3]
    ldr     x1, [x23, x22, lsl #3]
    add     x1, x1, x24
    bic     x1, x1, x24
    bl      Lwrap
    cbz     x0, Linit_shard_fail
    add     x22, x22, #1
    b       Linit_shard
Linit_cache:
    ldp     x8, x1, [sp, #104]
    bic     x0, x8, x24
    sub     x1, x1, x0
    add     x1, x1, x24
    bic     x1, x1, x24
    mov     x23, x1
    bl      Lwrap
    cbz     x0, Linit_cache_fail
    mov     x20, #0
Linit_ret:
    ldr     x0, [sp, #72]
    bl      _objc_autoreleasePoolPop
    mov     x0, x20
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #128
    ret
Linit_no_device:
    load_address x0, msg_no_device
    b       Linit_fail
Linit_compile:
    load_address x0, msg_compile
    b       Linit_fail
Linit_pipe_fail:
    mov     x1, x21
    load_address x0, msg_pipeline
    b       Linit_fail
Linit_shard_fail:
    mov     x1, x22
    load_address x0, msg_shard
    b       Linit_fail
Linit_cache_fail:
    mov     x1, x23
    load_address x0, msg_cache
Linit_fail:
    bl      Lprint1
    mov     x20, #1
    b       Linit_ret

    .globl  _gpu_alloc
    .p2align 2
_gpu_alloc:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    load_address x19, gpu_state
    mov     x20, x0
    bl      _getpagesize
    sub     x8, x0, #1
    add     x20, x20, x8
    bic     x20, x20, x8
    mov     x0, #0
    mov     x1, x20
    mov     x2, #PROT_RW
    mov     x3, #MAP_ANON_PRIVATE
    mov     x4, #-1
    mov     x5, #0
    bl      _mmap
    cmn     x0, #1
    b.eq    Lalloc_fail
    stp     x0, x20, [sp, #-16]!
    mov     x1, x20
    bl      Lwrap
    ldp     x8, x1, [sp], #16
    cbz     x0, Lalloc_unmap
    mov     x0, x8
    b       Lalloc_ret
Lalloc_unmap:
    mov     x0, x8
    bl      _munmap
Lalloc_fail:
    mov     x0, #0
Lalloc_ret:
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .globl  _gpu_begin
    .p2align 2
_gpu_begin:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    load_address x19, gpu_state
    bl      _objc_autoreleasePoolPush
    str     x0, [x19, #G_POOL]
    ldr     x0, [x19, #G_QUEUE]
    msg     S_CMDBUF
    str     x0, [x19, #G_CB]
    mov     x2, #DISPATCH_CONCURRENT
    msg     S_ENCODER
    str     x0, [x19, #G_ENC]
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

#define MM_ARGS 64
#define MM_PARAMS 128
#define MM_GRID 152
#define MM_THREADS 176
#define MM_FRAME 208

.macro enc_enter
    stp     x29, x30, [sp, #-MM_FRAME]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
.endm

    .globl  _gpu_attn
    .p2align 2
_gpu_attn:
    enc_enter
    stp     x0, x1, [sp, #MM_ARGS]
    stp     x2, x3, [sp, #MM_ARGS + 16]
    stp     x4, x5, [sp, #MM_ARGS + 32]
    load_address x19, gpu_state
    ldr     w8, [x6]
    add     x8, x8, #7
    lsr     x8, x8, #3
    mov     x9, x7
    stp     x8, x9, [sp, #MM_GRID]
    mov     x9, #1
    str     x9, [sp, #MM_GRID + 16]
    mov     x8, #256
    stp     x8, x9, [sp, #MM_THREADS]
    str     x9, [sp, #MM_THREADS + 16]
    ldr     x2, [x19, #G_AT]
    mov     x20, #6
    mov     x21, x6
    mov     x22, #ATTN_ARGS
    b       Lenc

    .globl  _gpu_router
    .p2align 2
_gpu_router:
    enc_enter
    stp     x0, x1, [sp, #MM_ARGS]
    str     x2, [sp, #MM_ARGS + 16]
    stp     w4, w5, [sp, #MM_PARAMS]
    stp     w5, w4, [sp, #MM_PARAMS + 8]
    str     w3, [sp, #MM_PARAMS + 16]
    load_address x19, gpu_state
    lsr     x8, x4, #6
    add     x9, x3, #31
    lsr     x9, x9, #5
    stp     x8, x9, [sp, #MM_GRID]
    mov     x9, #1
    str     x9, [sp, #MM_GRID + 16]
    mov     x8, #128
    stp     x8, x9, [sp, #MM_THREADS]
    str     x9, [sp, #MM_THREADS + 16]
    ldr     x2, [x19, #G_RT]
    mov     x20, #3
    add     x21, sp, #MM_PARAMS
    mov     x22, #24
    b       Lenc

    .globl  _gpu_matmul4_64h
    .p2align 2
_gpu_matmul4_64h:
    mov     w9, #64
    mov     x10, #G_MH
    b       Lmm_group

    .globl  _gpu_matmul4_64
    .p2align 2
_gpu_matmul4_64:
    mov     w9, #64
    mov     x10, #G_MM
    b       Lmm_group

    .globl  _gpu_matmul4
    .p2align 2
_gpu_matmul4:
    mov     w9, #GROUP
    mov     x10, #G_MM
Lmm_group:
    enc_enter
    stp     x0, x1, [sp, #MM_ARGS]
    stp     x2, x3, [sp, #MM_ARGS + 16]
    str     x5, [sp, #MM_ARGS + 32]
    ldp     x8, x22, [x29, #MM_FRAME]
    mov     x21, x7
    cmp     x22, #1
    b.lt    Lmm_ok
    cmp     x21, #1
    b.lt    Lmm_ok
    stp     w7, w8, [sp, #MM_PARAMS]
    stp     w4, w6, [sp, #MM_PARAMS + 8]
    str     w22, [sp, #MM_PARAMS + 16]
    str     w9, [sp, #MM_PARAMS + 20]
    load_address x19, gpu_state
    mov     x9, #1
    stp     x9, x9, [sp, #MM_GRID + 8]
    stp     x9, x9, [sp, #MM_THREADS + 8]
    cmp     x22, #MV_MAX_BATCH
    b.ls    Lmm_mv
    mov     w0, #1
    cmp     x22, #MS_MAX_BATCH
    b.ls    Lmm_ms
    tst     x21, #63
    b.ne    Lmm_ret
    add     x8, x21, #63
    lsr     x8, x8, #6
    add     x9, x22, #31
    lsr     x9, x9, #5
    stp     x8, x9, [sp, #MM_GRID]
    mov     x8, #128
    str     x8, [sp, #MM_THREADS]
    ldr     x2, [x19, x10]
    b       Lmm_pso
Lmm_mv:
    mov     w0, #1
    tst     x8, #511
    b.ne    Lmm_ret
    add     x8, x21, #7
    lsr     x8, x8, #3
    str     x8, [sp, #MM_GRID]
    mov     x8, #64
    str     x8, [sp, #MM_THREADS]
    ldr     x2, [x19, #G_MV]
    b       Lmm_pso
Lmm_ms:
    ldr     w8, [sp, #MM_PARAMS + 4]
    tst     x8, #63
    b.ne    Lmm_ret
    cmp     x8, #8192
    b.hi    Lmm_ret
    add     x8, x21, #31
    lsr     x8, x8, #5
    str     x8, [sp, #MM_GRID]
    mov     x8, #128
    str     x8, [sp, #MM_THREADS]
    ldr     x2, [x19, #G_MS]
Lmm_pso:
    mov     x20, #5
    add     x21, sp, #MM_PARAMS
    mov     x22, #24
Lenc:
    ldr     x0, [x19, #G_ENC]
    msg     S_SETPSO
    mov     x23, #0
Lenc_bind:
    add     x8, sp, #MM_ARGS
    ldr     x0, [x8, x23, lsl #3]
    bl      Lfind
    cbz     x0, Lenc_unbound
    mov     x2, x0
    mov     x3, x1
    mov     x4, x23
    ldr     x0, [x19, #G_ENC]
    msg     S_SETBUF
    add     x23, x23, #1
    cmp     x23, x20
    b.lo    Lenc_bind
    ldr     x0, [x19, #G_ENC]
    mov     x2, x21
    mov     x3, x22
    mov     x4, x20
    msg     S_SETBYTES
    ldr     x0, [x19, #G_ENC]
    add     x2, sp, #MM_GRID
    add     x3, sp, #MM_THREADS
    msg     S_DISPATCH
Lmm_ok:
    mov     w0, #0
Lmm_ret:
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #MM_FRAME
    ret
Lenc_unbound:
    add     x8, sp, #MM_ARGS
    ldr     x1, [x8, x23, lsl #3]
    load_address x0, msg_unbound
    bl      Lprint1
    mov     w0, #1
    b       Lmm_ret

    .globl  _gpu_rmsnorm
    .p2align 2
_gpu_rmsnorm:
    mov     x2, #1
    mov     x3, #1024
    mov     x4, #3
    mov     x5, #12
    mov     x6, #G_RN
    b       Lkern

    .globl  _gpu_rope
    .p2align 2
_gpu_rope:
    mov     x3, #64
    mov     x4, #6
    mov     x5, #16
    mov     x6, #G_RQ
    b       Lkern

    .globl  _gpu_attn_split
    .p2align 2
_gpu_attn_split:
    mov     x3, #32
    mov     x4, #5
    mov     x5, #16
    mov     x6, #G_AS
    b       Lkern

    .globl  _gpu_attn_split3
    .p2align 2
_gpu_attn_split3:
    mov     x3, #32
    mov     x4, #5
    mov     x5, #16
    mov     x6, #G_AS3
    b       Lkern

    .globl  _gpu_attn_join
    .p2align 2
_gpu_attn_join:
    mov     x3, #128
    mov     x4, #3
    mov     x5, #16
    mov     x6, #G_AJ
    b       Lkern

    .globl  _gpu_silu
    .p2align 2
_gpu_silu:
    mov     x3, #256
    mov     x4, #2
    mov     x5, #4
    mov     x6, #G_SM
Lkern:
    enc_enter
    load_address x19, gpu_state
    mov     x20, x4
    mov     x21, x1
    mov     x22, x5
    mov     x8, #1
    stp     x2, x8, [sp, #MM_GRID]
    str     x8, [sp, #MM_GRID + 16]
    stp     x3, x8, [sp, #MM_THREADS]
    str     x8, [sp, #MM_THREADS + 16]
    add     x9, sp, #MM_ARGS
Lkern_arg:
    ldr     x8, [x0], #8
    str     x8, [x9], #8
    subs    x4, x4, #1
    b.ne    Lkern_arg
    ldr     x2, [x19, x6]
    b       Lenc

    .globl  _gpu_matmul4_64q
    .p2align 2
_gpu_matmul4_64q:
    enc_enter
    stp     x0, x1, [sp, #MM_ARGS]
    stp     x2, x3, [sp, #MM_ARGS + 16]
    str     x5, [sp, #MM_ARGS + 32]
    ldp     x8, x22, [x29, #MM_FRAME]
    mov     w0, #1
    tst     x8, #127
    b.ne    Lmm_ret
    sub     x9, x22, #1
    cmp     x9, #MQ_MAX_BATCH
    b.hs    Lmm_ret
    stp     w7, w8, [sp, #MM_PARAMS]
    stp     w4, w6, [sp, #MM_PARAMS + 8]
    mov     w9, #64
    stp     w22, w9, [sp, #MM_PARAMS + 16]
    load_address x19, gpu_state
    mov     x9, #1
    stp     x9, x9, [sp, #MM_GRID + 8]
    stp     x9, x9, [sp, #MM_THREADS + 8]
    add     x8, x7, #15
    lsr     x8, x8, #4
    str     x8, [sp, #MM_GRID]
    mov     x8, #128
    str     x8, [sp, #MM_THREADS]
    ldr     x2, [x19, #G_MQ]
    b       Lmm_pso

    .globl  _gpu_rmsnorm_rows
    .p2align 2
_gpu_rmsnorm_rows:
    mov     x3, #1024
    mov     x4, #3
    mov     x5, #12
    mov     x6, #G_NR
    b       Lkern

    .globl  _gpu_rope_rows
    .p2align 2
_gpu_rope_rows:
    mov     x7, #64
    mov     x4, #6
    mov     x5, #16
    mov     x6, #G_RR
    b       Lkern2

    .globl  _gpu_rope_norm_rows
    .p2align 2
_gpu_rope_norm_rows:
    mov     x7, #64
    mov     x4, #8
    mov     x5, #20
    mov     x6, #G_RK
    b       Lkern2

    .globl  _gpu_attn_rows
    .p2align 2
_gpu_attn_rows:
    mov     x7, #128
    mov     x4, #5
    mov     x5, #24
    mov     x6, #G_AR
    b       Lkern2

    .globl  _gpu_attn_prompt
    .p2align 2
_gpu_attn_prompt:
    mov     x7, #128
    mov     x4, #4
    mov     x5, #16
    mov     x6, #G_AP
Lkern2:
    enc_enter
    load_address x19, gpu_state
    mov     x20, x4
    mov     x21, x1
    mov     x22, x5
    mov     x8, #1
    stp     x2, x3, [sp, #MM_GRID]
    str     x8, [sp, #MM_GRID + 16]
    stp     x7, x8, [sp, #MM_THREADS]
    str     x8, [sp, #MM_THREADS + 16]
    add     x9, sp, #MM_ARGS
    b       Lkern_arg

    .globl  _gpu_matmul_f16
    .p2align 2
_gpu_matmul_f16:
    mov     x7, #128
    mov     x4, #4
    mov     x5, #24
    mov     x6, #G_MF
    b       Lkern2

    .globl  _gpu_layernorm_rows
    .p2align 2
_gpu_layernorm_rows:
    mov     x3, #1024
    mov     x4, #4
    mov     x5, #8
    mov     x6, #G_NL
    b       Lkern

    .globl  _gpu_attn_full
    .p2align 2
_gpu_attn_full:
    mov     x7, #128
    mov     x4, #4
    mov     x5, #12
    mov     x6, #G_AF
    b       Lkern2

    .globl  _gpu_logmel
    .p2align 2
_gpu_logmel:
    mov     x7, #256
    mov     x4, #4
    mov     x5, #4
    mov     x6, #G_LM
    b       Lkern2

    .globl  _gpu_attn_one
    .p2align 2
_gpu_attn_one:
    mov     x3, #1024
    mov     x4, #4
    mov     x5, #12
    mov     x6, #G_A1
    b       Lkern

    .globl  _gpu_matvec_f16
    .p2align 2
_gpu_matvec_f16:
    mov     x3, #64
    mov     x4, #4
    mov     x5, #24
    mov     x6, #G_M1
    b       Lkern

    .globl  _gpu_attn_prompt_win
    .p2align 2
_gpu_attn_prompt_win:
    mov     x7, #128
    mov     x4, #4
    mov     x5, #20
    mov     x6, #G_APW
    b       Lkern2

    .globl  _gpu_attn_rows16
    .p2align 2
_gpu_attn_rows16:
    mov     x7, #128
    mov     x4, #5
    mov     x5, #28
    mov     x6, #G_AR16
    b       Lkern2

    .globl  _gpu_postnorm_rows
    .p2align 2
_gpu_postnorm_rows:
    mov     x3, #1024
    mov     x4, #4
    mov     x5, #16
    mov     x6, #G_PN
    b       Lkern

    .globl  _gpu_norm_rope_rows
    .p2align 2
_gpu_norm_rope_rows:
    mov     x7, #64
    mov     x4, #8
    mov     x5, #24
    mov     x6, #G_QN
    b       Lkern2

    .globl  _gpu_gate
    .p2align 2
_gpu_gate:
    mov     x3, #256
    mov     x4, #2
    mov     x5, #4
    mov     x6, #G_GM
    b       Lkern

    .globl  _gpu_softcap
    .p2align 2
_gpu_softcap:
    mov     x3, #256
    mov     x4, #1
    mov     x5, #12
    mov     x6, #G_TC
    b       Lkern

    .globl  _gpu_matvec4_256
    .p2align 2
_gpu_matvec4_256:
    enc_enter
    stp     x0, x1, [sp, #MM_ARGS]
    stp     x2, x3, [sp, #MM_ARGS + 16]
    stp     w4, w5, [sp, #MM_PARAMS]
    mov     w0, #1
    tst     x5, #511
    b.ne    Lmm_ret
    load_address x19, gpu_state
    add     x8, x4, #7
    lsr     x8, x8, #3
    mov     x9, #1
    stp     x8, x9, [sp, #MM_GRID]
    str     x9, [sp, #MM_GRID + 16]
    mov     x8, #64
    stp     x8, x9, [sp, #MM_THREADS]
    str     x9, [sp, #MM_THREADS + 16]
    ldr     x2, [x19, #G_MV256]
    mov     x20, #4
    add     x21, sp, #MM_PARAMS
    mov     x22, #8
    b       Lenc

    .globl  _gpu_matmul_bf16
    .p2align 2
_gpu_matmul_bf16:
    mov     x7, #128
    mov     x4, #4
    mov     x5, #32
    mov     x6, #G_MB
    b       Lkern2

    .globl  _gpu_matvec_bf16
    .p2align 2
_gpu_matvec_bf16:
    mov     x3, #64
    mov     x4, #4
    mov     x5, #32
    mov     x6, #G_MVB
    b       Lkern

    .globl  _gpu_matmul_fp8
    .p2align 2
_gpu_matmul_fp8:
    mov     x6, #G_MB8
Lmatmul_q:
    mov     x7, #128
    mov     x4, #5
    mov     x5, #32
    b       Lkern2

    .globl  _gpu_matmul_fp4
    .p2align 2
_gpu_matmul_fp4:
    mov     x6, #G_MB4
    b       Lmatmul_q

    .globl  _gpu_matvec_fp8
    .p2align 2
_gpu_matvec_fp8:
    mov     x6, #G_MV8
Lmatvec_q:
    mov     x3, #64
    mov     x4, #5
    mov     x5, #32
    b       Lkern

    .globl  _gpu_matvec_fp4
    .p2align 2
_gpu_matvec_fp4:
    mov     x6, #G_MV4
    b       Lmatvec_q

    .globl  _gpu_matmul_bf16_prompt
    .p2align 2
_gpu_matmul_bf16_prompt:
    mov     x4, #4
    mov     x6, #G_MP
Lmatmul_p:
    mov     x7, #64
    mov     x5, #32
    b       Lkern2

    .globl  _gpu_matmul_fp8_prompt
    .p2align 2
_gpu_matmul_fp8_prompt:
    mov     x4, #5
    mov     x6, #G_MP8
    b       Lmatmul_p

    .globl  _gpu_matmul_fp4_prompt
    .p2align 2
_gpu_matmul_fp4_prompt:
    mov     x4, #5
    mov     x6, #G_MP4
    b       Lmatmul_p

    .globl  _gpu_groupnorm
    .p2align 2
_gpu_groupnorm:
    mov     x3, #1024
    mov     x4, #4
    mov     x5, #12
    mov     x6, #G_GN
    b       Lkern

    .globl  _gpu_conv4
    .p2align 2
_gpu_conv4:
    mov     x3, #256
    mov     x4, #10
    mov     x5, #8
    mov     x6, #G_CV
    b       Lkern

    .globl  _gpu_gdp
    .p2align 2
_gpu_gdp:
    mov     x3, #256
    mov     x4, #6
    mov     x5, #8
    mov     x6, #G_GD
    b       Lkern

    .globl  _gpu_conv4_keys
    .p2align 2
_gpu_conv4_keys:
    mov     x3, #256
    mov     x4, #5
    mov     x5, #8
    mov     x6, #G_CK
    b       Lkern
    .globl  _gpu_seam
    .p2align 2
_gpu_seam:
    mov     x3, #256
    mov     x4, #6
    mov     x5, #12
    mov     x6, #G_SE
    b       Lkern

    .globl  _gpu_barrier
    .p2align 2
_gpu_barrier:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    load_address x19, gpu_state
    ldr     x0, [x19, #G_ENC]
    mov     x2, #1
    msg     S_BARRIER
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .globl  _gpu_commit_wait
    .p2align 2
_gpu_commit_wait:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    bl      _gpu_commit
    ldp     x29, x30, [sp], #16
    b       _gpu_wait

    .globl  _gpu_commit
    .p2align 2
_gpu_commit:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    load_address x19, gpu_state
    ldr     x0, [x19, #G_ENC]
    msg     S_END
    ldr     x0, [x19, #G_CB]
    msg     S_COMMIT
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .globl  _gpu_wait
    .p2align 2
_gpu_wait:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    load_address x19, gpu_state
    ldr     x0, [x19, #G_CB]
    msg     S_WAIT
    ldr     x0, [x19, #G_CB]
    msg     S_ERROR
    cbz     x0, Lcw_pop
    bl      Lerrstr
    mov     x1, x0
    load_address x0, msg_cmdbuf
    bl      Lprint1
    mov     x0, #1
Lcw_pop:
    str     x0, [sp, #24]
    ldr     x0, [x19, #G_POOL]
    bl      _objc_autoreleasePoolPop
    ldr     x0, [sp, #24]
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
