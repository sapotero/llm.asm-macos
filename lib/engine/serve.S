#include "defs.h"

#define IBUF_SIZE 65536
#define OBUF_SIZE 65536
#define LBUF_SIZE 256
#define FMT_MAX 256
#define NS_PER_MS 1000000
#define WARM_MS 60000
#define PTHREAD_MUTEX_BYTES 64
#define QOS_UTILITY 0x11
#define WARM_PERIOD_US 500000
#define REQ_FIELDS 10
#define EINTR_CODE 4
#define CH_LF 10
#define CH_SPACE 32
#define CH_C 67
#define CH_M 77

#define S_PLEN 0
#define S_MAX 8
#define S_TEMP 16
#define S_TOPP 20
#define S_TOPK 24
#define S_SEED 32
#define S_PRES 40
#define S_FREQ 44
#define S_LP 48
#define S_MASKED 56
#define S_END 64
#define S_KEPT_N 72
#define S_KEPT_PROMPT 80
#define S_CACHE_N 88
#define S_IPOS 96
#define S_IEND 104
#define S_OLEN 112
#define S_N 128
#define S_CACHED 136
#define S_GEN 144
#define S_T0 152
#define S_T1 160
#define S_LSE 176
#define S_STOP 184
#define S_TPTR 192
#define S_SNAP 200
#define S_SNAP_AT 208
#define S_SNAP_CAP 216
#define S_SNAP_FROM 224
#define S_SNAP_LAST 232
#define S_SNAPS 240
#define SNAP_MAX 64
#ifdef DRAFT_MAX
#define S_LOGITS 256
#define S_DLEFT 264
#define S_DPTR 272
#define S_DSKIP 280
#define S_DFAIL 288
#define S_DHIT 296
#define S_DSENT 304
#define S_DACC 312
#define S_DBASE 320
#define S_SIZE 336
#define CH_ZERO 48
#else
#define S_SIZE 256
#endif

.macro adr_of reg, sym
    adrp    \reg, \sym@PAGE
    add     \reg, \reg, \sym@PAGEOFF
.endm

.macro mov32 reg, val
    movz    \reg, #((\val) & 0xffff)
    movk    \reg, #(((\val) >> 16) & 0xffff), lsl #16
.endm

.macro ofmt fmt
    adr_of  x2, \fmt
    bl      obuf_tail
    ldr     x10, [x28, #S_OLEN]
    add     x10, x10, x0
    str     x10, [x28, #S_OLEN]
.endm

    .zerofill __DATA,__bss,serve_state,S_SIZE,4
    .zerofill __DATA,__bss,warm_mutex,PTHREAD_MUTEX_BYTES,4
    .zerofill __DATA,__bss,warm_until,8,3
    .zerofill __DATA,__bss,warm_tid,8,3
    .zerofill __DATA,__bss,ibuf,IBUF_SIZE,4
    .zerofill __DATA,__bss,obuf,OBUF_SIZE,4
    .zerofill __DATA,__bss,lbuf,LBUF_SIZE,4
    .zerofill __DATA,__bss,counts,(VOCAB * 2),4
    .zerofill __DATA,__bss,mask,MASK_BYTES,4
    .zerofill __DATA,__bss,kept,(MAX_CTX * 4),4
    .zerofill __DATA,__bss,newids,(MAX_CTX * 4),4
    .zerofill __DATA,__bss,lp_ids,(MAX_TOP_LOGPROBS * 4),4
    .zerofill __DATA,__bss,lp_vals,(MAX_TOP_LOGPROBS * 4),4
#ifdef DRAFT_MAX
    .zerofill __DATA,__bss,dblk,((DRAFT_MAX + 1) * 4),4
#endif
#ifdef SNAP_MARK
    .zerofill __DATA,__bss,snap_pos,(SNAP_MAX * 8),4
    .zerofill __DATA,__bss,snap_ptr,(SNAP_MAX * 8),4
#endif

    .section __TEXT,__cstring,cstring_literals
fmt_ready:  .asciz "R\n"
fmt_need:   .asciz "N\n"
fmt_req:    .asciz "G %ld %ld %f %f %ld %llu %f %f %ld %ld%n"
fmt_p:      .asciz "P %ld %ld\n"
fmt_t:      .asciz "T %ld %ld %.6f\n"
fmt_t0:     .asciz "T %ld %ld 0\n"
fmt_a:      .asciz "A %ld %ld %.6f\n"
fmt_e:      .asciz "E %ld %ld %ld %ld %ld %ld\n"
fmt_bad:    .asciz "X bad request line\n"
fmt_long:   .asciz "X prompt does not fit the context\n"
fmt_empty:  .asciz "X empty prompt\n"
fmt_nosnap: .asciz "[asm-llm] serve: cannot map the snapshot region\n"
#ifdef SNAP_MARK
env_snaps:  .asciz "SNAPS"
#endif
#ifdef DRAFT_MAX
fmt_draft:  .asciz "[asm-llm] drafts: %ld of %ld accepted\n"
env_draft:  .asciz "DRAFT"
#endif

    .text

    .p2align 2
sig_handler:
    adr_of  x8, _g_cancel
    mov     w9, #1
    str     w9, [x8]
    ret

    .p2align 2
now_ns:
    mov     w0, #SYS_CLOCK_UPTIME_RAW
    b       _clock_gettime_nsec_np

    .p2align 2
obuf_tail:
    adr_of  x9, obuf
    ldr     x10, [x28, #S_OLEN]
    add     x0, x9, x10
    mov     x1, #FMT_MAX
    b       _snprintf

    .p2align 2
rd_fill:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    ldr     x8, [x28, #S_IPOS]
    ldr     x9, [x28, #S_IEND]
    cmp     x8, x9
    b.lo    Lfill_ok
Lfill_read:
    mov     w0, #FD_STDIN
    adr_of  x1, ibuf
    mov     x2, #IBUF_SIZE
    bl      _read
    cmp     x0, #0
    b.gt    Lfill_got
    b.eq    Lfill_eof
    bl      ___error
    ldr     w8, [x0]
    cmp     w8, #EINTR_CODE
    b.eq    Lfill_read
Lfill_eof:
    mov     w0, #0
    ldp     x29, x30, [sp], #16
    ret
Lfill_got:
    str     xzr, [x28, #S_IPOS]
    str     x0, [x28, #S_IEND]
Lfill_ok:
    mov     w0, #1
    ldp     x29, x30, [sp], #16
    ret

    .p2align 2
warm_thread:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     w0, #QOS_UTILITY
    mov     w1, #0
    bl      _pthread_set_qos_class_self_np
Lwarm_sleep:
    mov32   w0, WARM_PERIOD_US
    bl      _usleep
    bl      now_ns
    adr_of  x8, warm_until
    ldr     x8, [x8]
    cmp     x0, x8
    b.hs    Lwarm_sleep
    adr_of  x0, warm_mutex
    bl      _pthread_mutex_lock
    bl      _gpu_begin
    bl      _gpu_commit_wait
    adr_of  x0, warm_mutex
    bl      _pthread_mutex_unlock
    b       Lwarm_sleep

    .p2align 2
rd_line:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, #0
    adr_of  x20, lbuf
Lline_next:
    bl      rd_fill
    cbz     w0, Lline_eof
    ldr     x8, [x28, #S_IPOS]
    adr_of  x9, ibuf
    ldrb    w10, [x9, x8]
    add     x8, x8, #1
    str     x8, [x28, #S_IPOS]
    cmp     w10, #CH_LF
    b.eq    Lline_done
    cmp     x19, #(LBUF_SIZE - 1)
    b.hs    Lline_next
    strb    w10, [x20, x19]
    add     x19, x19, #1
    b       Lline_next
Lline_done:
    strb    wzr, [x20, x19]
    mov     x0, x19
    b       Lline_ret
Lline_eof:
    mov     x0, #-1
Lline_ret:
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .p2align 2
rd_bytes:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, x0
    mov     x20, x1
Lbytes_next:
    cbz     x20, Lbytes_ok
    bl      rd_fill
    cbz     w0, Lbytes_ret
    ldr     x8, [x28, #S_IPOS]
    ldr     x9, [x28, #S_IEND]
    sub     x21, x9, x8
    cmp     x21, x20
    csel    x21, x21, x20, lo
    mov     x0, x19
    adr_of  x1, ibuf
    add     x1, x1, x8
    mov     x2, x21
    bl      _memcpy
    ldr     x8, [x28, #S_IPOS]
    add     x8, x8, x21
    str     x8, [x28, #S_IPOS]
    add     x19, x19, x21
    sub     x20, x20, x21
    b       Lbytes_next
Lbytes_ok:
    mov     w0, #1
Lbytes_ret:
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

    .p2align 2
oput:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    mov     x19, x1
    mov     x2, x1
    mov     x1, x0
    adr_of  x9, obuf
    ldr     x10, [x28, #S_OLEN]
    add     x0, x9, x10
    bl      _memcpy
    ldr     x10, [x28, #S_OLEN]
    add     x10, x10, x19
    str     x10, [x28, #S_OLEN]
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .p2align 2
oflush:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    adr_of  x19, obuf
    ldr     x20, [x28, #S_OLEN]
Lflush_next:
    cbz     x20, Lflush_done
    mov     w0, #FD_STDOUT
    mov     x1, x19
    mov     x2, x20
    bl      _write
    cmp     x0, #0
    b.gt    Lflush_adv
    bl      ___error
    ldr     w8, [x0]
    cmp     w8, #EINTR_CODE
    b.eq    Lflush_next
    b       Lflush_done
Lflush_adv:
    add     x19, x19, x0
    sub     x20, x20, x0
    b       Lflush_next
Lflush_done:
    str     xzr, [x28, #S_OLEN]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .p2align 2
emit:
    sub     sp, sp, #64
    stp     x29, x30, [sp, #48]
    add     x29, sp, #48
    stp     x19, x20, [sp, #32]
    str     d8, [sp, #24]
    mov     x19, x0
    mov     x20, x1
    fmov    s8, s0
    mov     w0, w19
    add     x1, x28, #S_TPTR
    bl      _tok_bytes
    str     x19, [sp]
    str     x0, [sp, #8]
    fcvt    d0, s8
    str     d0, [sp, #16]
    mov     x2, x20
    bl      obuf_tail
    ldr     x10, [x28, #S_OLEN]
    add     x10, x10, x0
    str     x10, [x28, #S_OLEN]
    ldr     x0, [x28, #S_TPTR]
    ldr     x1, [sp, #8]
    bl      oput
    ldr     d8, [sp, #24]
    ldp     x19, x20, [sp, #32]
    ldp     x29, x30, [sp, #48]
    add     sp, sp, #64
    ret

    .globl  _serve_main
    .p2align 4
_serve_main:
    sub     sp, sp, #192
    stp     x29, x30, [sp, #176]
    add     x29, sp, #176
    stp     x19, x20, [sp, #96]
    stp     x21, x22, [sp, #112]
    stp     x23, x24, [sp, #128]
    stp     x25, x26, [sp, #144]
    stp     x27, x28, [sp, #160]
    adr_of  x28, serve_state
    adr_of  x27, _g_ctx
    adr_of  x26, kept
    ldr     x23, [x27, #CTX_CTX]
    mov32   x8, MAX_CTX
    cmp     x23, x8
    csel    x23, x23, x8, ls
    mov     w0, #SYS_SIGUSR1
    adr     x1, sig_handler
    bl      _signal
#if SLIDE_REGION
#ifdef SNAP_MARK
    adr_of  x0, env_snaps
    bl      _getenv
    mov     x19, #SNAP_SLOTS
    cbz     x0, Lsnap_cap
    mov     x1, #0
    mov     w2, #10
    bl      _strtol
    mov     x19, x0
Lsnap_cap:
    cmp     x19, #1
    csinc   x19, x19, xzr, ge
    cmp     x19, #SNAP_MAX
    mov     x8, #SNAP_MAX
    csel    x19, x19, x8, lo
    str     x19, [x28, #S_SNAP_CAP]
#endif
    mov     x0, #0
    mov32   x1, (2 * SLIDE_REGION)
#ifdef SNAP_MARK
    mul     x1, x1, x19
#endif
    mov     w2, #SYS_PROT_READ_WRITE
    mov     w3, #SYS_MAP_ANON_PRIVATE
    mov     w4, #-1
    mov     x5, #0
    bl      _mmap
    cmn     x0, #1
    b.ne    Lsnap_ok
    mov     w0, #FD_STDERR
    adr_of  x1, fmt_nosnap
    bl      _dprintf
    mov     w0, #1
    bl      _exit
Lsnap_ok:
#ifdef SNAP_MARK
    adr_of  x8, snap_ptr
    mov32   x9, (2 * SLIDE_REGION)
Lsnap_fill:
    sub     x19, x19, #1
    madd    x10, x19, x9, x0
    str     x10, [x8, x19, lsl #3]
    cbnz    x19, Lsnap_fill
#else
    str     x0, [x28, #S_SNAP]
#endif
#endif
    adr_of  x0, warm_mutex
    mov     x1, #0
    bl      _pthread_mutex_init
    adr_of  x0, warm_mutex
    bl      _pthread_mutex_lock
    mov     x0, #GPU_MIN_BLOCK
    bl      _model_block_len
    cmp     x0, #GPU_MIN_BLOCK
    b.ne    Lready
    adr_of  x0, warm_tid
    mov     x1, #0
    adr     x2, warm_thread
    mov     x3, #0
    bl      _pthread_create
Lready:
#ifdef DRAFT_MAX
    adr_of  x0, env_draft
    bl      _getenv
    cbz     x0, Ldraft_on
    ldrb    w8, [x0]
    cmp     w8, #CH_ZERO
    b.eq    Ldraft_off
Ldraft_on:
    bl      _model_block_logits
    str     x0, [x28, #S_DBASE]
Ldraft_off:
#endif
    ofmt    fmt_ready
    bl      oflush

Lreq:
    bl      now_ns
    mov     x8, #WARM_MS
    mov32   x9, NS_PER_MS
    madd    x0, x8, x9, x0
    adr_of  x8, warm_until
    str     x0, [x8]
    adr_of  x0, warm_mutex
    bl      _pthread_mutex_unlock
Lidle:
    bl      rd_line
    tbnz    x0, #63, Lexit
    cmp     x0, #1
    b.ne    Lparse
    adr_of  x9, lbuf
    ldrb    w10, [x9]
    cmp     w10, #CH_C
    b.eq    Lidle
Lparse:
    adr_of  x0, warm_mutex
    bl      _pthread_mutex_lock
    str     wzr, [x28, #S_END]
    add     x8, x28, #S_PLEN
    add     x9, x28, #S_MAX
    stp     x8, x9, [sp]
    add     x8, x28, #S_TEMP
    add     x9, x28, #S_TOPP
    stp     x8, x9, [sp, #16]
    add     x8, x28, #S_TOPK
    add     x9, x28, #S_SEED
    stp     x8, x9, [sp, #32]
    add     x8, x28, #S_PRES
    add     x9, x28, #S_FREQ
    stp     x8, x9, [sp, #48]
    add     x8, x28, #S_LP
    add     x9, x28, #S_MASKED
    stp     x8, x9, [sp, #64]
    add     x8, x28, #S_END
    str     x8, [sp, #80]
    adr_of  x0, lbuf
    adr_of  x1, fmt_req
    bl      _sscanf
    cmp     w0, #REQ_FIELDS
    b.ne    Lbad
    ldrsw   x8, [x28, #S_END]
    adr_of  x9, lbuf
    ldrb    w10, [x9, x8]
    cbnz    w10, Lbad
    ldr     x8, [x28, #S_PLEN]
    tbnz    x8, #63, Lbad
    ldr     x8, [x28, #S_MAX]
    tbnz    x8, #63, Lbad
    ldr     x8, [x28, #S_SEED]
    cmp     x8, #0
    csinc   x8, x8, xzr, ne
    str     x8, [x28, #S_SEED]
    ldr     x8, [x28, #S_LP]
    cmn     x8, #1
    b.lt    Lbad
    cmp     x8, #MAX_TOP_LOGPROBS
    b.gt    Lbad
    ldr     x8, [x28, #S_MASKED]
    cmp     x8, #1
    b.hi    Lbad

    ldr     x0, [x28, #S_PLEN]
    add     x0, x0, #1
    bl      _malloc
    mov     x19, x0
    ldr     x1, [x28, #S_PLEN]
    bl      rd_bytes
    cbz     w0, Lexit
    adr_of  x8, _g_cancel
    str     wzr, [x8]
    str     xzr, [x28, #S_GEN]
#ifdef DRAFT_MAX
    ldr     x8, [x27, #CTX_LOGITS]
    stp     x8, xzr, [x28, #S_LOGITS]
    stp     xzr, xzr, [x28, #S_DSKIP]
    stp     xzr, xzr, [x28, #S_DSENT]
#endif
    mov     x0, x19
    ldr     x1, [x28, #S_PLEN]
    adr_of  x2, newids
    mov     x3, x23
    bl      _tok_encode
    mov     x25, x0
    mov     x0, x19
    bl      _free
    cmp     x25, #0
    b.eq    Lempty
    b.lt    Llong
    cmp     x25, x23
    b.hs    Llong
    str     x25, [x28, #S_N]

#ifdef SNAP_MARK
    ldr     x8, [x28, #S_KEPT_N]
    cmp     x8, x25
    csel    x8, x8, x25, lo
    adr_of  x9, newids
    mov     x21, #0
Llcp:
    cmp     x21, x8
    b.hs    Llcp_done
    ldr     w10, [x9, x21, lsl #2]
    ldr     w11, [x26, x21, lsl #2]
    cmp     w10, w11
    b.ne    Llcp_done
    add     x21, x21, #1
    b       Llcp
Llcp_done:
    ldr     x24, [x28, #S_CACHE_N]
    cmp     x24, x21
    csel    x24, x24, xzr, ls
    sub     x8, x25, #1
    cmp     x21, x8
    csel    x8, x21, x8, lo
    ldr     x9, [x28, #S_SNAPS]
    adr_of  x10, snap_pos
Lsnap_pop:
    cbz     x9, Lsnap_kept
    sub     x11, x9, #1
    ldr     x12, [x10, x11, lsl #3]
    cmp     x12, x8
    b.ls    Lsnap_kept
    mov     x9, x11
    b       Lsnap_pop
Lsnap_kept:
    str     x9, [x28, #S_SNAPS]
    cbz     x9, Lsnap_live
    cmp     x12, x24
    b.ls    Lsnap_live
    mov     x24, x12
    adr_of  x10, snap_ptr
    sub     x9, x9, #1
    ldr     x19, [x10, x9, lsl #3]
    ldr     x0, [x27, #CTX_K_SLIDE]
    mov     x1, x19
    mov32   x2, SLIDE_REGION
    bl      _memcpy
    ldr     x0, [x27, #CTX_V_SLIDE]
    mov32   x2, SLIDE_REGION
    add     x1, x19, x2
    bl      _memcpy
Lsnap_live:
    str     x24, [x28, #S_CACHE_N]
    mov     x22, x24
#else
    mov     x24, #0
    mov     x22, #0
    ldr     x21, [x28, #S_KEPT_N]
    cbz     x21, Lcase2
    cmp     x25, x21
    b.lo    Lcase2
    adr_of  x0, newids
    mov     x1, x26
    lsl     x2, x21, #2
    bl      _memcmp
    cbnz    w0, Lcase2
    mov     x22, x21
    ldr     x24, [x28, #S_CACHE_N]
    b       Lstart
Lcase2:
    ldr     x21, [x28, #S_KEPT_PROMPT]
    cbz     x21, Lstart
    cmp     x25, x21
    b.lo    Lstart
    adr_of  x0, newids
    mov     x1, x26
    lsl     x2, x21, #2
    bl      _memcmp
    cbnz    w0, Lstart
#if SLIDE_REGION
    ldr     x0, [x27, #CTX_K_SLIDE]
    ldr     x1, [x28, #S_SNAP]
    mov32   x2, SLIDE_REGION
    bl      _memcpy
    ldr     x0, [x27, #CTX_V_SLIDE]
    ldr     x1, [x28, #S_SNAP]
    mov32   x2, SLIDE_REGION
    add     x1, x1, x2
    bl      _memcpy
#endif
    mov     x22, x21
    mov     x24, x21
#endif
Lstart:
    sub     x8, x25, #1
    cmp     x24, x8
    csel    x24, x24, x8, lo
    str     x22, [x28, #S_CACHED]
    mov     x0, x26
    adr_of  x1, newids
    lsl     x2, x25, #2
    bl      _memcpy
    str     x25, [x28, #S_KEPT_N]
#ifdef SNAP_MARK
    ldr     x9, [x28, #S_SNAP_CAP]
    subs    x9, x9, #1
    csinc   x9, x9, xzr, ne
    mov     x10, x25
    sub     x8, x25, #1
Ltail:
    cmp     x8, x24
    b.ls    Ltail_done
    sub     x11, x8, #1
    ldr     w12, [x26, x11, lsl #2]
    cmp     w12, #SNAP_MARK
    b.ne    Ltail_next
    mov     x10, x8
    subs    x9, x9, #1
    b.eq    Ltail_done
Ltail_next:
    sub     x8, x8, #1
    b       Ltail
Ltail_done:
    mov     x11, #0
    cmp     x10, x25
    b.ne    Ltail_set
    subs    x11, x25, #SNAP_TAIL
    csel    x11, x11, xzr, hi
    mov     x10, x11
Ltail_set:
    stp     x10, x11, [x28, #S_SNAP_FROM]
#endif
    stp     x25, x22, [sp]
    ofmt    fmt_p
    bl      oflush
    bl      now_ns
    str     x0, [x28, #S_T0]
Lprefill:
    adr_of  x8, _g_cancel
    ldr     w8, [x8]
    cbnz    w8, Lcancel_pre
#ifdef SNAP_MARK
    ldp     x9, x11, [x28, #S_SNAP_FROM]
    ldr     x10, [x28, #S_SNAPS]
    add     x8, x24, #1
    cbz     x10, Lmark
    cmp     x8, x9
    csel    x8, x8, x9, hi
Lmark:
    cmp     x8, x25
    b.hs    Lmark_done
    cmp     x8, x11
    b.eq    Lmark_done
    sub     x9, x8, #1
    ldr     w10, [x26, x9, lsl #2]
    cmp     w10, #SNAP_MARK
    b.eq    Lmark_done
    add     x8, x8, #1
    b       Lmark
Lmark_done:
    str     x8, [x28, #S_SNAP_AT]
    sub     x0, x8, x24
#else
    sub     x0, x25, x24
#endif
    bl      _model_block_len
    mov     x1, x0
    add     x0, x26, x24, lsl #2
    mov     x2, x24
    add     x24, x24, x1
    cmp     x24, x25
    cset    x3, eq
    bl      _model_forward_block
    cbnz    w0, Lcancel_pre
    str     x24, [x28, #S_CACHE_N]
#ifdef SNAP_MARK
    ldr     x8, [x28, #S_SNAP_AT]
    cmp     x24, x8
    ccmp    x24, x25, #2, eq
    b.hs    Lsnap_done
    ldr     x9, [x28, #S_SNAPS]
    ldr     x10, [x28, #S_SNAP_CAP]
    adr_of  x11, snap_pos
    adr_of  x12, snap_ptr
    cmp     x9, x10
    b.lo    Lsnap_put
    cmp     x10, #1
    cset    x13, hi
    ldr     x14, [x12, x13, lsl #3]
Lsnap_shift:
    add     x15, x13, #1
    cmp     x15, x9
    b.hs    Lsnap_shifted
    ldr     x16, [x11, x15, lsl #3]
    str     x16, [x11, x13, lsl #3]
    ldr     x16, [x12, x15, lsl #3]
    str     x16, [x12, x13, lsl #3]
    mov     x13, x15
    b       Lsnap_shift
Lsnap_shifted:
    sub     x9, x9, #1
    str     x14, [x12, x9, lsl #3]
Lsnap_put:
    str     x24, [x11, x9, lsl #3]
    ldr     x19, [x12, x9, lsl #3]
    add     x9, x9, #1
    str     x9, [x28, #S_SNAPS]
    mov     x0, x19
    ldr     x1, [x27, #CTX_K_SLIDE]
    mov32   x2, SLIDE_REGION
    bl      _memcpy
    mov32   x2, SLIDE_REGION
    add     x0, x19, x2
    ldr     x1, [x27, #CTX_V_SLIDE]
    bl      _memcpy
Lsnap_done:
    cmp     x24, x25
    b.lo    Lprefill
#else
    cmp     x24, x25
    b.lo    Lprefill
#if SLIDE_REGION
    ldr     x0, [x28, #S_SNAP]
    ldr     x1, [x27, #CTX_K_SLIDE]
    mov32   x2, SLIDE_REGION
    bl      _memcpy
    ldr     x0, [x28, #S_SNAP]
    mov32   x2, SLIDE_REGION
    add     x0, x0, x2
    ldr     x1, [x27, #CTX_V_SLIDE]
    bl      _memcpy
#endif
    str     x25, [x28, #S_KEPT_PROMPT]
#endif
    bl      now_ns
    str     x0, [x28, #S_T1]

    adr_of  x0, counts
    mov32   x1, (VOCAB * 2)
    bl      _bzero
    ldr     x8, [x28, #S_MASKED]
    cbz     x8, Ldecode
    adr_of  x0, mask
    mov     w1, #0xff
    mov     x2, #MASK_BYTES
    bl      _memset
Ldecode:
    ldr     x8, [x28, #S_GEN]
    ldr     x9, [x28, #S_MAX]
    cmp     x8, x9
    b.hs    Lstop0
    ldr     x8, [x28, #S_MASKED]
    cbz     x8, Lsample
    ofmt    fmt_need
    bl      oflush
    bl      rd_line
    tbnz    x0, #63, Lexit
    adr_of  x19, lbuf
    ldrb    w8, [x19]
    cmp     w8, #CH_M
    b.ne    Lcancel
    ldrb    w8, [x19, #1]
    cmp     w8, #CH_SPACE
    b.ne    Lcancel
    add     x0, x19, #2
    mov     x1, #0
    mov     w2, #10
    bl      _strtol
    cbz     x0, Lsample
    mov     x8, #MASK_BYTES
    cmp     x0, x8
    b.ne    Lcancel
    mov     x1, x0
    adr_of  x0, mask
    bl      rd_bytes
    cbz     w0, Lexit
Lsample:
#ifdef DRAFT_MAX
    ldr     x19, [x28, #S_LOGITS]
#else
    ldr     x19, [x27, #CTX_LOGITS]
#endif
    mov     x0, x19
    adr_of  x1, counts
    mov32   x2, VOCAB
    ldr     s0, [x28, #S_PRES]
    ldr     s1, [x28, #S_FREQ]
    bl      _apply_penalties
    ldr     x8, [x28, #S_MASKED]
    cbz     x8, Llogprobs
    mov     x0, x19
    adr_of  x1, mask
    mov32   x2, VOCAB
    bl      _apply_mask
Llogprobs:
    ldr     x21, [x28, #S_LP]
    tbnz    x21, #63, Lpick
    mov     x0, x19
    mov32   x1, VOCAB
    mov     x2, x21
    adr_of  x3, lp_ids
    adr_of  x4, lp_vals
    bl      _top_logprobs
    str     s0, [x28, #S_LSE]
Lpick:
    mov     x0, x19
    mov32   x1, VOCAB
    ldr     s0, [x28, #S_TEMP]
    ldr     s1, [x28, #S_TOPP]
    ldr     x2, [x28, #S_TOPK]
    add     x3, x28, #S_SEED
    bl      _sample_token
    sxtw    x20, w0
    mov32   x8, STOP_BASE
    sub     x8, x20, x8
    cmp     x8, #STOP_SPAN
    b.hi    Lnot_stop
    mov32   x9, STOP_MASK
    lsr     x9, x9, x8
    tbnz    x9, #0, Lstop_tok
Lnot_stop:
    adr_of  x1, fmt_t0
    tbnz    x21, #63, Lemit_t
    adr_of  x1, fmt_t
    ldr     s0, [x19, x20, lsl #2]
    ldr     s1, [x28, #S_LSE]
    fsub    s0, s0, s1
Lemit_t:
    mov     x0, x20
    bl      emit
    mov     x22, #0
Lalts:
    cmp     x22, x21
    b.ge    Lalts_done
    adr_of  x8, lp_ids
    ldrsw   x0, [x8, x22, lsl #2]
    adr_of  x8, lp_vals
    ldr     s0, [x8, x22, lsl #2]
    adr_of  x1, fmt_a
    bl      emit
    add     x22, x22, #1
    b       Lalts
Lalts_done:
    bl      oflush
    ldr     x8, [x28, #S_KEPT_N]
    str     w20, [x26, x8, lsl #2]
    add     x8, x8, #1
    str     x8, [x28, #S_KEPT_N]
    adr_of  x9, counts
    ldrh    w10, [x9, x20, lsl #1]
    mov     w11, #0xffff
    cmp     w10, w11
    cinc    w10, w10, ne
    strh    w10, [x9, x20, lsl #1]
    ldr     x9, [x28, #S_GEN]
    add     x9, x9, #1
    str     x9, [x28, #S_GEN]
    ldr     x10, [x28, #S_MAX]
    cmp     x9, x10
    b.hs    Lstop0
    cmp     x8, x23
    b.hs    Lstop0
    adr_of  x9, _g_cancel
    ldr     w9, [x9]
    cbnz    w9, Lcancel
#ifdef DRAFT_MAX
    ldr     x9, [x28, #S_DLEFT]
    cbz     x9, Ldraft_find
    sub     x9, x9, #1
    str     x9, [x28, #S_DLEFT]
    ldr     x10, [x28, #S_DPTR]
    ldrsw   x11, [x10], #4
    str     x10, [x28, #S_DPTR]
    cmp     x11, x20
    b.ne    Ldraft_miss
    ldr     x10, [x28, #S_LOGITS]
    mov32   x11, (VOCAB * 4)
    add     x10, x10, x11
    str     x10, [x28, #S_LOGITS]
    ldr     x10, [x28, #S_DACC]
    add     x10, x10, #1
    str     x10, [x28, #S_DACC]
    mov     x10, #1
    stp     xzr, x10, [x28, #S_DFAIL]
    b       Lcached
Ldraft_miss:
    str     xzr, [x28, #S_DLEFT]
    ldp     x9, x10, [x28, #S_DFAIL]
    cbnz    x10, Ldraft_find
    cmp     x9, #DRAFT_FAIL_MAX
    cinc    x9, x9, lo
    str     x9, [x28, #S_DFAIL]
    mov     x10, #DRAFT_BACKOFF
    lsl     x10, x10, x9
    str     x10, [x28, #S_DSKIP]
Ldraft_find:
    ldr     x9, [x28, #S_DBASE]
    cbz     x9, Lsingle
    ldr     x9, [x28, #S_MASKED]
    cbnz    x9, Lsingle
    ldr     x9, [x28, #S_DSKIP]
    cbz     x9, Ldraft_scan
    sub     x9, x9, #1
    str     x9, [x28, #S_DSKIP]
    b       Lsingle
Ldraft_scan:
    ldr     x9, [x28, #S_MAX]
    ldr     x10, [x28, #S_GEN]
    sub     x9, x9, x10
    sub     x9, x9, #1
    sub     x10, x23, x8
    cmp     x9, x10
    csel    x9, x9, x10, lo
    mov     x10, #DRAFT_MAX
    cmp     x9, x10
    csel    x12, x9, x10, lo
    cbz     x12, Lsingle
    mov     x13, #(DRAFT_MIN_MATCH - 1)
    mov     x14, #0
    add     x16, x26, x8, lsl #2
    sub     x15, x8, #1
Ldraft_end:
    cbz     x15, Ldraft_pick
    mov     x9, #0
    add     x17, x26, x15, lsl #2
Ldraft_cmp:
    cmp     x9, x15
    b.hs    Ldraft_len
    cmp     x9, #DRAFT_MAX_MATCH
    b.hs    Ldraft_len
    mvn     x10, x9
    ldr     w11, [x17, x10, lsl #2]
    ldr     w10, [x16, x10, lsl #2]
    cmp     w10, w11
    b.ne    Ldraft_len
    add     x9, x9, #1
    b       Ldraft_cmp
Ldraft_len:
    cmp     x9, x13
    b.ls    Ldraft_prev
    mov     x13, x9
    mov     x14, x15
    cmp     x9, #DRAFT_MAX_MATCH
    b.hs    Ldraft_pick
Ldraft_prev:
    sub     x15, x15, #1
    b       Ldraft_end
Ldraft_pick:
    cbz     x14, Lsingle
    sub     x9, x8, x14
    cmp     x12, x9
    csel    x12, x12, x9, lo
    adr_of  x10, dblk
    str     w20, [x10]
    add     x11, x26, x14, lsl #2
    mov     x9, #0
Ldraft_copy:
    ldr     w15, [x11, x9, lsl #2]
    add     x9, x9, #1
    str     w15, [x10, x9, lsl #2]
    cmp     x9, x12
    b.lo    Ldraft_copy
    add     x11, x10, #4
    stp     x12, x11, [x28, #S_DLEFT]
    str     xzr, [x28, #S_DHIT]
    ldr     x9, [x28, #S_DSENT]
    add     x9, x9, x12
    str     x9, [x28, #S_DSENT]
    ldr     x9, [x28, #S_DBASE]
    str     x9, [x28, #S_LOGITS]
    mov     x0, x10
    add     x1, x12, #1
    sub     x2, x8, #1
    mov     x3, #2
    bl      _model_forward_block
    b       Lcached
Lsingle:
    ldr     x9, [x27, #CTX_LOGITS]
    str     x9, [x28, #S_LOGITS]
#endif
    mov     x0, x20
    sub     x1, x8, #1
    mov     x2, #1
    bl      _model_forward
#ifdef DRAFT_MAX
Lcached:
#endif
    ldr     x8, [x28, #S_KEPT_N]
    str     x8, [x28, #S_CACHE_N]
    b       Ldecode

Lstop_tok:
    str     x20, [x28, #S_STOP]
    b       Lend
Lstop0:
    str     xzr, [x28, #S_STOP]
    b       Lend
Lcancel_pre:
    bl      now_ns
    str     x0, [x28, #S_T1]
#ifdef SNAP_MARK
    ldr     x8, [x28, #S_CACHE_N]
    str     x8, [x28, #S_KEPT_N]
#else
    str     xzr, [x28, #S_KEPT_N]
#endif
    str     xzr, [x28, #S_CACHE_N]
#ifndef SNAP_MARK
    ldr     x8, [x28, #S_KEPT_PROMPT]
    cmp     x22, x8
    csel    x8, x8, xzr, hs
    str     x8, [x28, #S_KEPT_PROMPT]
#endif
Lcancel:
    mov     x8, #-1
    str     x8, [x28, #S_STOP]
Lend:
    bl      now_ns
    ldp     x9, x10, [x28, #S_T0]
    sub     x11, x0, x10
    sub     x10, x10, x9
    mov32   x12, NS_PER_MS
    udiv    x10, x10, x12
    udiv    x11, x11, x12
    ldr     x8, [x28, #S_STOP]
    ldr     x9, [x28, #S_N]
    stp     x8, x9, [sp]
    ldr     x8, [x28, #S_CACHED]
    ldr     x9, [x28, #S_GEN]
    stp     x8, x9, [sp, #16]
    stp     x10, x11, [sp, #32]
    ofmt    fmt_e
    bl      oflush
#ifdef DRAFT_MAX
    ldp     x9, x8, [x28, #S_DSENT]
    cbz     x9, Lreq
    stp     x8, x9, [sp]
    mov     w0, #FD_STDERR
    adr_of  x1, fmt_draft
    bl      _dprintf
#endif
    b       Lreq

Lbad:
    ofmt    fmt_bad
    b       Lerr
Llong:
    ofmt    fmt_long
    b       Lerr
Lempty:
    ofmt    fmt_empty
Lerr:
    bl      oflush
    b       Lreq

Lexit:
    ldp     x27, x28, [sp, #160]
    ldp     x25, x26, [sp, #144]
    ldp     x23, x24, [sp, #128]
    ldp     x21, x22, [sp, #112]
    ldp     x19, x20, [sp, #96]
    ldp     x29, x30, [sp, #176]
    add     sp, sp, #192
    ret
