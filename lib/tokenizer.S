#include "lib.h"

#define HDR_SIZE 64
#define HDR_NTOK 0
#define HDR_OFFS 8
#define HDR_BYTES 16
#define HDR_B2T 24
#define HDR_HT 32
#define HDR_MASK 40
#define HDR_ADDED 48
#define HDR_NADDED 56

#define T_NTOK 0
#define T_OFFS 8
#define T_BYTES 16
#define T_B2T 24
#define T_HT 32
#define T_MASK 40
#define T_ADDED 48
#define T_NADDED 56
#define T_ARENA 64
#define T_CAP 72
#define T_FIRST 80
#define T_SIZE 112

#define HT_KEY 0
#define HT_MERGED 8
#define HT_RANK 12
#define HT_ENTRY_SHIFT 4
#define HT_FIB_W0 0x7C15
#define HT_FIB_W1 0x7F4A
#define HT_FIB_W2 0x79B9
#define HT_FIB_W3 0x9E37

#define PATH_MAX_DIR 1000
#define LOAD_FRAME 1040
#define PATH_AT 16
#define ARENA_PAGE_MASK 0x3FFF

    .zerofill __DATA,__bss,tk_state,T_SIZE,3

    .section __TEXT,__cstring,cstring_literals
tok_name:
    .asciz  "/tokenizer.bin"
msg_long:
    .asciz  "error: tokenizer path too long\n"
msg_open:
    .asciz  "error: cannot open %s\n"
msg_map:
    .asciz  "error: cannot map %s\n"
msg_bad:
    .asciz  "error: bad tokenizer file %s\n"
msg_oom:
    .asciz  "error: tokenizer out of memory\n"

    .text

    .globl  _tok_load
    .p2align 4
_tok_load:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x22, x1
    sub     sp, sp, #LOAD_FRAME
    add     x9, sp, #PATH_AT
    mov     x10, #0
Lload_copy:
    ldrb    w11, [x0, x10]
    cbz     w11, Lload_copied
    cmp     x10, #PATH_MAX_DIR
    b.hs    Lload_long
    strb    w11, [x9, x10]
    add     x10, x10, #1
    b       Lload_copy
Lload_copied:
    load_address x11, tok_name
Lload_name:
    ldrb    w12, [x11], #1
    strb    w12, [x9, x10]
    add     x10, x10, #1
    cbnz    w12, Lload_name
    mov     x0, x9
    mov     w1, #SYS_O_RDONLY
    bl      _open
    tbnz    w0, #31, Lload_open_fail
    mov     w19, w0
    mov     x1, #0
    mov     w2, #SYS_SEEK_END
    bl      _lseek
    mov     x20, x0
    cmp     x20, #HDR_SIZE
    b.lt    Lload_bad_close
    mov     x0, #0
    mov     x1, x20
    mov     w2, #SYS_PROT_READ
    mov     w3, #SYS_MAP_PRIVATE
    mov     w4, w19
    mov     x5, #0
    bl      _mmap
    mov     x21, x0
    mov     w0, w19
    bl      _close
    cmn     x21, #1
    b.eq    Lload_map_fail
    ldr     x9, [x21, #HDR_NTOK]
    cmp     x9, x22
    b.ne    Lload_bad
    ldr     x10, [x21, #HDR_ADDED]
    ldr     x11, [x21, #HDR_NADDED]
    add     x10, x10, x11, lsl #2
    cmp     x10, x20
    b.hi    Lload_bad
    load_address x12, tk_state
    str     x9, [x12, #T_NTOK]
    ldr     x9, [x21, #HDR_OFFS]
    add     x9, x9, x21
    str     x9, [x12, #T_OFFS]
    ldr     x9, [x21, #HDR_BYTES]
    add     x9, x9, x21
    str     x9, [x12, #T_BYTES]
    ldr     x9, [x21, #HDR_B2T]
    add     x9, x9, x21
    str     x9, [x12, #T_B2T]
    ldr     x9, [x21, #HDR_HT]
    add     x9, x9, x21
    str     x9, [x12, #T_HT]
    ldr     x9, [x21, #HDR_MASK]
    str     x9, [x12, #T_MASK]
    ldr     x9, [x21, #HDR_ADDED]
    add     x9, x9, x21
    str     x9, [x12, #T_ADDED]
    str     x11, [x12, #T_NADDED]
    add     x13, x12, #T_FIRST
    stp     xzr, xzr, [x13]
    stp     xzr, xzr, [x13, #16]
    ldr     x14, [x12, #T_OFFS]
    ldr     x15, [x12, #T_BYTES]
    mov     x1, #1
Lload_first:
    cbz     x11, Lload_first_done
    sub     x11, x11, #1
    ldr     w16, [x9, x11, lsl #2]
    ldr     w16, [x14, x16, lsl #2]
    ldrb    w16, [x15, x16]
    lsr     x17, x16, #6
    ldr     x0, [x13, x17, lsl #3]
    lsl     x2, x1, x16
    orr     x0, x0, x2
    str     x0, [x13, x17, lsl #3]
    b       Lload_first
Lload_first_done:
    mov     w0, #0
    b       Lload_ret
Lload_long:
    load_address x1, msg_long
    b       Lload_err
Lload_open_fail:
    load_address x1, msg_open
    b       Lload_err
Lload_map_fail:
    load_address x1, msg_map
    b       Lload_err
Lload_bad_close:
    mov     w0, w19
    bl      _close
Lload_bad:
    load_address x1, msg_bad
Lload_err:
    add     x9, sp, #PATH_AT
    str     x9, [sp]
    mov     w0, #FD_STDERR
    bl      _dprintf
    mov     w0, #1
Lload_ret:
    add     sp, sp, #LOAD_FRAME
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

    .globl  _tok_bytes
    .p2align 4
_tok_bytes:
    sxtw    x9, w0
    load_address x10, tk_state
    ldr     x11, [x10, #T_NTOK]
    mov     x0, #0
    cmp     x9, x11
    b.hs    Lbytes_ret
    ldr     x11, [x10, #T_OFFS]
    add     x11, x11, x9, lsl #2
    ldp     w12, w13, [x11]
    ldr     x11, [x10, #T_BYTES]
    add     x11, x11, x12
    str     x11, [x1]
    sub     x0, x13, x12
Lbytes_ret:
    ret

    .globl  _tok_encode
    .p2align 4
_tok_encode:
    stp     x29, x30, [sp, #-112]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, #0
    cmp     x20, #0
    b.le    Lenc_ret
    load_address x26, tk_state
    add     x27, x20, x20, lsl #2
    lsl     x27, x27, #3
    add     x27, x27, #4, lsl #12
    and     x27, x27, #~ARENA_PAGE_MASK
    ldr     x1, [x26, #T_CAP]
    cmp     x27, x1
    b.ls    Lenc_arena_ok
    cbz     x1, Lenc_map
    ldr     x0, [x26, #T_ARENA]
    bl      _munmap
    str     xzr, [x26, #T_CAP]
Lenc_map:
    mov     x0, #0
    mov     x1, x27
    mov     w2, #SYS_PROT_READ_WRITE
    mov     w3, #SYS_MAP_ANON_PRIVATE
    mov     w4, #-1
    mov     x5, #0
    bl      _mmap
    cmn     x0, #1
    b.eq    Lenc_oom
    str     x0, [x26, #T_ARENA]
    str     x27, [x26, #T_CAP]
Lenc_arena_ok:
    mov     x24, #0
    mov     x25, #0
Lenc_scan:
    cmp     x24, x20
    b.hs    Lenc_finish
    ldr     x9, [x26, #T_ADDED]
    ldr     x10, [x26, #T_NADDED]
    ldr     x11, [x26, #T_OFFS]
    ldr     x12, [x26, #T_BYTES]
    add     x13, x19, x24
    sub     x14, x20, x24
    ldrb    w15, [x13]
    lsr     x0, x15, #6
    add     x1, x26, #T_FIRST
    ldr     x1, [x1, x0, lsl #3]
    lsr     x1, x1, x15
    tbz     x1, #0, Lenc_no_added
    mov     x0, #0
Lenc_try:
    cmp     x0, x10
    b.hs    Lenc_no_added
    ldr     w1, [x9, x0, lsl #2]
    add     x2, x11, x1, lsl #2
    ldp     w3, w4, [x2]
    sub     x4, x4, x3
    cmp     x4, x14
    b.hi    Lenc_try_next
    add     x5, x12, x3
    ldrb    w6, [x5]
    cmp     w6, w15
    b.ne    Lenc_try_next
    mov     x6, #1
Lenc_cmp:
    cmp     x6, x4
    b.hs    Lenc_found
    ldrb    w7, [x5, x6]
    ldrb    w8, [x13, x6]
    cmp     w7, w8
    b.ne    Lenc_try_next
    add     x6, x6, #1
    b       Lenc_cmp
Lenc_try_next:
    add     x0, x0, #1
    b       Lenc_try
Lenc_no_added:
    add     x24, x24, #1
    b       Lenc_scan
Lenc_found:
    stp     x1, x4, [sp, #96]
    mov     x0, x25
    mov     x1, x24
    bl      Lsegment
    tbnz    x0, #63, Lenc_fail
    ldp     x1, x4, [sp, #96]
    cmp     x23, x22
    b.ge    Lenc_fail
    str     w1, [x21, x23, lsl #2]
    add     x23, x23, #1
    add     x24, x24, x4
    mov     x25, x24
    b       Lenc_scan
Lenc_finish:
    mov     x0, x25
    mov     x1, x20
    bl      Lsegment
    tbnz    x0, #63, Lenc_fail
Lenc_ret:
    mov     x0, x23
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #112
    ret
Lenc_oom:
    mov     w0, #FD_STDERR
    load_address x1, msg_oom
    bl      _dprintf
Lenc_fail:
    mov     x23, #-1
    b       Lenc_ret

#define input        x0
#define count        x1
#define tokens       x2
#define next_of      x3
#define prev_of      x4
#define merge_table  x5
#define slot_mask    x6
#define fib_mult     x7
#define heap         x8
#define heap_len     x9
#define pos          x10
#define right        x11
#define pair_key     x12
#define slot         x13
#define entry        x14
#define rank         w15
#define merged       w16
#define scratch      x17

    .p2align 4
Lsegment:
    cmp     x1, x0
    b.ls    Lseg_empty
    sub     sp, sp, #32
    str     x30, [sp]
    add     x27, x19, x0
    sub     x28, x1, x0
    mov     x0, x27
    mov     x1, x28
    ldr     x2, [x26, #T_ARENA]
    mov     x3, x28
    bl      _pretok_split
    cmp     x0, #0
    b.le    Lseg_fail
    str     x0, [sp, #8]
    str     xzr, [sp, #16]
Lseg_piece:
    ldr     x3, [sp, #16]
    ldr     x9, [x26, #T_ARENA]
    mov     x10, #0
    cbz     x3, Lseg_first
    sub     x11, x3, #1
    ldr     w10, [x9, x11, lsl #2]
Lseg_first:
    ldr     w11, [x9, x3, lsl #2]
    add     input, x27, x10
    sub     count, x11, x10
    add     tokens, x9, x20, lsl #2
    add     next_of, x9, x20, lsl #3
    add     prev_of, next_of, x20, lsl #2
    add     heap, x9, x20, lsl #4
    ldr     x13, [x26, #T_B2T]
    ldr     merge_table, [x26, #T_HT]
    ldr     slot_mask, [x26, #T_MASK]
    mov     fib_mult, #HT_FIB_W0
    movk    fib_mult, #HT_FIB_W1, lsl #16
    movk    fib_mult, #HT_FIB_W2, lsl #32
    movk    fib_mult, #HT_FIB_W3, lsl #48
    cbz     count, Lseg_next
    mov     right, #0
    mov     pos, #0
Lbpe_bytes:
    ldrb    w12, [input, right]
    add     right, right, #1
    ldr     w12, [x13, x12, lsl #2]
    cmn     w12, #1
    b.eq    Lbpe_byte_next
    str     w12, [tokens, pos, lsl #2]
    add     x14, pos, #1
    str     w14, [next_of, pos, lsl #2]
    sub     w12, w10, #1
    str     w12, [prev_of, pos, lsl #2]
    mov     pos, x14
Lbpe_byte_next:
    cmp     right, count
    b.lo    Lbpe_bytes
    mov     count, pos
    cbz     count, Lseg_next
    mov     heap_len, #0
    mov     pos, #0
Lbpe_seed:
    bl      Lbpe_offer
    add     pos, pos, #1
    cmp     pos, count
    b.lo    Lbpe_seed
Lbpe_pop:
    cbz     heap_len, Lbpe_done
    ldr     pair_key, [heap]
    sub     heap_len, heap_len, #1
    ldr     x0, [heap, heap_len, lsl #3]
    mov     x13, #0
Lbpe_down:
    lsl     x14, x13, #1
    add     x14, x14, #1
    cmp     x14, heap_len
    b.hs    Lbpe_put
    ldr     scratch, [heap, x14, lsl #3]
    add     x15, x14, #1
    cmp     x15, heap_len
    b.hs    Lbpe_child
    ldr     x16, [heap, x15, lsl #3]
    cmp     x16, scratch
    csel    x14, x15, x14, lo
    csel    scratch, x16, scratch, lo
Lbpe_child:
    cmp     scratch, x0
    b.hs    Lbpe_put
    str     scratch, [heap, x13, lsl #3]
    mov     x13, x14
    b       Lbpe_down
Lbpe_put:
    str     x0, [heap, x13, lsl #3]
    mov     w10, w12
    lsr     x0, pair_key, #32
    bl      Lbpe_rank
    cmp     rank, w0
    b.ne    Lbpe_pop
    str     merged, [tokens, pos, lsl #2]
    ldr     w12, [next_of, right, lsl #2]
    str     w12, [next_of, pos, lsl #2]
    str     w1, [next_of, right, lsl #2]
    cmp     x12, count
    b.hs    Lbpe_relink
    str     w10, [prev_of, x12, lsl #2]
Lbpe_relink:
    bl      Lbpe_offer
    cbz     pos, Lbpe_pop
    ldr     w10, [prev_of, pos, lsl #2]
    bl      Lbpe_offer
    b       Lbpe_pop
Lbpe_done:
    mov     pos, #0
    ldr     x4, [x26, #T_NTOK]
Lseg_copy:
    ldr     w12, [tokens, pos, lsl #2]
    cmp     x12, x4
    b.hs    Lseg_expand
    cmp     x23, x22
    b.ge    Lseg_fail
    str     w12, [x21, x23, lsl #2]
    add     x23, x23, #1
Lseg_step:
    ldr     w10, [next_of, pos, lsl #2]
    cmp     pos, count
    b.lo    Lseg_copy
Lseg_next:
    ldr     x3, [sp, #16]
    add     x3, x3, #1
    str     x3, [sp, #16]
    ldr     x9, [sp, #8]
    cmp     x3, x9
    b.lo    Lseg_piece
    mov     x0, #0
    b       Lseg_ret
Lseg_fail:
    mov     x0, #-1
Lseg_ret:
    ldr     x30, [sp]
    add     sp, sp, #32
    ret
Lseg_empty:
    mov     x0, #0
    ret
Lseg_expand:
    ldr     x5, [x26, #T_OFFS]
    add     x5, x5, x12, lsl #2
    ldp     w13, w14, [x5]
    ldr     x5, [x26, #T_BYTES]
    ldr     x6, [x26, #T_B2T]
Lseg_expand_byte:
    cmp     x23, x22
    b.ge    Lseg_fail
    ldrb    w15, [x5, x13]
    ldr     w15, [x6, x15, lsl #2]
    str     w15, [x21, x23, lsl #2]
    add     x23, x23, #1
    add     x13, x13, #1
    cmp     x13, x14
    b.lo    Lseg_expand_byte
    b       Lseg_step

Lbpe_rank:
    mov     rank, #-1
    ldr     w11, [next_of, pos, lsl #2]
    cmp     right, count
    b.hs    Lbpe_rank_ret
    ldr     w12, [tokens, pos, lsl #2]
    ldr     w13, [tokens, right, lsl #2]
    orr     pair_key, x13, x12, lsl #32
    mul     slot, pair_key, fib_mult
    clz     scratch, slot_mask
    lsr     slot, slot, scratch
Lbpe_probe:
    add     entry, merge_table, slot, lsl #HT_ENTRY_SHIFT
    ldr     rank, [entry, #HT_RANK]
    cmn     rank, #1
    b.eq    Lbpe_rank_ret
    ldr     scratch, [entry, #HT_KEY]
    cmp     scratch, pair_key
    b.eq    Lbpe_found
    add     slot, slot, #1
    and     slot, slot, slot_mask
    b       Lbpe_probe
Lbpe_found:
    ldr     merged, [entry, #HT_MERGED]
Lbpe_rank_ret:
    ret

Lbpe_offer:
    mov     x0, x30
    bl      Lbpe_rank
    mov     x30, x0
    cmn     rank, #1
    b.eq    Lbpe_rank_ret
    orr     x0, pos, x15, lsl #32
    mov     x13, heap_len
    add     heap_len, heap_len, #1
Lbpe_up:
    cbz     x13, Lbpe_place
    sub     x14, x13, #1
    lsr     x14, x14, #1
    ldr     scratch, [heap, x14, lsl #3]
    cmp     scratch, x0
    b.ls    Lbpe_place
    str     scratch, [heap, x13, lsl #3]
    mov     x13, x14
    b       Lbpe_up
Lbpe_place:
    str     x0, [heap, x13, lsl #3]
    ret
