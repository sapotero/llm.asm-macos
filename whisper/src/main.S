#include "defs.h"

#define FLAG_BOOL 0
#define FLAG_STRING 1
#define FLAG_HELP 2
#define FLAG_ENTRY 24

#define OPT_MODEL 0
#define OPT_LANGS 8
#define OPT_DUMP 16
#define OPT_PROFILE 24
#define OPT_SERVE 32
#define OPT_FRAMES 40
#define OPT_MARGIN 48
#define OPT_MIN 56
#define OPT_SIZE 64

#define VARARGS 0
#define LOCAL_N 88
#define LOCAL_RUSAGE 96
#define RUSAGE_MAXRSS 32
#define LOCALS 240

#define LINE_MAX 512
#define LANGS_MAX 448
#define TEXT_MAX 65536
#define PROFILE_RUNS 4
#define SAMPLE_RATE 16000
#define WAV_HEADER 12
#define WAV_FMT_LEN 16
#define TAG_RIFF 0x46464952
#define TAG_WAVE 0x45564157
#define TAG_FMT 0x20746d66
#define TAG_DATA 0x61746164
#define FMT_PCM_MONO 0x00010001
#define FMT_BITS_AT 14
#define CH_SPACE 32

.zerofill __DATA,__bss,opts,OPT_SIZE,3
.zerofill __DATA,__bss,best_ns,T_SLOTS * 8,3
.zerofill __DATA,__bss,allowed,N_LANGS,3
.zerofill __DATA,__bss,line_buf,LINE_MAX,3
.zerofill __DATA,__bss,langs_buf,LANGS_MAX,3
.zerofill __DATA,__bss,text_buf,TEXT_MAX,3
.zerofill __DATA,__bss,logits_buf,N_VOCAB * 4,3
.zerofill __DATA,__bss,pcm_buf,N_SAMPLES * 2,3

    .section __DATA,__const
    .p2align 3
flag_table:
    .quad   flag_model, OPT_MODEL, FLAG_STRING
    .quad   flag_langs, OPT_LANGS, FLAG_STRING
    .quad   flag_dump, OPT_DUMP, FLAG_STRING
    .quad   flag_profile, OPT_PROFILE, FLAG_BOOL
    .quad   flag_serve, OPT_SERVE, FLAG_BOOL
    .quad   flag_frames, OPT_FRAMES, FLAG_STRING
    .quad   flag_margin, OPT_MARGIN, FLAG_STRING
    .quad   flag_min, OPT_MIN, FLAG_STRING
    .quad   flag_help_short, 0, FLAG_HELP
    .quad   flag_help_long, 0, FLAG_HELP
    .quad   0

    .section __TEXT,__const
    .p2align 3
ns_to_ms:
    .double 1e-6
sample_period:
    .double 6.25e-5
bytes_to_mb:
    .double 9.5367431640625e-7

    .section __TEXT,__cstring
flag_model:         .asciz "-m"
flag_langs:         .asciz "-l"
flag_dump:          .asciz "--dump-logits"
flag_profile:       .asciz "--profile"
flag_serve:         .asciz "--serve-stdio"
flag_frames:        .asciz "--frames"
flag_margin:        .asciz "--frames-margin"
flag_min:           .asciz "--frames-min"
env_frames:         .asciz "WHISPER_FRAMES"
env_margin:         .asciz "WHISPER_FRAMES_MARGIN"
env_min:            .asciz "WHISPER_FRAMES_MIN"
word_auto:          .asciz "auto"
flag_help_short:    .asciz "-h"
flag_help_long:     .asciz "--help"
default_model:      .asciz DEFAULT_MODEL
mode_write_binary:  .asciz "wb"
newline:            .asciz "\n"
fmt_error:          .asciz "error: %s\n"
fmt_error_file:     .asciz "error: %s: %s\n"
fmt_result:         .asciz "language: %s\ntext: "
fmt_profile:        .asciz "profile %s (%.1f s, %ld frames, %ld tokens): mel %.1f ms, encoder %.1f, cross kv %.1f, language %.1f, decode %.1f (%.2f per token), total %.1f\n"
fmt_rss:            .asciz "peak rss %.0f MB\n"
fmt_ready:          .asciz "R\n"
fmt_request:        .asciz "T %ld %447s"
fmt_reply:          .asciz "O %s %ld"
fmt_id:             .asciz " %u"
fmt_bad:            .asciz "X bad request line\n"
fmt_bad_langs:      .asciz "X unknown language code\n"
fmt_failed:         .asciz "X transcription failed\n"
error_load:         .asciz "cannot load the model"
error_langs:        .asciz "unknown language code in -l"
error_run:          .asciz "transcription failed"
error_frames:       .asciz "--frames takes auto or 1 to 1500, --frames-margin 0 to 1500, --frames-min 1 to 1500"
error_wav:          .asciz "not a 16 kHz mono s16 WAV file"
error_dump:         .asciz "cannot write the --dump-logits file"
usage:
    .ascii  "usage: asm-whisper [options] FILE.wav...\n"
    .ascii  "  -m DIR              Model directory (default " DEFAULT_MODEL ")\n"
    .ascii  "  -l CODES            Allowed languages, comma separated (default: all 100)\n"
    .ascii  "  --frames N          Encoder frames: 1 to 1500, or auto for the audio length plus a margin\n"
    .ascii  "                      (default 1500, or WHISPER_FRAMES)\n"
    .ascii  "  --frames-margin N   Frames added to the audio length with auto (default 50, or WHISPER_FRAMES_MARGIN)\n"
    .ascii  "  --frames-min N      Fewest frames with auto (default 300, or WHISPER_FRAMES_MIN)\n"
    .ascii  "  --profile           Time each file: the best of 3 runs after a warm-up\n"
    .ascii  "  --dump-logits FILE  Write the 51866 fp32 logits that follow the prompt\n"
    .ascii  "  --serve-stdio       Serve requests on stdin and stdout (server/server.mjs)\n"
    .asciz  "  -h, --help          Show this help\n"

.macro mov32 reg, val
    movz    \reg, #((\val) & 0xffff)
    movk    \reg, #(((\val) >> 16) & 0xffff), lsl #16
.endm

.macro now reg
    mov     w0, #SYS_CLOCK_UPTIME_RAW
    bl      _clock_gettime_nsec_np
    mov     \reg, x0
.endm

.macro put fd, fmt
    mov     w0, #\fd
    load_address x1, \fmt
    bl      _dprintf
.endm

    .text

    .p2align 4
parse_langs:
    load_address x9, allowed
    cbz     x0, Llangs_all
    ldrb    w8, [x0]
    cbz     w8, Llangs_all
    cmp     w8, #'-'
    b.eq    Llangs_all
    mov     x13, #0
Llangs_clear:
    strb    wzr, [x9, x13]
    add     x13, x13, #1
    cmp     x13, #N_LANGS
    b.lo    Llangs_clear
Llangs_code:
    mov     w10, #0
    mov     w11, #0
Llangs_char:
    ldrb    w8, [x0], #1
    cbz     w8, Llangs_find
    cmp     w8, #','
    b.eq    Llangs_find
    cmp     w11, #24
    b.hs    Llangs_bad
    lsl     w12, w8, w11
    orr     w10, w10, w12
    add     w11, w11, #8
    b       Llangs_char
Llangs_find:
    load_address x12, _g_tab
    add     x12, x12, #TAB_LANGS
    mov     x13, #0
Llangs_scan:
    ldr     w14, [x12, x13, lsl #2]
    cmp     w14, w10
    b.eq    Llangs_hit
    add     x13, x13, #1
    cmp     x13, #N_LANGS
    b.lo    Llangs_scan
Llangs_bad:
    mov     w0, #1
    ret
Llangs_hit:
    mov     w14, #1
    strb    w14, [x9, x13]
    cbnz    w8, Llangs_code
    mov     w0, #0
    ret
Llangs_all:
    mov     w14, #1
    mov     x13, #0
Llangs_fill:
    strb    w14, [x9, x13]
    add     x13, x13, #1
    cmp     x13, #N_LANGS
    b.lo    Llangs_fill
    mov     w0, #0
    ret

    .p2align 4
parse_count:
    cbz     x0, Lcount_default
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    mov     x20, x2
    add     x1, sp, #32
    mov     w2, #10
    bl      _strtol
    ldr     x8, [sp, #32]
    cmp     x8, x19
    b.eq    Lcount_bad
    ldrb    w9, [x8]
    cbnz    w9, Lcount_bad
    sub     x9, x0, x20
    mov     x10, #MAX_FRAMES
    sub     x10, x10, x20
    cmp     x9, x10
    b.ls    Lcount_ret
Lcount_bad:
    mov     x0, #-1
Lcount_ret:
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
Lcount_default:
    mov     x0, x1
    ret

    .p2align 4
wav_open:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     w1, #SYS_O_RDONLY
    bl      _open
    tbnz    w0, #31, Lwav_bad
    mov     w19, w0
    mov     x1, #0
    mov     w2, #SYS_SEEK_END
    bl      _lseek
    mov     x20, x0
    cmp     x20, #WAV_HEADER
    b.lt    Lwav_close
    mov     x0, #0
    mov     x1, x20
    mov     w2, #SYS_PROT_READ
    mov     w3, #SYS_MAP_PRIVATE
    mov     w4, w19
    mov     x5, #0
    bl      _mmap
    mov     x21, x0
Lwav_close:
    mov     w0, w19
    bl      _close
    cmp     x20, #WAV_HEADER
    b.lt    Lwav_bad
    cmn     x21, #1
    b.eq    Lwav_bad
    ldr     w8, [x21]
    mov32   w9, TAG_RIFF
    cmp     w8, w9
    b.ne    Lwav_bad
    ldr     w8, [x21, #8]
    mov32   w9, TAG_WAVE
    cmp     w8, w9
    b.ne    Lwav_bad
    mov     x10, #WAV_HEADER
    mov     w11, #0
Lwav_chunk:
    add     x12, x10, #8
    cmp     x12, x20
    b.hi    Lwav_bad
    add     x13, x21, x10
    ldp     w8, w14, [x13]
    mov     x10, x12
    mov32   w9, TAG_DATA
    cmp     w8, w9
    b.eq    Lwav_data
    mov32   w9, TAG_FMT
    cmp     w8, w9
    b.ne    Lwav_skip
    add     x12, x10, #WAV_FMT_LEN
    cmp     x12, x20
    b.hi    Lwav_bad
    add     x13, x21, x10
    ldr     w8, [x13]
    mov32   w9, FMT_PCM_MONO
    cmp     w8, w9
    b.ne    Lwav_bad
    ldr     w8, [x13, #4]
    mov     w9, #SAMPLE_RATE
    cmp     w8, w9
    b.ne    Lwav_bad
    ldrh    w8, [x13, #FMT_BITS_AT]
    cmp     w8, #16
    b.ne    Lwav_bad
    mov     w11, #1
Lwav_skip:
    add     x10, x10, x14
    and     x12, x14, #1
    add     x10, x10, x12
    b       Lwav_chunk
Lwav_data:
    cbz     w11, Lwav_bad
    sub     x12, x20, x10
    cmp     x14, x12
    csel    x14, x14, x12, lo
    add     x0, x21, x10
    lsr     x1, x14, #1
    b       Lwav_ret
Lwav_bad:
    mov     x0, #0
Lwav_ret:
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

    .p2align 4
detok:
    load_address x9, _g_tab
    load_address x10, _g_res
    load_address x0, text_buf
    ldp     w11, w12, [x9, #TAB_N_SUPPRESS]
    add     w11, w11, w12
    add     x12, x9, #TAB_IDS
    add     x12, x12, x11, lsl #2
    ldr     w13, [x9, #TAB_EOT]
    add     x14, x12, x13, lsl #2
    add     x14, x14, #4
    ldr     x15, [x10, #RES_N]
    add     x10, x10, #RES_TOKENS
    mov     x1, #0
    cbz     x15, Ldetok_done
Ldetok_token:
    ldr     w16, [x10], #4
    cmp     w16, w13
    b.hs    Ldetok_next
    add     x17, x12, x16, lsl #2
    ldp     w16, w17, [x17]
    cmp     w16, w17
    b.hs    Ldetok_next
Ldetok_byte:
    ldrb    w11, [x14, x16]
    strb    w11, [x0, x1]
    add     x1, x1, #1
    add     w16, w16, #1
    cmp     w16, w17
    b.lo    Ldetok_byte
Ldetok_next:
    subs    x15, x15, #1
    b.ne    Ldetok_token
Ldetok_head:
    cbz     x1, Ldetok_done
    ldrb    w11, [x0]
    cmp     w11, #CH_SPACE
    b.hi    Ldetok_tail
    add     x0, x0, #1
    sub     x1, x1, #1
    b       Ldetok_head
Ldetok_tail:
    sub     x12, x1, #1
    ldrb    w11, [x0, x12]
    cmp     w11, #CH_SPACE
    b.hi    Ldetok_done
    mov     x1, x12
    b       Ldetok_tail
Ldetok_done:
    ret

    .p2align 4
lang_code:
    load_address x8, _g_res
    ldr     x8, [x8, #RES_LANG]
    load_address x0, _g_tab
    add     x0, x0, #TAB_LANGS
    add     x0, x0, x8, lsl #2
    ret

    .globl  _main
    .p2align 4
_main:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    sub     sp, sp, #LOCALS
    load_address x19, opts
    add     x20, x1, #8
    load_address x8, default_model
    str     x8, [x19, #OPT_MODEL]
    load_address x0, env_frames
    bl      _getenv
    str     x0, [x19, #OPT_FRAMES]
    load_address x0, env_margin
    bl      _getenv
    str     x0, [x19, #OPT_MARGIN]
    load_address x0, env_min
    bl      _getenv
    str     x0, [x19, #OPT_MIN]
Largs:
    ldr     x21, [x20]
    cbz     x21, Largs_done
    ldrb    w8, [x21]
    cmp     w8, #'-'
    b.ne    Largs_done
    load_address x22, flag_table
Lflag:
    ldr     x1, [x22]
    cbz     x1, Lusage_bad
    mov     x0, x21
    bl      _strcmp
    cbz     w0, Lflag_hit
    add     x22, x22, #FLAG_ENTRY
    b       Lflag
Lflag_hit:
    ldp     x8, x9, [x22, #8]
    add     x20, x20, #8
    cmp     x9, #FLAG_HELP
    b.eq    Lusage_ok
    mov     x10, #1
    cbz     x9, Lflag_store
    ldr     x10, [x20], #8
    cbz     x10, Lusage_bad
Lflag_store:
    str     x10, [x19, x8]
    b       Largs
Largs_done:
    ldr     x8, [x19, #OPT_SERVE]
    ldr     x9, [x20]
    orr     x8, x8, x9
    cbz     x8, Lusage_bad
    ldr     x0, [x19, #OPT_LANGS]
    bl      parse_langs
    load_address x21, error_langs
    cbnz    w0, Lerror
    load_address x21, error_frames
    load_address x22, _g_frames
    ldr     x0, [x19, #OPT_FRAMES]
    cbz     x0, Lframes_count
    load_address x1, word_auto
    bl      _strcmp
    mov     x8, #0
    cbz     w0, Lframes_set
Lframes_count:
    ldr     x0, [x19, #OPT_FRAMES]
    mov     x1, #MAX_FRAMES
    mov     x2, #1
    bl      parse_count
    mov     x8, x0
    tbnz    x8, #63, Lerror
Lframes_set:
    str     x8, [x22, #FR_FIXED]
    ldr     x0, [x19, #OPT_MARGIN]
    mov     x1, #DEFAULT_MARGIN
    mov     x2, #0
    bl      parse_count
    tbnz    x0, #63, Lerror
    str     x0, [x22, #FR_MARGIN]
    ldr     x0, [x19, #OPT_MIN]
    mov     x1, #DEFAULT_MIN
    mov     x2, #1
    bl      parse_count
    tbnz    x0, #63, Lerror
    str     x0, [x22, #FR_MIN]
    ldr     x0, [x19, #OPT_MODEL]
    bl      _model_load
    load_address x21, error_load
    cbnz    w0, Lerror
    ldr     x8, [x19, #OPT_SERVE]
    cbnz    x8, Lserve

Lfile:
    ldr     x21, [x20], #8
    cbz     x21, Lfiles_done
    mov     x0, x21
    bl      wav_open
    load_address x24, error_wav
    cbz     x0, Lerror_file
    mov     x22, x0
    mov     x23, x1
    ldr     x8, [x19, #OPT_PROFILE]
    cbnz    x8, Lprofile
    ldr     x8, [x19, #OPT_DUMP]
    load_address x3, logits_buf
    cmp     x8, #0
    csel    x3, x3, xzr, ne
    bl      Lrun
    ldr     x0, [x19, #OPT_DUMP]
    cbz     x0, Lprint
    load_address x1, mode_write_binary
    bl      _fopen
    load_address x24, error_dump
    cbz     x0, Lerror_file
    mov     x25, x0
    load_address x0, logits_buf
    mov     x1, #4
    mov     x2, #N_VOCAB
    mov     x3, x25
    bl      _fwrite
    mov     x26, x0
    mov     x0, x25
    bl      _fclose
    mov     x8, #N_VOCAB
    cmp     x26, x8
    ccmp    w0, #0, #0, eq
    b.ne    Lerror_file
Lprint:
    bl      lang_code
    str     x0, [sp, #VARARGS]
    put     FD_STDOUT, fmt_result
    bl      detok
    mov     x2, x1
    mov     x1, x0
    mov     w0, #FD_STDOUT
    bl      _write
    put     FD_STDOUT, newline
    b       Lfile

Lprofile:
    mov     x24, #0
    mov     x25, #-1
Lprofile_run:
    now     x26
    mov     x3, #0
    bl      Lrun
    now     x27
    sub     x27, x27, x26
    cbz     x24, Lprofile_next
    cmp     x27, x25
    b.hs    Lprofile_next
    mov     x25, x27
    load_address x0, best_ns
    load_address x1, _g_res
    add     x1, x1, #RES_NS
    mov     x2, #(T_SLOTS * 8)
    bl      _memcpy
Lprofile_next:
    add     x24, x24, #1
    cmp     x24, #PROFILE_RUNS
    b.lo    Lprofile_run
    adrp    x8, ns_to_ms@PAGE
    ldr     d1, [x8, ns_to_ms@PAGEOFF]
    adrp    x8, sample_period@PAGE
    ldr     d2, [x8, sample_period@PAGEOFF]
    load_address x8, _g_res
    ldr     x9, [x8, #RES_N]
    ldr     x10, [x8, #RES_FRAMES]
    scvtf   d0, x23
    fmul    d0, d0, d2
    str     x21, [sp, #VARARGS]
    str     d0, [sp, #VARARGS + 8]
    stp     x10, x9, [sp, #VARARGS + 16]
    load_address x10, best_ns
    add     x11, sp, #VARARGS + 32
    mov     x12, #T_SLOTS
Lprofile_ms:
    ldr     x13, [x10], #8
    scvtf   d0, x13
    fmul    d0, d0, d1
    str     d0, [x11], #8
    subs    x12, x12, #1
    b.ne    Lprofile_ms
    add     x9, x9, #(PROMPT_LEN - 1)
    scvtf   d2, x9
    fdiv    d0, d0, d2
    scvtf   d2, x25
    fmul    d2, d2, d1
    stp     d0, d2, [x11]
    put     FD_STDOUT, fmt_profile
    b       Lfile

Lfiles_done:
    ldr     x8, [x19, #OPT_PROFILE]
    cbz     x8, Lexit_ok
    mov     w0, #0
    add     x1, sp, #LOCAL_RUSAGE
    bl      _getrusage
    ldr     x8, [sp, #LOCAL_RUSAGE + RUSAGE_MAXRSS]
    adrp    x9, bytes_to_mb@PAGE
    ldr     d1, [x9, bytes_to_mb@PAGEOFF]
    scvtf   d0, x8
    fmul    d0, d0, d1
    str     d0, [sp, #VARARGS]
    put     FD_STDOUT, fmt_rss
Lexit_ok:
    mov     w0, #0
    bl      _exit

Lrun:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     x0, x22
    mov     x1, x23
    load_address x2, allowed
    bl      _model_transcribe
    ldp     x29, x30, [sp], #16
    cbnz    w0, Lrun_fail
    ret
Lrun_fail:
    load_address x21, error_run
Lerror:
    str     x21, [sp, #VARARGS]
    put     FD_STDERR, fmt_error
    mov     w0, #1
    bl      _exit
Lerror_file:
    stp     x21, x24, [sp, #VARARGS]
    put     FD_STDERR, fmt_error_file
    mov     w0, #1
    bl      _exit
Lusage_ok:
    put     FD_STDOUT, usage
    b       Lexit_ok
Lusage_bad:
    put     FD_STDERR, usage
    mov     w0, #2
    bl      _exit

Lserve:
    put     FD_STDOUT, fmt_ready
Lserve_next:
    load_address x21, line_buf
    mov     x22, #0
Lserve_char:
    mov     w0, #FD_STDIN
    add     x1, x21, x22
    mov     x2, #1
    bl      _read
    cmp     x0, #1
    b.ne    Lexit_ok
    ldrb    w8, [x21, x22]
    cmp     w8, #'\n'
    b.eq    Lserve_line
    add     x22, x22, #1
    cmp     x22, #(LINE_MAX - 1)
    b.lo    Lserve_char
    b       Lserve_bad
Lserve_line:
    strb    wzr, [x21, x22]
    mov     x0, x21
    load_address x1, fmt_request
    add     x8, sp, #LOCAL_N
    load_address x9, langs_buf
    stp     x8, x9, [sp, #VARARGS]
    bl      _sscanf
    cmp     w0, #2
    b.ne    Lserve_bad
    ldr     x23, [sp, #LOCAL_N]
    mov32   x8, N_SAMPLES
    cmp     x23, x8
    b.hi    Lserve_bad
    load_address x22, pcm_buf
    lsl     x24, x23, #1
    mov     x25, #0
Lserve_body:
    cmp     x25, x24
    b.hs    Lserve_run
    mov     w0, #FD_STDIN
    add     x1, x22, x25
    sub     x2, x24, x25
    bl      _read
    cmp     x0, #0
    b.le    Lexit_ok
    add     x25, x25, x0
    b       Lserve_body
Lserve_run:
    load_address x0, langs_buf
    bl      parse_langs
    load_address x1, fmt_bad_langs
    cbnz    w0, Lserve_reject
    mov     x0, x22
    mov     x1, x23
    load_address x2, allowed
    mov     x3, #0
    bl      _model_transcribe
    load_address x1, fmt_failed
    cbnz    w0, Lserve_reject
    bl      detok
    mov     x24, x0
    mov     x25, x1
    bl      lang_code
    stp     x0, x25, [sp, #VARARGS]
    put     FD_STDOUT, fmt_reply
    load_address x26, _g_res
    ldr     x27, [x26, #RES_N]
    add     x26, x26, #RES_TOKENS
    cbz     x27, Lserve_text
Lserve_id:
    ldr     w8, [x26], #4
    str     x8, [sp, #VARARGS]
    put     FD_STDOUT, fmt_id
    subs    x27, x27, #1
    b.ne    Lserve_id
Lserve_text:
    put     FD_STDOUT, newline
    mov     w0, #FD_STDOUT
    mov     x1, x24
    mov     x2, x25
    bl      _write
    b       Lserve_next
Lserve_reject:
    mov     w0, #FD_STDOUT
    bl      _dprintf
    b       Lserve_next
Lserve_bad:
    put     FD_STDOUT, fmt_bad
    mov     w0, #1
    bl      _exit
