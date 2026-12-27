#include "defs.h"

#define FLAG_BOOL 0
#define FLAG_STRING 1
#define FLAG_INT 2
#define FLAG_HELP 3
#define FLAG_FLOAT 4
#define FLAG_ENTRY_SIZE 24

#define OPT_MODEL 0
#define OPT_PROMPT 8
#define OPT_MAX_NEW 16
#define OPT_THREADS 24
#define OPT_CTX 32
#define OPT_RAW 40
#define OPT_TOKENS 48
#define OPT_DUMP 56
#define OPT_PRINT 64
#define OPT_TEMP 72
#define OPT_TOPP 80
#define OPT_TOPK 88
#define OPT_SEED 96
#define OPT_SERVE 104
#define OPT_PROFILE 112
#define OPT_NO_GPU 120

#define STR_(x) #x
#define STR(x) STR_(x)

#define VARARGS 0
#define LOCAL_VALUE 32
#define LOCAL_SIZE 40
#define SAVED 48
#define FRAME 144

#define options      x19
#define ctx          x20
#define prompt_count x21
#define position     x22
#define generated    x23
#define token        x24
#define prefill_ns   x25
#define decode_ns    x26
#define decode_steps x27

.macro mov_vocab reg
    mov     \reg, #(VOCAB & 0xFFFF)
    movk    \reg, #(VOCAB >> 16), lsl #16
.endm

    .section __DATA,__data
    .p2align 3
option_values:
    .quad   default_model
    .quad   default_prompt
    .quad   DEFAULT_MAX_NEW
    .quad   0
    .quad   DEFAULT_CTX
    .quad   0
    .quad   0
    .quad   0
    .quad   0
    .float  DEFAULT_TEMP, 0.0
    .float  DEFAULT_TOPP, 0.0
    .quad   DEFAULT_TOPK
    .quad   DEFAULT_SEED
    .quad   0
    .quad   0
    .quad   0
flag_table:
    .quad   flag_model, FLAG_STRING, option_values + OPT_MODEL
    .quad   flag_prompt, FLAG_STRING, option_values + OPT_PROMPT
    .quad   flag_max_new, FLAG_INT, option_values + OPT_MAX_NEW
    .quad   flag_threads, FLAG_INT, option_values + OPT_THREADS
    .quad   flag_ctx, FLAG_INT, option_values + OPT_CTX
    .quad   flag_raw, FLAG_BOOL, option_values + OPT_RAW
    .quad   flag_tokens, FLAG_STRING, option_values + OPT_TOKENS
    .quad   flag_dump, FLAG_STRING, option_values + OPT_DUMP
    .quad   flag_print, FLAG_BOOL, option_values + OPT_PRINT
    .quad   flag_temp, FLAG_FLOAT, option_values + OPT_TEMP
    .quad   flag_topp, FLAG_FLOAT, option_values + OPT_TOPP
    .quad   flag_topk, FLAG_INT, option_values + OPT_TOPK
    .quad   flag_seed, FLAG_INT, option_values + OPT_SEED
    .quad   flag_serve, FLAG_BOOL, option_values + OPT_SERVE
    .quad   flag_profile, FLAG_BOOL, option_values + OPT_PROFILE
    .quad   flag_no_gpu, FLAG_BOOL, option_values + OPT_NO_GPU
#ifdef MODEL_FLAG
    .quad   flag_model_int, FLAG_INT, MODEL_FLAG_VALUE
#endif
    .quad   flag_help_short, FLAG_HELP, 0
    .quad   flag_help_long, FLAG_HELP, 0
    .quad   0

    .zerofill __DATA,__bss,prompt_ids,(MAX_CTX * 4),4
    .zerofill __DATA,__bss,gen_ids,((MAX_CTX + 1) * 4),4

    .section __TEXT,__const
    .p2align 3
ns_per_ms:
    .double 1.0e6
ns_per_s:
    .double 1.0e9

    .section __TEXT,__cstring
flag_model:         .asciz "-m"
flag_prompt:        .asciz "-p"
flag_max_new:       .asciz "-n"
flag_threads:       .asciz "-t"
flag_ctx:           .asciz "-c"
flag_raw:           .asciz "--raw"
flag_tokens:        .asciz "--tokens"
flag_dump:          .asciz "--dump-logits"
flag_print:         .asciz "--print-tokens"
flag_temp:          .asciz "--temp"
flag_topp:          .asciz "--topp"
flag_topk:          .asciz "--topk"
flag_seed:          .asciz "--seed"
flag_serve:         .asciz "--serve-stdio"
flag_profile:       .asciz "--profile"
flag_no_gpu:        .asciz "--no-gpu"
#ifdef MODEL_FLAG
flag_model_int:     .asciz MODEL_FLAG
#endif
flag_help_short:    .asciz "-h"
flag_help_long:     .asciz "--help"
default_model:      .asciz DEFAULT_MODEL
default_prompt:     .asciz "Hello!"
prompt_template:    .asciz PROMPT_TEMPLATE
sysctl_p_cores:     .asciz "hw.perflevel0.physicalcpu"
mode_write_binary:  .asciz "wb"
newline:            .asciz "\n"
label_prompt:       .asciz "PROMPT_TOKENS:"
label_generated:    .asciz "GEN_TOKENS:"
label_prefill:      .asciz "prefill"
label_decode:       .asciz "decode"
format_first_token: .asciz "%u"
format_next_token:  .asciz ",%u"
format_string:      .asciz "%s"
format_error:       .asciz "error: %s\n"
format_prefill:     .asciz "[asm-llm] prefill: %llu tok in %.2f ms (%.2f tok/s)\n"
format_decode:      .asciz "[asm-llm] decode : %llu tok in %.2f ms (%.2f tok/s, threads=%llu)\n"
format_no_gpu:      .asciz "[asm-llm] gpu: disabled, --no-gpu\n"
error_load:         .asciz "cannot load the model"
error_threads:      .asciz "cannot start the worker threads"
error_tokenizer:    .asciz "cannot load the tokenizer"
error_memory:       .asciz "out of memory"
error_tokens:       .asciz "bad token id or separator in --tokens, or more ids than the context (-c)"
error_encode:       .asciz "cannot encode the prompt, or it has more tokens than the context (-c)"
error_empty:        .asciz "empty prompt"
error_dump:         .asciz "cannot write the --dump-logits file"
usage_text:
    .ascii  "asm-llm (AArch64 NEON " MODEL_NAME ", macOS)\n"
    .ascii  "Usage: asm-llm [options]\n"
    .ascii  "  -m <dir>             Model directory (default: " DEFAULT_MODEL ")\n"
    .ascii  "  -p <prompt>          Prompt text (default: Hello!)\n"
    .ascii  "  -n <count>           Max generated tokens (default: " STR(DEFAULT_MAX_NEW) ")\n"
    .ascii  "  -t <threads>         Thread count, at most 64 (default: number of P-cores)\n"
    .ascii  "  -c <tokens>          Context length, at most " STR(MAX_CTX) " (default: " STR(DEFAULT_CTX) ")\n"
    .ascii  "  --raw                Do not wrap the prompt in " TEMPLATE_HELP "\n"
    .ascii  "  --tokens <csv>       Pass exact comma-separated token ids\n"
    .ascii  "  --temp <float>       Temperature, 0 = greedy (default: " STR(DEFAULT_TEMP) ")\n"
    .ascii  "  --topp <float>       Top-p (default: " STR(DEFAULT_TOPP) ")\n"
    .ascii  "  --topk <int>         Top-k (default: " STR(DEFAULT_TOPK) ")\n"
    .ascii  "  --seed <uint>        Sampling seed (default: " STR(DEFAULT_SEED) ")\n"
    .ascii  "  --print-tokens       Print PROMPT_TOKENS and GEN_TOKENS to stderr\n"
    .ascii  "  --dump-logits <path> Write the fp32 logits after the prompt to a file\n"
    .ascii  "  --serve-stdio        Serve requests on stdin/stdout\n"
    .ascii  "  --profile            Print time per operation for prefill and decode to stderr\n"
    .ascii  "  --no-gpu             Run prompt processing on the CPU only\n"
#ifdef MODEL_FLAG
    .ascii  MODEL_FLAG_HELP
#endif
    .asciz  "  -h, --help           Show this help\n"

    .text

    .p2align 4
print_tokens:
    sub     sp, sp, #64
    stp     x29, x30, [sp, #16]
    add     x29, sp, #16
    stp     x19, x20, [sp, #32]
    str     x21, [sp, #48]
    mov     x19, x1
    mov     x20, x2
    mov     x1, x0
    mov     w0, #FD_STDERR
    bl      _dprintf
    mov     x21, #0
Lprint_token:
    cmp     x21, x20
    b.hs    Lprint_end
    ldr     w8, [x19, x21, lsl #2]
    str     x8, [sp]
    load_address x1, format_first_token
    load_address x9, format_next_token
    cmp     x21, #0
    csel    x1, x1, x9, eq
    mov     w0, #FD_STDERR
    bl      _dprintf
    add     x21, x21, #1
    b       Lprint_token
Lprint_end:
    mov     w0, #FD_STDERR
    load_address x1, newline
    bl      _dprintf
    ldr     x21, [sp, #48]
    ldp     x19, x20, [sp, #32]
    ldp     x29, x30, [sp, #16]
    add     sp, sp, #64
    ret

    .p2align 4
parse_csv:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, #0
Lcsv_next:
    ldrb    w8, [x19]
    cbz     w8, Lcsv_done
    cmp     x22, x21
    b.hs    Lcsv_bad
    mov     x0, x19
    add     x1, sp, #48
    mov     w2, #10
    bl      _strtoul
    ldr     x8, [sp, #48]
    cmp     x8, x19
    b.eq    Lcsv_bad
    mov_vocab x9
    cmp     x0, x9
    b.hs    Lcsv_bad
    str     w0, [x20, x22, lsl #2]
    add     x22, x22, #1
    mov     x19, x8
    ldrb    w9, [x19]
    cbz     w9, Lcsv_done
    cmp     w9, #','
    b.ne    Lcsv_bad
    add     x19, x19, #1
    b       Lcsv_next
Lcsv_bad:
    mov     x22, #-1
Lcsv_done:
    mov     x0, x22
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

    .p2align 4
clock_ns:
    mov     w0, #SYS_CLOCK_UPTIME_RAW
    b       _clock_gettime_nsec_np

    .p2align 4
fatal:
    sub     sp, sp, #16
    str     x0, [sp]
    mov     w0, #FD_STDERR
    load_address x1, format_error
    bl      _dprintf
    mov     w0, #1
    bl      _exit

    .globl  _main
    .p2align 4
_main:
    sub     sp, sp, #FRAME
    stp     x29, x30, [sp, #SAVED]
    add     x29, sp, #SAVED
    stp     x19, x20, [sp, #(SAVED + 16)]
    stp     x21, x22, [sp, #(SAVED + 32)]
    stp     x23, x24, [sp, #(SAVED + 48)]
    stp     x25, x26, [sp, #(SAVED + 64)]
    stp     x27, x28, [sp, #(SAVED + 80)]
    mov     w19, w0
    mov     x20, x1
    mov     w21, #1
Lmain_next_arg:
    cmp     w21, w19
    b.ge    Lmain_args_done
    ldr     x22, [x20, w21, sxtw #3]
    load_address x23, flag_table
Lmain_match_flag:
    ldr     x1, [x23]
    cbz     x1, Lmain_usage_error
    mov     x0, x22
    bl      _strcmp
    cbz     w0, Lmain_flag_found
    add     x23, x23, #FLAG_ENTRY_SIZE
    b       Lmain_match_flag
Lmain_flag_found:
    ldp     x8, x24, [x23, #8]
    cmp     x8, #FLAG_HELP
    b.eq    Lmain_help
    cmp     x8, #FLAG_BOOL
    b.ne    Lmain_flag_value
    mov     x9, #1
    str     x9, [x24]
    b       Lmain_arg_consumed
Lmain_flag_value:
    add     w21, w21, #1
    cmp     w21, w19
    b.ge    Lmain_usage_error
    ldr     x0, [x20, w21, sxtw #3]
    cmp     x8, #FLAG_STRING
    b.ne    Lmain_flag_number
    str     x0, [x24]
    b       Lmain_arg_consumed
Lmain_flag_number:
    mov     x25, x0
    add     x1, sp, #LOCAL_VALUE
    cmp     x8, #FLAG_FLOAT
    b.eq    Lmain_flag_float
    mov     w2, #10
    bl      _strtol
    tbnz    x0, #63, Lmain_usage_error
    str     x0, [x24]
    b       Lmain_flag_parsed
Lmain_flag_float:
    bl      _strtof
    str     s0, [x24]
Lmain_flag_parsed:
    ldr     x8, [sp, #LOCAL_VALUE]
    cmp     x8, x25
    b.eq    Lmain_usage_error
    ldrb    w9, [x8]
    cbnz    w9, Lmain_usage_error
Lmain_arg_consumed:
    add     w21, w21, #1
    b       Lmain_next_arg

Lmain_args_done:
    load_address options, option_values
    ldr     x8, [options, #OPT_CTX]
    cbz     x8, Lmain_usage_error
    cmp     x8, #MAX_CTX
    b.hi    Lmain_usage_error
    ldr     x8, [options, #OPT_SEED]
    cmp     x8, #0
    csinc   x8, x8, xzr, ne
    str     x8, [options, #OPT_SEED]
    ldr     x8, [options, #OPT_THREADS]
    cbnz    x8, Lmain_threads_known
    str     xzr, [sp, #LOCAL_VALUE]
    mov     x9, #4
    str     x9, [sp, #LOCAL_SIZE]
    load_address x0, sysctl_p_cores
    add     x1, sp, #LOCAL_VALUE
    add     x2, sp, #LOCAL_SIZE
    mov     x3, #0
    mov     x4, #0
    bl      _sysctlbyname
    ldr     w8, [sp, #LOCAL_VALUE]
    cmp     w0, #0
    csel    x8, x8, xzr, eq
    cmp     x8, #1
    csinc   x8, x8, xzr, hs
Lmain_threads_known:
    mov     x9, #MAX_THREADS
    cmp     x8, x9
    csel    x8, x8, x9, lo
    str     x8, [options, #OPT_THREADS]

    ldr     x0, [options, #OPT_MODEL]
    ldr     x1, [options, #OPT_CTX]
    ldr     x2, [options, #OPT_THREADS]
    bl      _model_load
    load_address x8, error_load
    cmp     w0, #0
    csel    x0, x8, xzr, ne
    cbnz    x0, fatal
    ldr     x0, [options, #OPT_THREADS]
    bl      _pool_init
    load_address x8, error_threads
    cmp     w0, #0
    csel    x0, x8, xzr, ne
    cbnz    x0, fatal
    ldr     x8, [options, #OPT_NO_GPU]
    cbnz    x8, Lmain_no_gpu
    bl      _model_gpu_init
    b       Lmain_cpu_only
Lmain_no_gpu:
    mov     w0, #FD_STDERR
    load_address x1, format_no_gpu
    bl      _dprintf
Lmain_cpu_only:
    ldr     x0, [options, #OPT_MODEL]
    mov_vocab x1
    bl      _tok_load
    load_address x8, error_tokenizer
    cmp     w0, #0
    csel    x0, x8, xzr, ne
    cbnz    x0, fatal
    ldr     x8, [options, #OPT_SERVE]
    cbz     x8, Lmain_prompt
    bl      _serve_main
    mov     w0, #0
    b       Lmain_return

Lmain_prompt:
    load_address ctx, _g_ctx
    ldr     x0, [options, #OPT_TOKENS]
    cbz     x0, Lmain_prompt_text
    load_address x1, prompt_ids
    ldr     x2, [options, #OPT_CTX]
    bl      parse_csv
    load_address x8, error_tokens
    b       Lmain_prompt_ready
Lmain_prompt_text:
    ldr     x24, [options, #OPT_PROMPT]
    ldr     x8, [options, #OPT_RAW]
    cbnz    x8, Lmain_encode
    str     x24, [sp, #VARARGS]
    add     x0, sp, #LOCAL_VALUE
    load_address x1, prompt_template
    bl      _asprintf
    load_address x8, error_memory
    tbnz    w0, #31, Lmain_fatal_x8
    ldr     x24, [sp, #LOCAL_VALUE]
Lmain_encode:
    mov     x0, x24
    bl      _strlen
    mov     x1, x0
    mov     x0, x24
    load_address x2, prompt_ids
    ldr     x3, [options, #OPT_CTX]
    bl      _tok_encode
    load_address x8, error_encode
Lmain_prompt_ready:
    mov     prompt_count, x0
    tbnz    prompt_count, #63, Lmain_fatal_x8
    load_address x8, error_empty
    cbz     prompt_count, Lmain_fatal_x8

    ldr     x8, [options, #OPT_PRINT]
    cbz     x8, Lmain_prefill
    load_address x0, label_prompt
    load_address x1, prompt_ids
    mov     x2, prompt_count
    bl      print_tokens
Lmain_prefill:
    ldr     x8, [options, #OPT_PROFILE]
    cbz     x8, Lmain_prefill_clock
    bl      _prof_start
Lmain_prefill_clock:
    bl      clock_ns
    mov     prefill_ns, x0
    mov     position, #0
Lmain_prefill_token:
    cmp     position, prompt_count
    b.hs    Lmain_prefill_done
    sub     x0, prompt_count, position
    bl      _model_block_len
    mov     x1, x0
    load_address x0, prompt_ids
    add     x0, x0, position, lsl #2
    mov     x2, position
    add     position, position, x1
    cmp     position, prompt_count
    cset    x3, eq
    bl      _model_forward_block
    b       Lmain_prefill_token
Lmain_prefill_done:
    bl      clock_ns
    sub     prefill_ns, x0, prefill_ns
    ldr     x8, [options, #OPT_PROFILE]
    cbz     x8, Lmain_prefill_profiled
    load_address x0, label_prefill
    mov     x1, prompt_count
    bl      _prof_print
Lmain_prefill_profiled:

    ldr     x0, [options, #OPT_DUMP]
    cbz     x0, Lmain_decode
    load_address x1, mode_write_binary
    bl      _fopen
    mov     x28, x0
    load_address x8, error_dump
    cbz     x28, Lmain_fatal_x8
    ldr     x0, [ctx, #CTX_LOGITS]
    mov     x1, #4
    mov_vocab x2
    mov     x3, x28
    bl      _fwrite
    mov     x24, x0
    mov     x0, x28
    bl      _fclose
    mov_vocab x8
    cmp     x24, x8
    ccmp    w0, #0, #0, eq
    load_address x8, error_dump
    b.ne    Lmain_fatal_x8

Lmain_decode:
    ldr     x8, [options, #OPT_PROFILE]
    cbz     x8, Lmain_decode_clock
    bl      _prof_start
Lmain_decode_clock:
    bl      clock_ns
    mov     decode_ns, x0
    mov     generated, #0
    mov     decode_steps, #0
Lmain_decode_token:
    ldr     x8, [options, #OPT_MAX_NEW]
    cmp     generated, x8
    b.hs    Lmain_decode_done
    ldr     x0, [ctx, #CTX_LOGITS]
    mov_vocab x1
    ldr     s0, [options, #OPT_TEMP]
    ldr     s1, [options, #OPT_TOPP]
    ldr     x2, [options, #OPT_TOPK]
    add     x3, options, #OPT_SEED
    bl      _sample_token
    mov     w24, w0
    prof_lap PROF_SAMPLING
    load_address x8, gen_ids
    str     w24, [x8, generated, lsl #2]
    add     generated, generated, #1
    mov     w9, #(STOP_BASE & 0xFFFF)
    movk    w9, #(STOP_BASE >> 16), lsl #16
    sub     w9, w24, w9
    cmp     w9, #STOP_SPAN
    b.hi    Lmain_emit
    mov     w10, #(STOP_MASK & 0xFFFF)
    movk    w10, #(STOP_MASK >> 16), lsl #16
    lsr     w10, w10, w9
    tbnz    w10, #0, Lmain_decode_done
Lmain_emit:
    mov     w0, w24
    add     x1, sp, #LOCAL_VALUE
    bl      _tok_bytes
    cbz     x0, Lmain_emitted
    mov     x2, x0
    ldr     x1, [sp, #LOCAL_VALUE]
    mov     w0, #FD_STDOUT
    bl      _write
Lmain_emitted:
    prof_lap PROF_OUTPUT
    ldr     x8, [options, #OPT_MAX_NEW]
    cmp     generated, x8
    b.hs    Lmain_decode_done
    ldr     x8, [options, #OPT_CTX]
    cmp     position, x8
    b.hs    Lmain_decode_done
    mov     x0, token
    mov     x1, position
    mov     x2, #1
    bl      _model_forward
    add     position, position, #1
    add     decode_steps, decode_steps, #1
    b       Lmain_decode_token
Lmain_decode_done:
    bl      clock_ns
    sub     decode_ns, x0, decode_ns
    ldr     x8, [options, #OPT_PROFILE]
    cbz     x8, Lmain_decode_profiled
    load_address x0, label_decode
    mov     x1, decode_steps
    bl      _prof_print
Lmain_decode_profiled:

    ldr     x8, [options, #OPT_PRINT]
    cbz     x8, Lmain_report
    load_address x0, label_generated
    load_address x1, gen_ids
    mov     x2, generated
    bl      print_tokens
Lmain_report:
    load_address x8, ns_per_ms
    ldp     d4, d5, [x8]
    cmp     prefill_ns, #1
    csinc   x9, prefill_ns, xzr, hs
    ucvtf   d0, x9
    fdiv    d1, d0, d4
    ucvtf   d2, prompt_count
    fmul    d2, d2, d5
    fdiv    d2, d2, d0
    str     prompt_count, [sp, #VARARGS]
    str     d1, [sp, #(VARARGS + 8)]
    str     d2, [sp, #(VARARGS + 16)]
    mov     w0, #FD_STDERR
    load_address x1, format_prefill
    bl      _dprintf

    load_address x8, ns_per_ms
    ldp     d4, d5, [x8]
    cmp     decode_ns, #1
    csinc   x9, decode_ns, xzr, hs
    ucvtf   d0, x9
    fdiv    d1, d0, d4
    ucvtf   d2, decode_steps
    fmul    d2, d2, d5
    fdiv    d2, d2, d0
    ldr     x8, [options, #OPT_THREADS]
    str     generated, [sp, #VARARGS]
    str     d1, [sp, #(VARARGS + 8)]
    str     d2, [sp, #(VARARGS + 16)]
    str     x8, [sp, #(VARARGS + 24)]
    mov     w0, #FD_STDERR
    load_address x1, format_decode
    bl      _dprintf
    mov     w0, #0
    b       Lmain_return

Lmain_fatal_x8:
    mov     x0, x8
    b       fatal
Lmain_help:
    mov     w0, #FD_STDOUT
    load_address x1, format_string
    load_address x8, usage_text
    str     x8, [sp, #VARARGS]
    bl      _dprintf
    mov     w0, #0
    b       Lmain_return
Lmain_usage_error:
    mov     w0, #FD_STDERR
    load_address x1, format_string
    load_address x8, usage_text
    str     x8, [sp, #VARARGS]
    bl      _dprintf
    mov     w0, #1
Lmain_return:
    ldp     x27, x28, [sp, #(SAVED + 80)]
    ldp     x25, x26, [sp, #(SAVED + 64)]
    ldp     x23, x24, [sp, #(SAVED + 48)]
    ldp     x21, x22, [sp, #(SAVED + 32)]
    ldp     x19, x20, [sp, #(SAVED + 16)]
    ldp     x29, x30, [sp, #SAVED]
    add     sp, sp, #FRAME
    ret
