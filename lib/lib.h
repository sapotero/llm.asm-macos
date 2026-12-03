#ifndef LIB_H
#define LIB_H

#define GROUP 32
#define GROUP_SHIFT 5

#define ATTN_HEAD_DIM 128
#define ATTN_GROUP_HEADS 8
#define ATTN_PART_O 64
#define ATTN_PART_BYTES (ATTN_PART_O + ATTN_HEAD_DIM * 4 * ATTN_GROUP_HEADS)
#define ATTN_ARGS 160

#define CACHE_LINE 128
#define CACHE_LINE_SHIFT 7

#define JOB_FN 0
#define JOB_ARG 8
#define JOB_TOTAL 16
#define JOB_CHUNK 24
#define JOB_WORKERS 32
#define JOB_RANGE 40
#define SLOT_BUSY 8

#define POOL_PROF_ON 0
#define POOL_PROF_WAIT 8

#define MAX_THREADS 64
#define POOL_SPIN_ITERS 0x10000
#define POOL_GRAB_SHIFT 2
#define POOL_MAX_CHUNK 1024
#define QOS_USER_INTERACTIVE 0x21
#define WAKE_WORD_SIZE 4

#define XORSHIFT_A 12
#define XORSHIFT_B 25
#define XORSHIFT_C 27
#define XORSHIFT_MULT_W0 0xDD1D
#define XORSHIFT_MULT_W1 0x4F6C
#define XORSHIFT_MULT_W2 0xF491
#define XORSHIFT_MULT_W3 0x2545
#define UNIFORM_BITS 24

#define EXP_LO -87.3365447504
#define EXP_HI 88.3762626647949

#define SYS_O_RDONLY 0
#define SYS_SEEK_END 2
#define SYS_PROT_READ 1
#define SYS_PROT_READ_WRITE 3
#define SYS_MAP_PRIVATE 2
#define SYS_MAP_SHARED 1
#define SYS_MAP_ANON_PRIVATE 0x1002
#define SYS_CLOCK_UPTIME_RAW 8
#define SYS_SIGUSR1 30
#define FD_STDIN 0
#define FD_STDOUT 1
#define FD_STDERR 2

#ifdef __ASSEMBLER__
.macro load_address reg, symbol
    adrp    \reg, \symbol@PAGE
    add     \reg, \reg, \symbol@PAGEOFF
.endm
#endif

#endif
