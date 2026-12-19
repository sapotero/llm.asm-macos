#ifndef DEFS_H
#define DEFS_H

#include "../../lib/lib.h"

#define N_MELS 128
#define N_FFT 400
#define N_BINS 201
#define N_SAMPLES 480000
#define N_MEL_FRAMES 3000
#define MAX_FRAMES 1500
#define DIM 1280
#define N_HEADS 20
#define HEAD_DIM 64
#define MLP_DIM 5120
#define N_LAYERS 32
#define N_TENSORS 586
#define DEC_LAYERS 4
#define N_VOCAB 51866
#define N_TEXT_CTX 448
#define N_LANGS 100
#define MAX_TOKENS 224
#define PROMPT_LEN 4
#define DEC_CTX (PROMPT_LEN + MAX_TOKENS)

#define DEFAULT_MODEL "models/whisper-large-v3-turbo"

#define CTX_FILE 0
#define CTX_FILE_LEN 8
#define CTX_TENSORS 16
#define CTX_ARENA 24
#define CTX_ARENA_SIZE 32
#define CTX_CONV1_W 40
#define CTX_CONV1_B 48
#define CTX_CONV2_W 56
#define CTX_CONV2_B 64
#define CTX_LN_POST_W 72
#define CTX_LN_POST_B 80
#define CTX_TOK_EMB 88
#define CTX_POS_EMB 96
#define CTX_DLN_W 104
#define CTX_DLN_B 112
#define CTX_LAYERS 128

#define LR_ATTN_LN_W 0
#define LR_ATTN_LN_B 8
#define LR_Q_W 16
#define LR_Q_B 24
#define LR_K_W 32
#define LR_V_W 40
#define LR_V_B 48
#define LR_O_W 56
#define LR_O_B 64
#define LR_MLP_LN_W 72
#define LR_MLP_LN_B 80
#define LR_MLP1_W 88
#define LR_MLP1_B 96
#define LR_MLP2_W 104
#define LR_MLP2_B 112
#define LR_SIZE 128
#define XR_LN_W 128
#define XR_LN_B 136
#define XR_Q_W 144
#define XR_Q_B 152
#define XR_K_W 160
#define XR_V_W 168
#define XR_V_B 176
#define XR_O_W 184
#define XR_O_B 192
#define DR_SIZE 200
#define CTX_DLAYERS (CTX_LAYERS + N_LAYERS * LR_SIZE)
#define CTX_SIZE (CTX_DLAYERS + DEC_LAYERS * DR_SIZE)

#define ENC_PCM 0
#define ENC_DFT 8
#define ENC_FILT 16
#define ENC_MEL 24
#define ENC_C1 32
#define ENC_POS 40
#define ENC_X 48
#define ENC_H 56
#define ENC_Q 64
#define ENC_K 72
#define ENC_V 80
#define ENC_A 88
#define ENC_M 96
#define ENC_BUFS 13
#define ENC_SPLIT 104
#define ENC_ARGS 112
#define ENC_PROF 176
#define ENC_SIZE (ENC_PROF + 8 * EP_SLOTS)

#define EP_PCM 0
#define EP_MEL 1
#define EP_NORM 2
#define EP_STEM 3
#define EP_BLOCKS 4
#define EP_ATTN 5
#define EP_MLP 6
#define EP_POST 7
#define EP_ENCODE 8
#define EP_IDLE 9
#define EP_LAST 10
#define EP_SLOTS 11

#define DEC_X 0
#define DEC_H 8
#define DEC_Q 16
#define DEC_A 24
#define DEC_M 32
#define DEC_LOGITS 40
#define DEC_SK 48
#define DEC_SV 56
#define DEC_CK 64
#define DEC_CV 72
#define DEC_BUFS 10
#define DEC_FRAMES 80
#define DEC_ARGS 88
#define DEC_SIZE 152

#define RES_LANG 0
#define RES_N 8
#define RES_NS 16
#define RES_FRAMES 56
#define RES_TOKENS 64
#define RES_SIZE (RES_TOKENS + MAX_TOKENS * 4)

#define FR_FIXED 0
#define FR_MARGIN 8
#define FR_MIN 16
#define FR_SIZE 24
#define FRAME_SAMPLES 320
#define FRAME_ROUND 32
#define DEFAULT_MARGIN 50
#define DEFAULT_MIN 300

#define T_MEL 0
#define T_ENC 1
#define T_CROSS 2
#define T_LANG 3
#define T_DECODE 4
#define T_SLOTS 5

#define TAB_SOT 0
#define TAB_EOT 4
#define TAB_TRANSCRIBE 8
#define TAB_NO_TIMESTAMPS 12
#define TAB_LANG0 16
#define TAB_N_SUPPRESS 20
#define TAB_N_BLANK 24
#define TAB_LANGS 32
#define TAB_IDS (TAB_LANGS + N_LANGS * 4)

#endif
