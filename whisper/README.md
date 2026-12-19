# Whisper on Apple Silicon

Speech to text with OpenAI Whisper large-v3-turbo (32-layer audio encoder, 4-layer text decoder, 1280 wide, 20 heads, fp16 MLX weights) on the shared assembly engine in [`../lib/`](../lib). Everything but the sampling runs on the GPU through the Metal kernels in `../lib/gpu.metal`: `lm` (log-mel spectrogram), `mf` (fp16 matrix product with bias, GELU and residual add), `m1` (the same product for one row), `nl` (LayerNorm), `af` (encoder attention) and `a1` (attention of one query over a key/value cache). `server/server.mjs` puts an HTTP API in front of it.

`whisper/` holds `src/defs.h` (constants), `src/load.S` (tensor table), `src/encoder.S` (log-mel front end and encoder), `src/decoder.S` (decoder, language detection, greedy decoding), `src/main.S` (command line and the stdio protocol), `tools/` (build-time tables), the server, scripts and fixtures. Commands below run from `whisper/`. What it does with one clip of at most 30 s of 16 kHz mono audio:

- The clip is padded to 30 s and the encoder runs over all 1500 frames, as `mlx_whisper` does, unless `--frames` asks for fewer (see Frames).
- The cross-attention keys and values of the 4 decoder layers are computed once per clip. Each decoder step is one GPU command buffer; the self-attention keys and values are cached per position.
- Language detection is one decoder step on `<|startoftranscript|>`: the best language token among the allowed codes (`-l es,en`, or all 100).
- Decoding is greedy after the prompt `<|startoftranscript|><|xx|><|transcribe|><|notimestamps|>`, with the `suppress` ids of `tests/fixtures/index.json` masked at every step and the `blank` ids at the first one, until `<|endoftext|>` or 224 tokens. Special tokens are not printed and the text is trimmed.
- There are no timestamps, no no-speech detection and no temperature fallback: 5 s of silence gives `you`, as greedy decoding in MLX does.
- `weights.safetensors` is read into the work arena so that every tensor starts on a 32-byte boundary; the weights are private memory (1.6 GB), not a file mapping.

## Requirements

- Apple Silicon, the Command Line Tools, `node` 20 or later.
- 2 GB of free memory.
- The model in `models/whisper-large-v3-turbo/` (`scripts/download.sh`: `weights.safetensors` and `config.json` of `mlx-community/whisper-large-v3-turbo`, `tokenizer.json`, `vocab.json` and `added_tokens.json` of `openai/whisper-large-v3-turbo`, at pinned revisions with sha256 checks). The build reads `vocab.json`.

## Build and run

```sh
scripts/download.sh
make
build/asm-whisper tests/fixtures/01.wav
build/asm-whisper -l es,en tests/fixtures/04.wav
```

The input is a 16 kHz mono 16-bit PCM WAV file; samples after 30 s are ignored. The output is two lines per file, `language: es` and `text: ...`. `build/asm-whisper -h` lists the flags: `-m DIR`, `-l CODES`, `--frames N`, `--frames-margin N`, `--frames-min N`, `--profile`, `--dump-logits FILE`, `--serve-stdio`.

`tools/tables.mjs` writes `build/tables.bin` (the special ids, the 100 language codes, the `suppress` and `blank` ids of `tests/fixtures/index.json` and the bytes of every text token of `vocab.json`) and `tools/meltab.mjs` writes `build/meltab.bin`; both are linked into the binary.

## Frames

The encoder has 1500 frames of 20 ms. `--frames` (or the environment variable `WHISPER_FRAMES`, which also reaches the engine that the server starts) says how many of them run:

- a number from 1 to 1500; the default is 1500.
- `auto`: the length of the audio in frames (samples / 320, rounded up) plus `--frames-margin` (`WHISPER_FRAMES_MARGIN`, default 50), at least `--frames-min` (`WHISPER_FRAMES_MIN`, default 300), rounded up to a multiple of 32 (the tile of the kernels), at most 1500.

The log-mel spectrogram and its normalization still cover 30 s; the encoder, the cross-attention keys and values and the decoder see the first frames only. Fewer frames change the output, and `make check` passes at 1500 only. With `auto` and the defaults the language of the 7 fixtures and the tokens of 01, 03 and 07 are equal to MLX; 02 (5.2 s, 320 frames) differs from the second token on (`equipped` for `Quip`, 19 tokens for 20) and 04 (2.0 s, 320 frames) repeats `una B,` up to the limit of 224 tokens. 04 gives `Una B. Una B.` at 384 frames, `Una vez.` at 512, `una vez` at 768 and the `Una vez` of MLX at 640, 1024 and 1280.

## Server

```sh
make serve
```

`node server/server.mjs` listens on `http://127.0.0.1:11603` (`PORT` changes the port), starts `build/asm-whisper --serve-stdio` and sends it one request at a time. The engine exits when the server does: the server kills it on exit, and the engine stops at the end of its input.

- `POST /v1/audio/transcriptions?languages=es,en` with `content-type: application/octet-stream` and a body of raw 16 kHz mono s16le samples, at most 30 s, answers `{"text":"...","language":"es","seconds":12.12}`; `language` is one of the listed codes (any of the 100 without `languages`) and `seconds` is the length of the audio. Errors answer `{"error":{"message":"..."}}` with 400 (unknown code, empty or odd body), 413 (more than 30 s) or 415.
- `GET /v1/models` answers 200 when the model is loaded and 503 before.

```sh
tail -c +45 tests/fixtures/01.wav | curl -s 'http://127.0.0.1:11603/v1/audio/transcriptions?languages=es,en' -H 'content-type: application/octet-stream' --data-binary @-
```

The stdio protocol: the engine writes `R\n` when the model is loaded. A request is the line `T <samples> <codes>\n` (`-` for all languages) followed by `<samples>` s16le samples. The answer is the line `O <code> <text bytes> <token id>...\n` followed by the text, or the line `X <message>\n`.

## Checks

`make check` (`scripts/check.sh`, about 50 seconds) runs the kernel tests of `../lib`, `make enctest` (log-mel and encoder output of the 7 fixtures against MLX) and `tests/check.mjs`:

- `logits`: the 51866 logits after the 4-token prompt for fixtures 01 to 03 against `NN.logits`, cosine at least 0.999 and the same top token after suppression.
- `decode`, over the stdio protocol: the detected language of all 7 fixtures without a restriction and with `es,en`, `en,ru` and `es,ru` (silence and noise only have to give one of the two); the token ids and the text of fixtures 01, 02, 03, 04 and 07.
- `http`: starts the server on a free port, posts the samples of 01 with `languages=es,en`, compares the answer, expects 400 for an unknown code, stops the server and checks that the engine process is gone.

The fixtures in `tests/fixtures/` come from `mlx_whisper` in fp32. Agreement: logit cosine 1.000000 for 01 to 03; the language of all 7 fixtures and the 41, 20, 37, 2 and 41 token ids and the text of the 5 speech fixtures are equal to MLX.

## Numbers

Apple M4 Pro, 48 GB, Low Power mode (`pmset` `powermode 1`), 2026-12-18, with a browser running. `make profile` (`build/asm-whisper --profile`), the best of 3 runs after a warm-up, without the time the process takes to start and read the weights:

- 2.0 s clip, 2 tokens: 668 ms; log-mel 4, encoder 642, cross-attention keys and values 10, language detection 3, decoding 10 (1.95 per decoder step: the 3 prompt tokens after the language step, then one step per output token)
- 12.1 s clip, 41 tokens: 772 ms; log-mel 4, encoder 665, cross-attention keys and values 10, language detection 3, decoding 91 (2.06 per step)
- 19.3 s clip, 41 tokens: 752 ms; log-mel 3, encoder 645, cross-attention keys and values 11, language detection 3, decoding 90 (2.04 per step)

Peak resident set 1.58 GB. The encoder takes the same time for every clip because it runs over 30 s. The same binary gave encoder times from 620 to 710 ms in other runs of the session.

Against `mlx_whisper.transcribe` (mlx-whisper 0.4.3, mlx 0.33.0, fp16, `temperature=0.0`, `without_timestamps=True`) on the same weights, alternating the two in one session, best of 3 after a warm-up; ours vs mlx-whisper:

- 2.0 s clip: 676 ms vs 1126 ms
- 12.1 s clip: 769 ms vs 1205 ms
- 19.3 s clip: 771 ms vs 1214 ms

On 90 read sentences from the FLEURS dev set (30 ids present in Spanish, English and Russian, 3 to 16 s), ours through `server/server.mjs` with `languages=es,en,ru` vs `mlx_whisper.transcribe` with its defaults: mean time per utterance 773, 748, 781 ms vs 1258, 1225, 1268 ms; word error rate against the FLEURS transcripts 3.2, 2.9, 4.1 % vs 3.1, 2.7, 4.3 % (3.4 vs 3.3 over all); language right on all 90 for both, and on the first 2 s of each clip 97.8 % for both. In an earlier session of the same day, before this engine existed, mlx-whisper took 834 ms on the 2 s cuts.

`WHISPER_FRAMES=auto make profile`:

- 2.0 s clip, 320 frames: 560 ms; encoder 113, cross-attention keys and values 2, language detection 2, decoding 439 for the 224 tokens of the wrong output (1.93 per step)
- 12.1 s clip, 672 frames, 41 tokens: 324 ms; encoder 231, cross-attention keys and values 4, language detection 2, decoding 83 (1.88 per step)
- 19.3 s clip, 1024 frames, 41 tokens: 502 ms; encoder 404, cross-attention keys and values 7, language detection 2, decoding 85 (1.93 per step)

## Measurements

Same machine and day. Before the changes below `make profile` gave 896, 1208 and 1207 ms for the three clips (encoder 834, 880 and 884, 7.0, 6.9 and 6.8 ms per decoder step). `build/enc_driver --profile models/whisper-large-v3-turbo tests/fixtures 04` times the encoder and, with one command buffer per stage, the attention stage (LayerNorm, the q, k, v and o products, `af`) and the MLP stage (LayerNorm and two products, 1.97e10 multiply-adds) of a block; best of 3, ms per block. Runs of one binary differ by 5 %, so a variant is compared with the kept kernel measured next to it.

The `mf` kernel has the layout of `mh`: 64 rows by 32 tokens per threadgroup of 4 simdgroups, 32 inputs per step, the weight tile in half precision stored transposed, float accumulation; its activation tile is float. The MLP stage went from 15.82 to 10.15 ms, that is from 1.24e12 to 1.94e12 multiply-adds per second (3.87 TFLOPS); the attention stage from 11.60 to 9.40 and the encoder of the 2.0 s clip from 889 to 643 ms. `../lib/build/bench_mv 64 1487 h` gave 3.63 to 3.76 TFLOPS for `mh` in this session (6.5 in `../nanbeige/README.md`). Encoder output against MLX on fixture 07: cosine 1.000000, largest difference 0.0006, as before. MLP stage of the variants that were not kept:

- half activation tile: 10.09 against 10.34, and the encoder output of 07 falls to cosine 0.999214, largest difference 0.15
- bfloat16 activation tile: 10.11; cosine 0.962 on 07, `enctest` fails
- 128 rows by 64 tokens per threadgroup of 512 threads, half activation tile: 12.88 against 10.03
- half accumulation over each step of 32 inputs, added to a float sum: 12.08 against 10.09
- no tiles, `simdgroup_load` from the weight and activation buffers: 16.66
- weight tile stored by rows and loaded transposed: 10.95
- the tiles loaded once (a wrong result that shows the cost of the loads): 8.17

A decoder step took 6.35 ms with the new `mf`. With `m1` (4 rows per simdgroup, each thread takes every 32nd group of 4 inputs) for its products, the 51866 by 1280 output projection included, it took 4.2 ms. Dispatching one kernel twice per step showed where that went: 0.71 ms per cross-attention over 1500 keys (64 threads per head), 0.37 ms for the output projection, 0.01 ms for a LayerNorm. `a1` now runs 1024 threads per head, the keys of each head cut into 16 interleaved splits for the value sum: 2.0 ms per step.

`af` (32 queries of one head per threadgroup, float K and V tiles of 32 keys) is unchanged. Attention stage of the variants, with the MLP stage of the same run in brackets:

- half K and V tiles of 64 keys and `fast::exp2`: 10.70 (10.43), against 9.40 (10.15)
- `fast::exp2` only: 9.62 (10.46)
- half K and V tiles of 32 keys: 9.92 (10.24)

One command buffer for the 32 blocks instead of one per block: encoder 643.6 against 642.7 ms; it was not kept.
