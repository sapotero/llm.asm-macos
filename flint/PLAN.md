# Plan

Speed work on the Flint 1.1 engine. One job at a time, in order. Each job is one branch, one pull request.

## Baseline

Apple M4 Pro, 48 GB, High Power, 10 threads, 2026-12-03, `rec` 0.1.3 for comparison.

- Decode, 300-token prompt: 103.8 tok/s, `rec` 131.2 tok/s.
- Decode, 2000-token prompt: 98.3 tok/s, `rec` 124.0 tok/s.
- Decode, 129807-token prompt: about 20 tok/s; `rec` 32 tokens in 1.057 s including the first token.
- First token, 129807-token prompt: 589.5 s, `rec` 480.5 s.

## Rules for every job

- Read the named `rec` source first and write down what it does, with file and line. The clone is read-only data.
- Measure before and after with the same command, five runs, report the median. One model process at a time.
- Keep a change only if the median improves by 2% or more and `make test`, `make gputest` and `make check` pass. Otherwise revert it and record the numbers in `docs/experiments-cpu.md` or `docs/experiments-gpu.md`.
- No new GPU kernel, no loop with a bound that is not a constant or a clamped parameter, no atomics or waits in a shader. Every GPU run goes under `perl -e 'alarm 60; exec @ARGV'`.
- No prompt longer than 32000 tokens in a job. The 130k measurement is made once for the README diagram.
- Weights stay memory-mapped from the safetensors files. No repacked copy of the weights.
- Port 11600 belongs to the running server. Do not use or stop it.

## Measurement commands

Run from `flint/`.

- Short decode: `bash -c 'build/asm-llm --tokens "$(cat tests/fixtures/gen/02.ids)" -n 256 --temp 0 2>&1 >/dev/null' | grep decode`
- Profile: the same command with `--profile`.
- Long decode: a 16000-token prompt (the ids of `tests/fixtures/gen/03.ids` eight times, comma-joined), `-n 64 --temp 0`, read the `decode` line.

## Jobs

### 1. Group reduce out of the inner loop of the decode matmul

- File: `../lib/matmul4.S`, rows path (`_matmul4_rows`, macros `gstep`, `reduce`). Profile of decode at a 300-token prompt: gate+up 27.20%, qkv 16.61%, down 15.30%, o_proj 14.46%, lm_head 8.84%, attention 7.71%. All but attention are this kernel.
- Since group 32 the rows path runs 238 instructions per 128 inputs (170 with group 64): four more `reduce` per chunk, each converting integer sums to float and applying one scale and one bias.
- Reference: `rec` `kernels/megakernel.py:171-196` (bias folded once per group as `b * sum(x)`, scale applied once per group after the integer dot).
- Try: keep the per-group integer sums of a row in a small buffer and apply scales and biases for all groups of the row in one vector pass after the loop. Measure with the short decode command and with `../lib/build/test_matmul4`.

### 2. Decode attention at long context

- Files: `../lib/attn.S` (`_attn_block`, `_attn_merge`), callers in `src/model.S`. Decode at a 16000-token prompt: 66.7 tok/s; at 129807 tokens about 20 tok/s.
- Reference: `rec` `kernels/megakernel.py:620-693` (partial pass per part of the sequence, online softmax with one exp per step, sinks start the running maximum), `:277-318` (merge), `:890-903` (number of parts), `kernels/kv_teams.py:80-145`.
- First profile the 16000-token decode and report bytes read per second in attention. Then try, one at a time: a different split of the sequence across threads; one pass over keys and values instead of two if the code does two.

### 3. Decode on the GPU

- Reference: `rec` `kernels/megakernel.py:823-975`, `resident_block.py:78-88`. It needs a resident kernel with barriers between phases. Not started without an explicit go from the owner.

### Later, not started

- Sliding-window prompt processing in 512-query tiles: `rec` `kernels/m4_max_prefill.py:86-104`.
- Sort prompt tokens by expert, one fused gate and up product per expert: `rec` `kernels/m4_max_prefill.py:49-144`.
- Speed against context length diagram for the README, measured once.
