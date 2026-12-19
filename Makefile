CC = clang
CFLAGS = -O2 -arch arm64 -Wall -Wextra
ASFLAGS =
LDFLAGS = -Wl,-x -Wl,-S
ENGINE_OBJS = build/main.o build/model.o build/attn.o build/threads.o build/tokenizer.o build/matmul.o build/math.o build/sample.o build/prof.o

.PHONY: all debug
all: build/asm-llm

debug:
	$(MAKE) -B build/asm-llm ASFLAGS=-g LDFLAGS=

build/asm-llm: $(ENGINE_OBJS)
	$(CC) -arch arm64 $(LDFLAGS) -o $@ $(ENGINE_OBJS)

.PHONY: serve servertest
serve: build/asm-llm
	node server/server.mjs

servertest:
	node server/server-test.mjs

.PHONY: translate translate-check
translate:
	[ -f hymt/models/hy-mt3-1.8b/model.safetensors ] || hymt/scripts/download.sh
	[ -f whisper/models/whisper-large-v3-turbo/weights.safetensors ] || whisper/scripts/download.sh
	node translate/server.mjs

translate-check:
	node translate/tests/test.mjs

.PHONY: bwprobe bench clean

bench:
	scripts/bench.sh

bwprobe: build/bwprobe
	build/bwprobe

build/bwprobe: tools/bwprobe.c
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ $<

.PHONY: convert
convert: models/qwen3-0.6b-q8_0.asmbin

models/qwen3-0.6b-q8_0.asmbin: build/gguf2asmbin models/Qwen3-0.6B-Q8_0.gguf
	build/gguf2asmbin models/Qwen3-0.6B-Q8_0.gguf $@

build/gguf2asmbin: tools/gguf2asmbin.c
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ $<

.PHONY: ref parity
ref: build/ref

parity: build/ref build/logitcmp build/asm-llm
	tests/parity.sh
	tests/parity.sh --block

build/ref: tests/ref.c
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ $<

build/logitcmp: tests/logitcmp.c
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ $<

.PHONY: test
test: build/test_kernels
	build/test_kernels

build/test_kernels: tests/test_kernels.c build/matmul.o build/math.o build/sample.o src/defs.h
	$(CC) $(CFLAGS) -o $@ tests/test_kernels.c build/matmul.o build/math.o build/sample.o

build/%.o: src/%.S src/defs.h
	mkdir -p build
	$(CC) -arch arm64 $(ASFLAGS) -c -o $@ $<

clean:
	rm -rf build
