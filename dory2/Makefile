CC = clang
CFLAGS = -O2 -arch arm64 -Wall -Wextra
ASFLAGS =
LDFLAGS = -Wl,-x -Wl,-S
MODEL = models/dory2.0-4b
GGUF = $(MODEL)/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
LIB = ../lib
LIBA = $(LIB)/build/libasmllm.a
TOK_OBJS = build/pretok.o build/unicode_tables.o
GPU_LIBS = -framework Metal -framework Foundation -lobjc
ENGINE_OBJS = build/main.o build/load.o build/model.o build/serve.o build/prof.o $(TOK_OBJS)

.PHONY: all debug tok toktest reftest forwardtest looptest longtest check serve clean FORCE
all: build/asm-llm build/ref

debug:
	$(MAKE) -B build/asm-llm ASFLAGS=-g LDFLAGS=

build/asm-llm: $(ENGINE_OBJS) $(LIBA)
	$(CC) -arch arm64 $(LDFLAGS) $(GPU_LIBS) -o $@ $(ENGINE_OBJS) $(LIBA)

$(LIBA): FORCE
	$(MAKE) -C $(LIB)

vpath %.S src ../flint/src $(LIB)/engine

build/%.o: %.S src/defs.h $(LIB)/lib.h
	mkdir -p build
	$(CC) -arch arm64 $(ASFLAGS) -Isrc -c -o $@ $<

build/ref: tests/ref.c ../glimmer/tools/gguf.h
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ tests/ref.c

reftest: build/ref
	build/ref -c $(GGUF) tests/fixtures/gen/01

tok: $(MODEL)/tokenizer.bin

$(MODEL)/tokenizer.bin: $(LIB)/tools/tokidx.mjs $(MODEL)/tokenizer.json
	node $(LIB)/tools/tokidx.mjs $(MODEL)

toktest: build/tok_driver $(MODEL)/tokenizer.bin
	@fail=0; for f in tests/fixtures/tok/*.txt; do \
		build/tok_driver $(MODEL) $$f | cmp -s - $${f%.txt}.ids || { echo "FAIL $$f"; fail=1; }; \
	done; [ $$fail = 0 ] && echo "toktest ok"

build/tok_driver: tests/tok_driver.c $(TOK_OBJS) $(LIBA)
	$(CC) $(CFLAGS) -o $@ tests/tok_driver.c $(TOK_OBJS) $(LIBA)

forwardtest: build/forward_driver
	build/forward_driver $(MODEL) tests/fixtures

looptest: build/forward_driver build/ref
	mkdir -p build/loop1/gen
	cp tests/fixtures/gen/01.ids build/loop1/gen/
	build/ref -k 1 -w $(GGUF) build/loop1/gen/01 >/dev/null
	LOOPS=1 build/forward_driver $(MODEL) build/loop1 01

longtest: build/forward_driver
	build/forward_driver $(MODEL) tests/fixtures 04

build/forward_driver: tests/forward_driver.c build/load.o build/model.o build/prof.o $(LIBA)
	$(CC) $(CFLAGS) $(GPU_LIBS) -o $@ tests/forward_driver.c build/load.o build/model.o build/prof.o $(LIBA)

check: build/asm-llm
	scripts/check.sh

serve: build/asm-llm $(MODEL)/tokenizer.bin
	node $(LIB)/server/server.mjs

clean:
	rm -rf build
