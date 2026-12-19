CC = clang
CFLAGS = -O2 -arch arm64 -Wall -Wextra
ASFLAGS =
LDFLAGS = -Wl,-x -Wl,-S
MODEL = models/muse-glimmer-1.5-30b
GGUF = $(MODEL)/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
WEIGHTS = $(MODEL)/weights.asmbin
LIB = ../lib
LIBA = $(LIB)/build/libasmllm.a
TOK_OBJS = build/pretok.o build/unicode_tables.o
GPU_LIBS = -framework Metal -framework Foundation -lobjc
ENGINE_OBJS = build/main.o build/load.o build/model.o build/serve.o build/prof.o $(TOK_OBJS)

.PHONY: all debug weights tok test weightstest toktest forwardtest longtest check serve clean FORCE
all: build/asm-llm build/gguf2glimmer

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

build/gguf2glimmer: tools/gguf2glimmer.c tools/gguf.h src/defs.h
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ tools/gguf2glimmer.c

weights: $(WEIGHTS)

$(WEIGHTS): FORCE | build/gguf2glimmer
	build/gguf2glimmer $(GGUF) $@

tok: $(MODEL)/tokenizer.bin

$(MODEL)/tokenizer.bin: $(LIB)/tools/tokidx.mjs $(MODEL)/tokenizer.json
	node $(LIB)/tools/tokidx.mjs $(MODEL)

test:
	$(MAKE) -C $(LIB) test

weightstest: build/weights_driver $(WEIGHTS)
	build/weights_driver $(MODEL) $(GGUF)

build/weights_driver: tests/weights_driver.c tools/gguf.h build/load.o $(LIBA)
	$(CC) $(CFLAGS) $(GPU_LIBS) -o $@ tests/weights_driver.c build/load.o $(LIBA)

toktest: build/tok_driver $(MODEL)/tokenizer.bin
	@fail=0; for f in tests/fixtures/tok/*.txt; do \
		build/tok_driver $(MODEL) $$f | cmp -s - $${f%.txt}.ids || { echo "FAIL $$f"; fail=1; }; \
	done; [ $$fail = 0 ] && echo "toktest ok"

build/tok_driver: tests/tok_driver.c $(TOK_OBJS) $(LIBA)
	$(CC) $(CFLAGS) -o $@ tests/tok_driver.c $(TOK_OBJS) $(LIBA)

forwardtest: build/forward_driver $(WEIGHTS)
	build/forward_driver $(MODEL) tests/fixtures

longtest: build/forward_driver $(WEIGHTS)
	build/forward_driver $(MODEL) tests/fixtures 04 05

build/forward_driver: tests/forward_driver.c build/load.o build/model.o build/prof.o $(LIBA)
	$(CC) $(CFLAGS) $(GPU_LIBS) -o $@ tests/forward_driver.c build/load.o build/model.o build/prof.o $(LIBA)

check: build/asm-llm
	scripts/check.sh

serve: build/asm-llm $(MODEL)/tokenizer.bin $(WEIGHTS)
	node $(LIB)/server/server.mjs

clean:
	rm -rf build
	$(MAKE) -C $(LIB) clean
