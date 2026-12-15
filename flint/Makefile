CC = clang
CFLAGS = -O2 -arch arm64 -Wall -Wextra
ASFLAGS =
LDFLAGS = -Wl,-x -Wl,-S
MODEL = models/flint-v1.1
LIB = ../lib
LIBA = $(LIB)/build/libasmllm.a
TOK_OBJS = build/pretok.o build/unicode_tables.o
GPU_LIBS = -framework Metal -framework Foundation -lobjc
ENGINE_OBJS = build/main.o build/load.o build/model.o build/serve.o build/prof.o $(TOK_OBJS)

.PHONY: all debug tok unicode test loadtest toktest pretoktest forwardtest servetest gputest check bench serve clean FORCE
all: build/asm-llm

debug:
	$(MAKE) -B build/asm-llm ASFLAGS=-g LDFLAGS=

build/asm-llm: $(ENGINE_OBJS) $(LIBA)
	$(CC) -arch arm64 $(LDFLAGS) $(GPU_LIBS) -o $@ $(ENGINE_OBJS) $(LIBA)

$(LIBA): FORCE
	$(MAKE) -C $(LIB)

vpath %.S src $(LIB)/engine

build/%.o: %.S src/defs.h $(LIB)/lib.h
	mkdir -p build
	$(CC) -arch arm64 $(ASFLAGS) -Isrc -c -o $@ $<

tok: $(MODEL)/tokenizer.bin

$(MODEL)/tokenizer.bin: $(LIB)/tools/tokidx.mjs $(MODEL)/tokenizer.json
	node $(LIB)/tools/tokidx.mjs $(MODEL)

unicode:
	node tools/gen_unicode.mjs

test:
	$(MAKE) -C $(LIB) test

pretoktest: build/pretok_driver
	tests/pretok_test.sh

build/pretok_driver: tests/pretok_driver.c $(TOK_OBJS)
	$(CC) $(CFLAGS) -o $@ tests/pretok_driver.c $(TOK_OBJS)

forwardtest: build/forward_driver
	build/forward_driver $(MODEL) tests/fixtures 01

build/forward_driver: tests/forward_driver.c build/load.o build/model.o build/prof.o $(LIBA)
	$(CC) $(CFLAGS) $(GPU_LIBS) -o $@ tests/forward_driver.c build/load.o build/model.o build/prof.o $(LIBA)

servetest: build/serve_driver $(MODEL)/tokenizer.bin
	node tests/serve_test.mjs

build/serve_driver: tests/serve_driver.c build/load.o build/model.o build/serve.o build/prof.o $(TOK_OBJS) $(LIBA)
	$(CC) $(CFLAGS) $(GPU_LIBS) -o $@ tests/serve_driver.c build/load.o build/model.o build/serve.o build/prof.o $(TOK_OBJS) $(LIBA)

loadtest: build/load_driver
	build/load_driver $(MODEL)

build/load_driver: tests/load_driver.c build/load.o
	$(CC) $(CFLAGS) -o $@ tests/load_driver.c build/load.o

toktest: build/tok_driver $(MODEL)/tokenizer.bin
	@fail=0; for f in tests/fixtures/tok/*.txt; do \
		build/tok_driver $(MODEL) $$f | cmp -s - $${f%.txt}.ids || { echo "FAIL $$f"; fail=1; }; \
	done; [ $$fail = 0 ] && echo "toktest ok"

build/tok_driver: tests/tok_driver.c $(TOK_OBJS) $(LIBA)
	$(CC) $(CFLAGS) -o $@ tests/tok_driver.c $(TOK_OBJS) $(LIBA)

gputest: build/gpu_driver
	build/gpu_driver $(MODEL)

build/gpu_driver: tests/gpu_driver.c build/load.o $(LIBA)
	$(CC) $(CFLAGS) $(GPU_LIBS) -o $@ tests/gpu_driver.c build/load.o $(LIBA)

build/logitcmp: tests/logitcmp.c
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ $<

check: build/asm-llm
	scripts/check.sh

bench: build/asm-llm
	scripts/bench.sh

serve: build/asm-llm $(MODEL)/tokenizer.bin
	node $(LIB)/server/server.mjs

clean:
	rm -rf build
	$(MAKE) -C $(LIB) clean
