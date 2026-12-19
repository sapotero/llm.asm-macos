CC = clang
CFLAGS = -O2 -arch arm64 -Wall -Wextra
ASFLAGS =
LDFLAGS = -Wl,-x -Wl,-S
MODEL = models/hy-mt3-1.8b
LIB = ../lib
LIBA = $(LIB)/build/libasmllm.a
TOK_OBJS = build/pretok.o build/unicode_tables.o
GPU_LIBS = -framework Metal -framework Foundation -lobjc
ENGINE_OBJS = build/main.o build/load.o build/model.o build/serve.o build/prof.o $(TOK_OBJS)

.PHONY: all debug tok test toktest rendertest forwardtest check serve clean FORCE
all: build/asm-llm

debug:
	$(MAKE) -B build/asm-llm ASFLAGS=-g LDFLAGS=

build/asm-llm: $(ENGINE_OBJS) $(LIBA)
	$(CC) -arch arm64 $(LDFLAGS) $(GPU_LIBS) -o $@ $(ENGINE_OBJS) $(LIBA)

$(LIBA): FORCE
	$(MAKE) -C $(LIB)

vpath %.S src $(LIB)/engine ../flint/src

build/%.o: %.S src/defs.h $(LIB)/lib.h
	mkdir -p build
	$(CC) -arch arm64 $(ASFLAGS) -Isrc -c -o $@ $<

tok: $(MODEL)/tokenizer.bin

$(MODEL)/tokenizer.bin: $(LIB)/tools/tokidx.mjs $(MODEL)/tokenizer.json
	node $(LIB)/tools/tokidx.mjs $(MODEL)

test:
	$(MAKE) -C $(LIB) test

forwardtest: build/forward_driver
	build/forward_driver --no-gpu $(MODEL) tests/fixtures 01

build/forward_driver: tests/forward_driver.c build/load.o build/model.o build/prof.o $(LIBA)
	$(CC) $(CFLAGS) $(GPU_LIBS) -o $@ tests/forward_driver.c build/load.o build/model.o build/prof.o $(LIBA)

toktest: build/tok_driver $(MODEL)/tokenizer.bin
	@fail=0; for f in tests/fixtures/tok/*.txt; do \
		build/tok_driver $(MODEL) $$f | cmp -s - $${f%.txt}.ids || { echo "FAIL $$f"; fail=1; }; \
	done; [ $$fail = 0 ] && echo "toktest ok"

build/tok_driver: tests/tok_driver.c $(TOK_OBJS) $(LIBA)
	$(CC) $(CFLAGS) -o $@ tests/tok_driver.c $(TOK_OBJS) $(LIBA)

rendertest:
	node tests/render_test.mjs

check: build/asm-llm
	scripts/check.sh

serve: build/asm-llm $(MODEL)/tokenizer.bin
	node $(LIB)/server/server.mjs

clean:
	rm -rf build
	$(MAKE) -C $(LIB) clean
