CC = clang
CFLAGS = -O2 -arch arm64 -Wall -Wextra
ASFLAGS =
MODEL = models/whisper-large-v3-turbo
LIB = ../lib
LIBA = $(LIB)/build/libasmllm.a
GPU_LIBS = -framework Metal -framework Foundation -lobjc
OBJS = build/load.o build/encoder.o build/decoder.o
LDFLAGS = -Wl,-x -Wl,-S

.PHONY: all enctest profile check serve clean FORCE
all: build/asm-whisper

build/asm-whisper: build/main.o $(OBJS) $(LIBA)
	$(CC) -arch arm64 $(LDFLAGS) $(GPU_LIBS) -o $@ build/main.o $(OBJS) $(LIBA)

$(LIBA): FORCE
	$(MAKE) -C $(LIB)

build/%.o: src/%.S src/defs.h $(LIB)/lib.h
	mkdir -p build
	$(CC) -arch arm64 $(ASFLAGS) -Isrc -c -o $@ $<

build/encoder.o: build/meltab.bin
build/decoder.o: build/tables.bin

build/meltab.bin: tools/meltab.mjs
	mkdir -p build
	node tools/meltab.mjs $@

build/tables.bin: tools/tables.mjs tests/fixtures/index.json $(MODEL)/vocab.json
	mkdir -p build
	node tools/tables.mjs tests/fixtures/index.json $(MODEL)/vocab.json $@

build/enc_driver: tests/enc_driver.c src/defs.h $(OBJS) $(LIBA)
	$(CC) $(CFLAGS) $(GPU_LIBS) -o $@ tests/enc_driver.c $(OBJS) $(LIBA)

enctest: build/enc_driver
	build/enc_driver $(MODEL) tests/fixtures

profile: build/asm-whisper
	build/asm-whisper --profile tests/fixtures/04.wav tests/fixtures/01.wav tests/fixtures/07.wav

check: build/asm-whisper build/enc_driver
	scripts/check.sh

serve: build/asm-whisper
	node server/server.mjs

clean:
	rm -rf build
	$(MAKE) -C $(LIB) clean
