CC = clang
CFLAGS = -O2 -arch arm64 -Wall -Wextra
ASFLAGS =
OBJS = build/matmul4.o build/math.o build/attn.o build/sample.o build/threads.o build/gpu.o build/tokenizer.o

.PHONY: all test bench clean
all: build/libasmllm.a

build/libasmllm.a: $(OBJS)
	rm -f $@
	ar rcs $@ $(OBJS)

build/%.o: %.S lib.h
	mkdir -p build
	$(CC) -arch arm64 $(ASFLAGS) -c -o $@ $<

build/gpu.o: gpu.metal

test: build/test_matmul4 build/test_math
	build/test_matmul4
	build/test_math

build/test_matmul4: tests/test_matmul4.c build/matmul4.o
	$(CC) $(CFLAGS) -o $@ tests/test_matmul4.c build/matmul4.o

bench: build/bench_mv build/bench_attn
	build/bench_mv 64
	build/bench_mv 32
	build/bench_mv 64 1487
	build/bench_mv 32 1487
	build/bench_mv 64 8 q
	build/bench_attn 370
	build/bench_attn 10403
	build/bench_attn 10403 8
	build/bench_attn 10403 2048

build/bench_%: tests/bench_%.c build/gpu.o
	$(CC) $(CFLAGS) -framework Metal -framework Foundation -lobjc -o $@ $< build/gpu.o

build/test_math: tests/test_math.c build/math.o build/attn.o build/sample.o
	$(CC) $(CFLAGS) -o $@ tests/test_math.c build/math.o build/attn.o build/sample.o

clean:
	rm -rf build
