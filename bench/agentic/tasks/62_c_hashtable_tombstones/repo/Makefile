CC = cc
CFLAGS = -std=c99 -Wall -Wextra -O2 -g
CPPFLAGS = -Iinclude -D_POSIX_C_SOURCE=200809L

all: build/wcount

build/%.o: src/%.c include/ht.h include/words.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -c -o $@ $<

build/wcount: build/wcount.o build/ht.o build/words.o
	$(CC) $(CFLAGS) -o $@ $^

build/test_ht: tests/test_ht.c build/ht.o
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $^

build:
	mkdir -p build

test: build/wcount build/test_ht
	./build/test_ht
	sh tests/run_cli.sh build/wcount

clean:
	rm -rf build

.PHONY: all test clean
