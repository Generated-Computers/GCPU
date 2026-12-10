CC = cc
CFLAGS = -std=c99 -Wall -Wextra -O2
CPPFLAGS = -D_POSIX_C_SOURCE=200809L

OBJ = build/main.o build/wrap.o

all: build/wrapln

build/wrapln: $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ)

build/%.o: src/%.c src/wrap.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -c -o $@ $<

build:
	mkdir -p build

test: build/wrapln
	sh tests/run_tests.sh build/wrapln

clean:
	rm -rf build

.PHONY: all test clean
