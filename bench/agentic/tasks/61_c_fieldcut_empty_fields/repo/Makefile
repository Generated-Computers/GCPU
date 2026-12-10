CC = cc
CFLAGS = -std=c99 -Wall -Wextra -O2
CPPFLAGS = -Iinclude -D_POSIX_C_SOURCE=200809L

OBJ = build/main.o build/split.o build/readline.o

all: build/fieldcut

build/fieldcut: $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ)

build/%.o: src/%.c include/split.h include/readline.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -c -o $@ $<

build/test_split: tests/test_split.c build/split.o
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ tests/test_split.c build/split.o

build:
	mkdir -p build

test: build/fieldcut build/test_split
	./build/test_split
	sh tests/run_tests.sh build/fieldcut

clean:
	rm -rf build

.PHONY: all test clean
