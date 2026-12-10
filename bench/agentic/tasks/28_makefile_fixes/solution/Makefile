CC = cc
CFLAGS = -std=c99 -Wall -Wextra -O2
PREFIX ?= /usr/local
DESTDIR ?=

SRCS = src/main.c src/count.c
HDRS = src/wordfreq.h
OBJS = $(SRCS:src/%.c=build/%.o)
BIN = build/wordfreq

all: $(BIN)

$(BIN): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS)

build/%.o: src/%.c $(HDRS)
	@mkdir -p build
	$(CC) $(CFLAGS) -c $< -o $@

test: $(BIN)
	sh test/run_tests.sh $(BIN)

install: $(BIN)
	install -d $(DESTDIR)$(PREFIX)/bin $(DESTDIR)$(PREFIX)/share/man/man1
	install -m 755 $(BIN) $(DESTDIR)$(PREFIX)/bin/wordfreq
	install -m 644 docs/wordfreq.1 $(DESTDIR)$(PREFIX)/share/man/man1/wordfreq.1

clean:
	rm -rf build

.PHONY: all test install clean
