CC = cc
CFLAGS = -std=c99 -Wall -Wextra -O2

SRCS = src/main.c src/count.c
OBJS = $(SRCS:src/%.c=build/%.o)
BIN = build/wordfreq

all: $(BIN)

$(BIN): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS)

build/%.o: src/%.c
	@mkdir -p build
	$(CC) $(CFLAGS) -c $< -o $@

test:
	$(MAKE) all
	sh test/run_tests.sh $(BIN)

install: $(BIN)
	cp $(BIN) /usr/local/bin/wordfreq
	cp docs/wordfreq.1 /usr/local/share/man/man1/wordfreq.1

clean:
	rm -f $(BIN)

.PHONY: all clean
