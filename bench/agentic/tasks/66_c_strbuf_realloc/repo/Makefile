CC = cc
CFLAGS = -std=c99 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -O2 -g -Iinclude
BUILD = build

all: $(BUILD)/tmpl

$(BUILD)/tmpl: src/main.c src/tmpl.c src/strbuf.c include/strbuf.h include/tmpl.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ src/main.c src/tmpl.c src/strbuf.c

$(BUILD)/test_strbuf: tests/test_strbuf.c src/strbuf.c include/strbuf.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ tests/test_strbuf.c src/strbuf.c

$(BUILD):
	mkdir -p $@

# glibc's malloc checking (MALLOC_CHECK_/MALLOC_PERTURB_) catches many heap overruns and use-after-free bugs
test: $(BUILD)/tmpl $(BUILD)/test_strbuf
	MALLOC_CHECK_=3 MALLOC_PERTURB_=165 ./$(BUILD)/test_strbuf
	MALLOC_CHECK_=3 MALLOC_PERTURB_=165 sh tests/run_tmpl.sh ./$(BUILD)/tmpl

clean:
	rm -rf $(BUILD)

.PHONY: all test clean
