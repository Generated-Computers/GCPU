CC ?= cc
CFLAGS ?= -std=c99 -Wall -Wextra -O2
CPPFLAGS += -Iinclude

BUILD = build
LIB_OBJS = $(BUILD)/ringbuf.o

all: $(BUILD)/demo

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/ringbuf.o: src/ringbuf.c include/ringbuf.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD)/demo: src/demo.c $(LIB_OBJS) include/ringbuf.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) src/demo.c $(LIB_OBJS) -o $@

$(BUILD)/test_rb: tests/test_rb.c $(LIB_OBJS) include/ringbuf.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_rb.c $(LIB_OBJS) -o $@

test: $(BUILD)/test_rb
	./$(BUILD)/test_rb

clean:
	rm -rf $(BUILD)

.PHONY: all test clean
