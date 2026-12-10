# Builds the shared library that fastats/_lib.py loads with ctypes.
CC = cc
CFLAGS = -O2 -Wall -Wextra -std=c99
LIB = fastats/libfstats.so

all: $(LIB)

$(LIB): csrc/fstats.c csrc/fstats.h
	$(CC) $(CFLAGS) -fPIC -shared -o $@ csrc/fstats.c -lm

test: all
	python3 -m unittest discover -s tests -v

clean:
	rm -f $(LIB)

.PHONY: all test clean
