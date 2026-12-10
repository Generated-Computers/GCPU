# geom: a small 2-D geometry library (build/libgeom.a), the geomcalc tool and its tests.
CC = cc
CFLAGS = -std=c99 -Wall -Wextra -O2
CPPFLAGS = -Iinclude
LDLIBS = -lm

LIB_SRC = $(wildcard src/lib/*.c)
LIB_OBJ = $(patsubst src/lib/%.c,build/obj/%.o,$(LIB_SRC))

all: dirs libgeom.a build/geomcalc

dirs:
	mkdir -p build/obj

libgeom.a: $(LIB_OBJ)
	ar rcs build/libgeom.a $(LIB_OBJ)

build/obj/%.o: src/lib/%.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -c -o $@ $<

build/obj/main.o: src/app/main.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -c -o $@ $<

build/geomcalc: build/obj/main.o
	$(CC) -o $@ build/obj/main.o -Lbuild -lgeom $(LDLIBS)

build/test_geom: tests/test_geom.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ tests/test_geom.c -Lbuild -lgeom $(LDLIBS)

test: build/test_geom
	./build/test_geom

clean:
	rm -rf build

.PHONY: all dirs test clean
