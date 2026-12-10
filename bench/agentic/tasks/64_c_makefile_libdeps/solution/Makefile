# geom: a small 2-D geometry library (build/libgeom.a), the geomcalc tool and its tests.
CC = cc
CFLAGS = -std=c99 -Wall -Wextra -O2
CPPFLAGS = -Iinclude
DEPFLAGS = -MMD -MP
LDLIBS = -lm

LIB = build/libgeom.a
LIB_SRC = $(wildcard src/lib/*.c)
LIB_OBJ = $(patsubst src/lib/%.c,build/obj/%.o,$(LIB_SRC))
ALL_OBJ = $(LIB_OBJ) build/obj/main.o build/obj/test_geom.o

all: $(LIB) build/geomcalc

$(LIB): $(LIB_OBJ)
	rm -f $@
	ar rcs $@ $(LIB_OBJ)

build/obj/%.o: src/lib/%.c | build/obj
	$(CC) $(CPPFLAGS) $(DEPFLAGS) $(CFLAGS) -c -o $@ $<

build/obj/main.o: src/app/main.c | build/obj
	$(CC) $(CPPFLAGS) $(DEPFLAGS) $(CFLAGS) -c -o $@ $<

build/obj/test_geom.o: tests/test_geom.c | build/obj
	$(CC) $(CPPFLAGS) $(DEPFLAGS) $(CFLAGS) -c -o $@ $<

build/geomcalc: build/obj/main.o $(LIB)
	$(CC) -o $@ build/obj/main.o $(LIB) $(LDLIBS)

build/test_geom: build/obj/test_geom.o $(LIB)
	$(CC) -o $@ build/obj/test_geom.o $(LIB) $(LDLIBS)

build/obj:
	mkdir -p $@

test: build/test_geom
	./build/test_geom

clean:
	rm -rf build

.PHONY: all test clean

-include $(ALL_OBJ:.o=.d)
