"""Differential test of GCPU's GPU C toolchain and GPU make against the host's GNU make 4.2.1 and gcc.

Every case is a small workspace plus a list of shell commands. The ORACLE runs them with /bin/bash -c on the host
(GNU make, gcc) in a temporary copy; the GPU runs them with the GPU shell + make + cvm (tcc for riscv64 and the
programs it builds) through cc_gpu_test (device code of agentd), or, for make-only cases, also through the host
build of the same shell (make_host_test). Host gcc is only the oracle here; it is never on the GCPU runtime path.

Comparison per command: exit status, and output (stdout + stderr in order) after normalising the temporary
directory to /workspace. Cases marked `cc` compare the exit status and the program output only where the
compiler's own diagnostics can differ (gcc and tcc word their warnings differently): such commands are wrapped
so that compiler output is discarded (2>/dev/null) or are listed in `loose`.

usage: python3 -I sandbox/tests/cc_diff.py [--gpu] [--host] [--only NAME,..] [--json OUT]
       env: CC_BIN (dir with cc_gpu_test / make_host_test), AGENTD_CC_FS, CUDA_VISIBLE_DEVICES
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GCPU = os.path.dirname(os.path.dirname(HERE))
TASKS = os.path.join(GCPU, "bench", "agentic", "tasks")
BIN = os.environ.get("CC_BIN", "/opt/gcpu-data/cc/bin")

CASES = []


def case(name, files, cmds, cc=False, loose=(), unordered=()):
    """loose: commands compared by exit status only; unordered: output compared as a sorted list of lines
    (GNU make 4.2.1's $(wildcard) is in directory order, which depends on the file system)."""
    CASES.append(dict(name=name, files=files, cmds=cmds, cc=cc, loose=set(loose), unordered=set(unordered)))


# ------------------------------------------------------------------ make-only cases
MK_BASIC = """all: out.txt

out.txt: src/a.txt src/b.txt | build
\tcat $^ > $@
\t@echo built $@ from $< and $(words $^) files

build:
\tmkdir -p build

clean:
\trm -f out.txt
\trm -rf build

.PHONY: all clean
"""
case("basic", {"Makefile": MK_BASIC, "src/a.txt": "A\n", "src/b.txt": "B\n"},
     ["make", "make", "touch src/b.txt && make", "make out.txt", "make clean", "make -n", "make nothere; echo rc=$?",
      "make -s", "make -B", "make -q; echo q=$?", "touch src/a.txt; make -q; echo q=$?", "make clean all"])

MK_PAT = """SRCS := $(wildcard src/*.in)
OBJS := $(patsubst src/%.in,obj/%.o,$(SRCS))
BIN = app
$(BIN): $(OBJS)
\tcat $(OBJS) > $@
\t@echo "linked $(notdir $@) <- $(words $^) objects: $^"
obj/%.o: src/%.in | obj
\ttr a-z A-Z < $< > $@
obj:
\tmkdir -p $@
static: one.s two.s
one.s two.s: %.s: src/%.in
\tcp $< $@ && echo static $* $@
.PHONY: clean static
clean:
\trm -rf obj $(BIN) *.s
"""
case("patterns", {"Makefile": MK_PAT, "src/one.in": "one\n", "src/two.in": "two\n", "src/three.in": "three\n"},
     ["make", "cat app", "make", "touch src/two.in && make", "make static", "make static", "make clean && make -n"])

MK_FUNC = r"""LIST = c b a b  d
EMPTY =
SP = $(EMPTY) $(EMPTY)
X := $(sort $(LIST))
$(info sort=[$(X)] words=$(words $(LIST)) first=$(firstword $(LIST)) last=$(lastword $(LIST)))
$(info word2=$(word 2,$(LIST)) list=$(wordlist 2,3,$(LIST)) strip=[$(strip $(LIST))])
$(info subst=$(subst b,B,$(LIST)) pat=$(patsubst %.c,%.o,a.c b.h c.c) ref=$(LIST:b=x))
F = src/a.c src/sub/b.h c.tar.gz README
$(info dir=$(dir $(F)) notdir=$(notdir $(F)))
$(info suffix=$(suffix $(F)) basename=$(basename $(F)))
$(info addprefix=$(addprefix p/,x y) addsuffix=$(addsuffix .c,x y) join=$(join a b c,1 2))
$(info filter=$(filter %.c %.h,$(F)) filter-out=$(filter-out %.c,$(F)) find=$(findstring tar,$(F))[$(findstring zz,$(F))])
$(info if=$(if $(EMPTY),yes,no) $(if x,yes,no) or=$(or $(EMPTY),b,c) and=$(and a,b,c)[$(and a,,c)])
$(info foreach=$(foreach v,1 2 3,<$(v)>) call=$(call rev,1,2))
rev = $(2) $(1)
$(info call2=$(call rev,1,2) value=$(value rev) origin=$(origin LIST) $(origin CC) $(origin NOPE) $(origin MAKE) flavor=$(flavor X) $(flavor LIST) $(flavor NOPE))
$(info shell=$(shell echo hi; echo there) wildcard=$(wildcard *.mk src/*.c) [$(wildcard none*)])
$(info abspath=$(abspath src/../src/./a.c) realpath=$(realpath src/a.c nothere))
all:
\t@echo done $(SP)x
""".replace("\\t", "\t")
case("functions", {"Makefile": MK_FUNC, "src/a.c": "x", "b.mk": "", "a.mk": ""}, ["make"])

MK_COND = """CC = gcc
MODE ?= debug
ifeq ($(MODE),debug)
  CFLAGS = -g
else ifeq ($(MODE),fast)
  CFLAGS = -O3
else
  CFLAGS = -O1
endif
ifdef VERBOSE
  V = loud
endif
ifndef QUIET
  Q = noisy
endif
ifneq "$(CC)" "cc"
  NOTCC = yes
endif
define TWO_LINES
echo first $(1)
echo second
endef
CFLAGS += -Wall
override LOCKED = fixed
A = $(B)
B = late
C := $(B)-$(A)
all: show
show:
\t@echo MODE=$(MODE) CFLAGS=$(CFLAGS) V=$(V) Q=$(Q) NOTCC=$(NOTCC) LOCKED=$(LOCKED) C=$(C)
\t$(call TWO_LINES,x)
tsv: CFLAGS += -DTSV
tsv: X = target-only
tsv:
\t@echo tsv $(CFLAGS) $(X)
.PHONY: all show tsv
"""
case("conditionals", {"Makefile": MK_COND},
     ["make", "make MODE=fast", "make MODE=other VERBOSE=1 QUIET=1", "make LOCKED=no CC=cc", "make tsv",
      "MODE=fast make", "make -e MODE=x show"])

MK_ERR = """all: a b c
a:
\t@echo making a
b:
\t@echo making b; false
c:
\t@echo making c
ign:
\t-false
\t@echo after
need: missing.txt
\t@echo never
loop1: loop2
\t@echo loop1
loop2: loop1
\t@echo loop2
.PHONY: all a b c ign need loop1 loop2
"""
case("errors", {"Makefile": MK_ERR},
     ["make; echo rc=$?", "make -k; echo rc=$?", "make ign; echo rc=$?", "make -i; echo rc=$?", "make need; echo rc=$?",
      "make loop1; echo rc=$?", "make -f nofile.mk; echo rc=$?", "rm Makefile; make; echo rc=$?"])

MK_TOP = """all:
\t$(MAKE) -C sub
\t@echo top level $(MAKELEVEL)
sub-quiet:
\t@$(MAKE) --no-print-directory -C sub inner
.PHONY: all sub-quiet
"""
MK_SUB = """inner:
\t@echo in sub level $(MAKELEVEL) curdir $(notdir $(CURDIR))
fail:
\tfalse
.PHONY: inner fail
"""
case("recursion", {"Makefile": MK_TOP, "sub/Makefile": MK_SUB},
     ["make", "make sub-quiet", "make -C sub", "make -C sub fail; echo rc=$?", "make -s"])

MK_INC = """-include gen.mk
-include missing.d
include common.mk
all: $(TARGETS)
\t@echo targets: $^
%.txt:
\t@echo creating $@ && echo $@ > $@
"""
case("include", {"Makefile": MK_INC, "common.mk": "TARGETS = a.txt b.txt\n# comment\n", "gen.mk": "TARGETS += c.txt\n"},
     ["make", "make", "cat a.txt c.txt"])

MK_UPTODATE = """prog: prog.src
\tcp $< $@
"""
case("uptodate", {"Makefile": MK_UPTODATE, "prog.src": "x\n"},
     ["make", "make", "make prog", "touch prog.src && make prog"])

MK_INSTALL = """PREFIX ?= /usr/local
DESTDIR ?=
BIN = tool
$(BIN): tool.sh
\tcp $< $@
install: $(BIN)
\tinstall -d $(DESTDIR)$(PREFIX)/bin $(DESTDIR)$(PREFIX)/share/doc
\tinstall -m 755 $(BIN) $(DESTDIR)$(PREFIX)/bin/$(BIN)
\tinstall -m 644 README $(DESTDIR)$(PREFIX)/share/doc/README
\tinstall -D -m 600 README $(DESTDIR)/etc/x/y/README
.PHONY: install
"""
case("install", {"Makefile": MK_INSTALL, "tool.sh": "#!/bin/sh\necho tool\n", "README": "readme\n"},
     ["make install DESTDIR=stage PREFIX=/opt/t && ls -lR stage | grep -v total | awk '{print $1, $NF}'",
      "install -m 600 README dst.txt && ls -l dst.txt | awk '{print $1}'", "install nothere x; echo rc=$?"])

MK_PHONYDIR = """test:
\t@echo running tests
"""
case("phony_vs_dir", {"Makefile": MK_PHONYDIR, "test/case1": "x\n"}, ["make test", "make"])

MK_MISC = """.DEFAULT_GOAL := second
first:
\t@echo first
second: ; @echo second $@
x = 1
x += 2
y ?= 3
y ?= 4
z != echo shell-assign
targets: first.t second.t
\t@echo $@: $? / $| / $+
first.t second.t:
\t@touch $@
sec: dup
dup:
\t@echo one
dup:
\t@echo two
.PHONY: first second targets sec dup
"""
case("misc", {"Makefile": MK_MISC},
     ["make", "make first second", "make targets", "make -p 2>/dev/null | grep -E '^(second|first):'", "make sec"],
     loose=("make sec",))

# ------------------------------------------------------------------ C cases (GPU only: the compiler)
HELLO = '#include <stdio.h>\nint main(void){printf("hello, world\\n");return 0;}\n'
SEMANTICS = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <stdint.h>
#include <math.h>
#include <stdarg.h>
#include <ctype.h>
struct S { char c; double d; int i; short s; };
struct B { unsigned a : 3; unsigned b : 5; signed c : 4; };
static int cmp(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }
static long sum(int n, ...) { va_list ap; va_start(ap, n); long s = 0; for (int i = 0; i < n; i++) s += va_arg(ap, long); va_end(ap); return s; }
static unsigned long fib(unsigned n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
int main(int argc, char **argv) {
    printf("sizeof char %zu short %zu int %zu long %zu llong %zu ptr %zu size_t %zu double %zu\n", sizeof(char), sizeof(short),
           sizeof(int), sizeof(long), sizeof(long long), sizeof(void *), sizeof(size_t), sizeof(double));
    printf("struct S %zu, offsetof d %zu i %zu s %zu\n", sizeof(struct S), (size_t)&((struct S *)0)->d, (size_t)&((struct S *)0)->i, (size_t)&((struct S *)0)->s);
    struct B b = {5, 17, -3}; printf("bitfield %u %u %d size %zu\n", b.a, b.b, b.c, sizeof b);
    char ch = (char)200; printf("char 200 -> %d, CHAR_MIN %d\n", ch, CHAR_MIN);
    unsigned u = UINT_MAX; u += 2; long l = LONG_MAX; unsigned long ul = (unsigned long)l + 1;
    printf("wrap %u %ld %lu %lld\n", u, l, ul, (long long)INT_MAX * 3);
    int x = INT_MIN; printf("int min %d neg %d div %d mod %d\n", x, -(x + 1), -7 / 2, -7 % 2);
    printf("doubles %.17g %.17g %.6e %g %g\n", 0.1 + 0.2, 1.0 / 3.0, 6.02214076e23, 1e-310, -0.0);
    printf("math %.15g %.15g %.15g %.15g %.15g %.15g\n", sqrt(2.0), pow(2.0, 0.5), exp(1.0), log(10.0), sin(1.0), atan2(1.0, 2.0));
    printf("conv %d %ld %u %d %lld\n", (int)3.99, (long)-3.99, (unsigned)7.5, (int)1e9, (long long)-1e18);
    printf("float %.9g %.9g %a\n", (double)(1.0f / 3.0f), (double)(float)0.1, 1.5);
    printf("strtod %.17g strtol %ld %ld atoi %d\n", strtod("3.14159e2", 0), strtol("-0x1f", 0, 16), strtol("777", 0, 8), atoi("  42z"));
    int a[] = {5, 3, 9, -1, 0, 7}; qsort(a, 6, sizeof(int), cmp);
    for (int i = 0; i < 6; i++) printf("%d%c", a[i], i == 5 ? '\n' : ' ');
    printf("varargs %ld fib %lu\n", sum(4, 1L, 2L, 3L, 1L << 40), fib(24));
    char buf[64]; int n = snprintf(buf, sizeof buf, "%-6s|%6.2f|%+d|%x|%o|%c|%5.3s", "ab", 3.14159, 7, 255, 8, 'Z', "abcdef");
    printf("snprintf %d [%s]\n", n, buf);
    char *p = malloc(1 << 20); memset(p, 'q', 1 << 20); p = realloc(p, 3 << 20); p[(3 << 20) - 1] = 0;
    printf("big %zu %c\n", strlen(p), p[12345]); free(p);
    const char *s = "Hello, World"; int up = 0; for (const char *q = s; *q; q++) up += !!isupper((unsigned char)*q);
    printf("upper %d cmp %d %d chr %s rchr %s str %s\n", up, strcmp("abc", "abd") < 0, strncmp("abc", "abd", 2), strchr(s, 'o'), strrchr(s, 'o'), strstr(s, "Wor"));
    uint64_t h = 1469598103934665603ull; for (const char *q = s; *q; q++) { h ^= (unsigned char)*q; h *= 1099511628211ull; }
    printf("fnv %016llx shift %lld %llu\n", (unsigned long long)h, -9LL >> 1, 1ULL << 63);
    printf("argc %d argv1 %s\n", argc, argc > 1 ? argv[1] : "-");
    fflush(stdout); fprintf(stderr, "to stderr\n");   /* stdout buffer sizes differ: glibc 4 KiB, musl 1 KiB */
    return 3;
}
'''
CRASH = '#include <stdio.h>\n#include <assert.h>\nint main(int c, char **v){ if (c > 1 && v[1][0] == \'s\') { volatile int *p = 0; *p = 1; } assert(c < 2); return 0; }\n'
STDIN = r'''#include <stdio.h>
#include <string.h>
int main(void) { char line[256]; int n = 0; long tot = 0;
  while (fgets(line, sizeof line, stdin)) { n++; tot += (long)strlen(line); }
  printf("lines %d bytes %ld\n", n, tot); return 0; }
'''
FILEIO = r'''#include <stdio.h>
#include <stdlib.h>
int main(void) { FILE *f = fopen("out/data.txt", "w"); if (!f) { perror("fopen"); return 1; }
  for (int i = 0; i < 5; i++) fprintf(f, "row %d %d\n", i, i * i); fclose(f);
  f = fopen("out/data.txt", "r"); int a, b, s = 0; char w[8]; while (fscanf(f, "%7s %d %d", w, &a, &b) == 3) s += b; fclose(f);
  printf("sum %d\n", s); remove("missing.nothing"); f = fopen("nope/x", "r"); printf("missing %s\n", f ? "opened" : "null"); return 0; }
'''
case("c_hello", {"hello.c": HELLO}, ["gcc -O2 -o hello hello.c && ./hello", "cc -c hello.c && cc -o h2 hello.o && ./h2", "ls hello h2 hello.o"], cc=True)
case("c_semantics", {"sem.c": SEMANTICS},
     ["gcc -std=c99 -O2 -o sem sem.c -lm 2>/dev/null; ./sem arg1; echo rc=$?"], cc=True)
case("c_crash", {"crash.c": CRASH},
     ["cc -o crash crash.c 2>/dev/null; ./crash; echo rc=$?", "./crash s >/dev/null 2>&1; echo rc=$?", "./crash x >/dev/null 2>&1; echo rc=$?"], cc=True,
     loose=("./crash s >/dev/null 2>&1; echo rc=$?", "./crash x >/dev/null 2>&1; echo rc=$?"))   # bash's own "PID Segmentation fault" line
case("c_stdin", {"s.c": STDIN, "in.txt": "a\nbb\nccc\n"},
     ["cc -o s s.c && printf 'x\\ny\\n' | ./s && ./s < in.txt && cat in.txt | ./s"], cc=True)
case("c_fileio", {"f.c": FILEIO, "out/.keep": ""}, ["cc -O2 -o f f.c && ./f && cat out/data.txt"], cc=True)
case("c_errors", {"bad.c": "int main(void) { return undefined_thing; }\n"},
     ["cc -c bad.c >/dev/null 2>&1; echo rc=$?", "cc -o x nothere.c >/dev/null 2>&1; echo rc=$?", "ls"], cc=True)
case("c_make_builtin", {"prog.c": HELLO}, ["make prog && ./prog", "make prog"], cc=True)


def task_case(name, tdir, cmds, use_solution=True, unordered=()):
    files = {}
    for root in (os.path.join(TASKS, tdir, "repo"),) + ((os.path.join(TASKS, tdir, "solution"),) if use_solution else ()):
        for d, _, fs in os.walk(root):
            for f in fs:
                p = os.path.join(d, f)
                rel = os.path.relpath(p, root)
                if rel == ".deleted":
                    continue
                with open(p, "rb") as fh:
                    files[rel] = fh.read()
    case(name, files, cmds, cc=True, unordered=unordered)


def load_tasks():
    task_case("t24_ringbuf", "24_c_ringbuf_prefix", ["make 2>&1 | grep -v warning; ./build/demo; make test; echo rc=$?"], use_solution=False)
    task_case("t28_wordfreq", "28_makefile_fixes",
              ["make 2>/dev/null >/dev/null; make test", "printf 'b a b\\n' | build/wordfreq -n 1",
               "make install DESTDIR=stage PREFIX=/opt/wf >/dev/null && ls -l stage/opt/wf/bin/wordfreq | cut -c1-10", "make clean; ls"])
    task_case("t61_fieldcut", "61_c_fieldcut_empty_fields", ["make >/dev/null 2>&1; make test 2>&1 | tail -3; echo rc=$?"])
    task_case("t62_wcount", "62_c_hashtable_tombstones", ["make >/dev/null 2>&1; make test 2>&1 | tail -2; ./build/wcount -n 5 tests/data/sample.txt"])
    task_case("t63_wrapln", "63_c_wrapln_width_option", ["make >/dev/null 2>&1; make test; echo rc=$?"])
    task_case("t64_geom", "64_c_makefile_libdeps",
              ["make 2>/dev/null | sed 's/ -W[a-z]*//g'", "printf '0,0\\n4,0\\n4,3\\n0,3\\n' | ./build/geomcalc", "make test 2>&1 | tail -2",
               "make", "touch include/geom/util.h && make 2>/dev/null | sed 's/ -W[a-z]*//g'"],
              unordered=("make 2>/dev/null | sed 's/ -W[a-z]*//g'", "touch include/geom/util.h && make 2>/dev/null | sed 's/ -W[a-z]*//g'"))
    task_case("t66_strbuf", "66_c_strbuf_realloc", ["make >/dev/null 2>&1; make test 2>&1 | tail -3; echo rc=$?"])


# ------------------------------------------------------------------ runners
def materialise(files, d):
    for rel, data in files.items():
        p = os.path.join(d, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as fh:
            fh.write(data.encode() if isinstance(data, str) else data)
        if rel.endswith(".sh"):
            os.chmod(p, 0o755)


def run_oracle(c):
    d = tempfile.mkdtemp(prefix="ccdiff_")
    try:
        materialise(c["files"], d)
        res = []
        env = dict(PATH="/usr/local/bin:/usr/bin:/bin", HOME=d, LANG="C.UTF-8", TMPDIR="/tmp", USER="agent", SHLVL="1", PWD=d)
        for cmd in c["cmds"]:
            p = subprocess.run(["/bin/bash", "-c", cmd], cwd=d, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            res.append((p.returncode, p.stdout.decode("utf-8", "replace").replace(d, "/workspace")))
        return res
    finally:
        shutil.rmtree(d, ignore_errors=True)


def parse_runner(out):
    res, cur = [], None
    for line in out.split("\n"):
        m = re.match(r"=== st (\S+)(?: \((.*)\))?(?: ms ([\d.]+))?$", line)
        if m:
            if cur is not None:
                res.append(cur)
            st = m.group(1)
            cur = [None if st == "UNSUPPORTED" else int(st), "", float(m.group(3) or 0), m.group(2)]
            continue
        if cur is not None:
            cur[1] += line + "\n"
    if cur is not None:
        res.append(cur)
    for r in res:
        if r[1].endswith("\n"):
            r[1] = r[1][:-1]
    return res


def run_gcpu(c, gpu):
    d = tempfile.mkdtemp(prefix="ccdiff_in_")
    o = tempfile.mkdtemp(prefix="ccdiff_out_")
    try:
        materialise(c["files"], d)
        exe = os.path.join(BIN, "cc_gpu_test" if gpu else "make_host_test")
        t0 = time.time()
        p = subprocess.run([exe, d, o] + c["cmds"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800,
                           env=dict(os.environ, CUDA_MODULE_LOADING="EAGER"))
        wall = time.time() - t0
        res = parse_runner(p.stdout.decode("utf-8", "replace"))
        return res, wall, p.stderr.decode("utf-8", "replace")[-2000:]
    finally:
        shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(o, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--host", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    load_tasks()
    only = set(x for x in a.only.split(",") if x)
    report = []
    tot = ok = 0
    for c in CASES:
        if only and c["name"] not in only:
            continue
        oracle = run_oracle(c)
        for kind in (["host"] if a.host and not c["cc"] else []) + (["gpu"] if a.gpu else []):
            got, wall, err = run_gcpu(c, kind == "gpu")
            for i, cmd in enumerate(c["cmds"]):
                tot += 1
                o_st, o_out = oracle[i]
                g = got[i] if i < len(got) else [None, "(missing)", 0, "runner died: " + err[-300:]]
                g_st, g_out, ms, why = g
                if cmd in c["unordered"]:
                    norm = lambda t: sorted(" ".join(sorted(x.split())) for x in t.rstrip("\n").split("\n"))
                    same = g_st == o_st and norm(g_out) == norm(o_out)
                else:
                    same = g_st == o_st and (g_out.rstrip("\n") == o_out.rstrip("\n") or cmd in c["loose"])
                ok += same
                report.append(dict(case=c["name"], runner=kind, cmd=cmd, ok=same, oracle_status=o_st, status=g_st, ms=ms, why=why,
                                   oracle_out=o_out[-3000:], out=g_out[-3000:]))
                mark = "OK  " if same else "DIFF"
                print("%s %-5s %-16s %7.0f ms  %s" % (mark, kind, c["name"], ms, cmd[:90]), flush=True)
                if not same and (a.show or True):
                    print("   oracle (%s):\n%s\n   gcpu (%s%s):\n%s" % (o_st, "\n".join("     | " + x for x in o_out.rstrip("\n").split("\n")[-15:]), g_st,
                                                                  ", " + why if why else "",
                                                                  "\n".join("     | " + x for x in g_out.rstrip("\n").split("\n")[-15:])), flush=True)
    print("identical: %d/%d" % (ok, tot))
    if a.json:
        json.dump(dict(identical=ok, total=tot, results=report), open(a.json, "w"), indent=1)
    return 0 if ok == tot else 1


if __name__ == "__main__":
    sys.exit(main())
