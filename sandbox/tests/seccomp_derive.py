"""Derive the jail's seccomp allow-list empirically: run a benign workload inside the jail under strace and
collect every syscall the jailed processes make (only the jailed command and its descendants: bwrap's own
setup and the outer stage are excluded).

Workload: the recorded bash calls the placement put in the JAIL (sessions.placed.jsonl, mapped onto
/workspace), plus a synthetic build/test workload (coreutils, grep/sed/awk/find, tar/gzip/xz/zip, python3
with threads/processes/sockets/sqlite, git, gcc/g++/make/cmake, java) and a few NET-mode calls through the
egress proxy (--net).
usage: python3 tests/seccomp_derive.py [--traces PLACED_JSONL] [--limit N] [--net] --out results/seccomp_derive.json
"""
import argparse
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "py"))
import jail  # noqa: E402


def syscall_table():
    t = {}
    for line in open("/usr/include/x86_64-linux-gnu/asm/unistd_64.h"):
        m = re.match(r"#define __NR_(\w+) (\d+)", line)
        if m:
            t[m.group(1)] = int(m.group(2))
    return t


class TraceJail(jail.Jail):
    """The production jail with strace wrapped around bwrap (inside the outer stage, outside the sandbox)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.trace = os.path.join(self._tmp, "strace.out")

    def argv(self, cmd, seccomp_fd, shell="/bin/sh"):
        a = super().argv(cmd, seccomp_fd, shell)
        return ["/usr/bin/strace", "-f", "-qq", "-s", "200", "-o", self.trace, "--", "/usr/bin/" + a[0]] + a[1:]


LINE = re.compile(r"^(\d+) +(?:<\.\.\. (\w+) resumed>|(\w+)\()")
RET = re.compile(r"\) += (-?\d+|\?|0x[0-9a-f]+)(?: (E[A-Z0-9]+))?")


def jailed_syscalls(path, shell):
    """{name: count}, {name: errno counter} of the jailed command's processes: the process that execve's
    `shell -c` and every process first seen after that (strace 5.5 reports clone() results as pids inside the
    jail's pid namespace, so descendants are recognised by first appearance; bwrap's own processes appear before)."""
    root, before, inside = None, set(), set()
    calls, errs = collections.Counter(), collections.defaultdict(collections.Counter)
    for line in open(path, errors="replace"):
        m = LINE.match(line)
        if not m:
            continue
        pid = int(m.group(1))
        name = m.group(2) or m.group(3)
        if root is None:
            if name == "execve" and ('execve("%s", ["%s", "-c"' % (shell, shell)) in line:
                root = pid
                inside.add(pid)
            else:
                before.add(pid)
                continue
        if pid not in inside:
            if pid in before:
                continue
            inside.add(pid)
        if "unfinished" in line:
            continue          # counted at its "resumed" line
        calls[name] += 1
        rs = RET.findall(line)
        if rs and rs[-1][1]:
            errs[name][rs[-1][1]] += 1
    return calls, errs


SYNTH = [
    # coreutils / shell
    r"""set -x; ls -la /; ls -laR . | head; cp README.md a.txt; mv a.txt b.txt; ln -s b.txt l; readlink -f l; realpath l; stat b.txt;
    touch -d '2020-01-01' b.txt; chmod 600 b.txt; chmod -R u+rwX .; du -sh .; df -h .; date; date -u +%s; sleep 0.2; T=$(mktemp); echo x > $T; rm -f $T;
    mkdir -p x/y/z; rmdir x/y/z; rm -rf x; sort README.md | uniq -c | sort -rn; wc -l README.md; head -c 100 /dev/urandom | od -An -tx1 | head -2;
    md5sum README.md; sha256sum README.md; base64 README.md | base64 -d; seq 5 | xargs -n2 echo; yes | head -3; nproc; id; whoami; uname -a; hostname;
    env | sort | head -3; printenv PATH; timeout 1 sleep 5; echo rc=$?; nohup true; nice -n 5 true; ionice -c3 true 2>&1; split -l 1 README.md part_; ls part_*; rm part_*;
    cat /proc/self/status | head -3; cat /proc/cpuinfo | head -2; cat /proc/meminfo | head -2; ps aux | head -3; kill -0 $$; ulimit -a; trap 'echo trapped' USR1; kill -USR1 $$;
    (sleep 0.1 &) ; wait; f() { echo fn; }; f; echo $((7*6)); [[ abc =~ b ]] && echo re; mapfile -t L < README.md; echo ${#L[@]}; read -r x <<< 'in'; echo $x;
    exec 3> fd3.txt; echo three >&3; exec 3>&-; cat fd3.txt; tee t.txt < README.md > /dev/null; truncate -s 10 t.txt; dd if=/dev/zero of=z bs=1k count=4 2>&1; sync;
    find . -newer README.md -type f | head; find . -name '*.py' -exec wc -l {} +; find . -type f -print0 | xargs -0 ls -la; file README.md 2>&1; which python3; type ls;
    getconf PAGESIZE; locale 2>&1 | head -2; tput cols 2>&1; stty -a 2>&1 | head -1; tty; true | cat; cat < /dev/null; echo done""",
    # grep / sed / awk / perl
    r"""grep -rn print . ; grep -E 'a|b' README.md; grep -c . README.md; grep -P '\d' README.md; sed -n '1,2p' README.md; sed -i 's/project/PROJECT/' README.md; cat README.md;
    awk '{print NR, $1}' README.md; awk -F, '{s+=$2} END {print s}' <<< $'a,1\nb,2'; perl -e 'print "perl ", 1+1, "\n"'; perl -pe 's/x/y/' README.md | head -2;
    sort -t, -k2 -n <<< $'a,3\nb,1'; cut -d' ' -f1 README.md; tr a-z A-Z < README.md; comm <(sort README.md) <(sort README.md) | head -2; diff README.md README.md && echo same;
    diff -u <(echo a) <(echo b); patch --version | head -1; join <(echo 1 a) <(echo 1 b); paste <(echo a) <(echo b); column -t <<< 'a b'; fmt README.md | head -1; fold -w 5 README.md | head -2""",
    # archives
    r"""mkdir -p arc && cp -r src arc/ && tar -czf a.tgz arc && tar -tzf a.tgz && rm -rf arc && tar -xzf a.tgz && ls arc;
    tar -cJf a.txz arc && xz -t a.txz && tar -cjf a.tbz arc && bzip2 -t a.tbz; gzip -k README.md && gunzip -c README.md.gz | head -1; zcat README.md.gz | wc -c;
    zip -qr a.zip arc && unzip -l a.zip && unzip -qo a.zip -d un && ls un; xz -k README.md; unxz -c README.md.xz | wc -c""",
    # python3
    r"""cat > t.py <<'EOF'
import os, sys, json, threading, subprocess, multiprocessing, asyncio, socket, select, selectors, mmap, sqlite3, tempfile, shutil, signal, time, random, hashlib, zlib, resource, ctypes, uuid, locale, platform, queue, concurrent.futures as cf
print(sys.version.split()[0], platform.platform())
def work(n): return sum(i * i for i in range(n))
t = [threading.Thread(target=work, args=(10000,)) for _ in range(4)]; [x.start() for x in t]; [x.join() for x in t]
with cf.ThreadPoolExecutor(4) as ex: print(sum(ex.map(work, range(10))))
with multiprocessing.Pool(2) as p: print(p.map(work, range(5)))
print(subprocess.run(["ls", "-la"], capture_output=True, text=True).stdout.splitlines()[0])
print(subprocess.check_output("echo shell | tr a-z A-Z", shell=True))
async def main():
    p = await asyncio.create_subprocess_exec("echo", "async", stdout=asyncio.subprocess.PIPE); print((await p.communicate())[0]); await asyncio.sleep(0.01)
asyncio.run(main())
a, b = socket.socketpair(); a.send(b"ping"); print(b.recv(4))
srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1); c = socket.create_connection(srv.getsockname()); s, _ = srv.accept(); c.sendall(b"tcp"); print(s.recv(3)); c.close(); s.close(); srv.close()
u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.bind(("127.0.0.1", 0)); u.sendto(b"udp", u.getsockname()); print(u.recvfrom(3)[0]); u.close()
try:
    s6 = socket.socket(socket.AF_INET6); s6.close()
except OSError as e: print("inet6", e)
us = socket.socket(socket.AF_UNIX); us.bind("/tmp/u.sock"); us.listen(1); us.close()
print(socket.getaddrinfo("127.0.0.1", 80)[0][4])
sel = selectors.DefaultSelector(); r, w = os.pipe(); sel.register(r, selectors.EVENT_READ); os.write(w, b"x"); print(len(sel.select(0.1)))
p = select.poll(); p.register(r, select.POLLIN); print(p.poll(10))
with tempfile.NamedTemporaryFile() as f:
    f.write(b"\0" * 8192); f.flush(); m = mmap.mmap(f.fileno(), 8192); m[0:4] = b"mmap"; print(m[:4]); m.close()
db = sqlite3.connect("t.db"); db.execute("create table t(x)"); db.executemany("insert into t values (?)", [(i,) for i in range(100)]); db.commit(); print(db.execute("select sum(x) from t").fetchone()); db.close()
d = tempfile.mkdtemp(); shutil.copytree("src", d + "/s"); shutil.rmtree(d)
signal.signal(signal.SIGALRM, lambda *a: print("alarm")); signal.setitimer(signal.ITIMER_REAL, 0.01); time.sleep(0.05)
print(random.SystemRandom().random() < 2, hashlib.sha256(b"x").hexdigest()[:8], len(zlib.compress(b"x" * 1000)), resource.getrlimit(resource.RLIMIT_NOFILE))
print(ctypes.CDLL(None).getpid() == os.getpid(), uuid.uuid4().version, os.cpu_count(), os.getloadavg()[0] >= 0, len(os.listdir("/proc/self/fd")))
os.sched_getaffinity(0); os.nice(0); os.umask(0o22); os.setsid() if os.fork() == 0 and os._exit(0) else os.wait()
print(json.dumps({"ok": True}))
EOF
python3 t.py; printf 'import multiprocessing\ndef f(q): q.put(42)\nif __name__ == "__main__":\n    c = multiprocessing.get_context("spawn"); q = c.Queue(); p = c.Process(target=f, args=(q,)); p.start(); print(q.get()); p.join()\n' > sp.py && python3 sp.py;
python3 -m venv --without-pip venv && venv/bin/python -c 'import sys; print(sys.prefix)'; python3 -m compileall -q src; python3 -m unittest discover -s src 2>&1 | tail -1;
pip3 --version; pip3 list 2>/dev/null | head -3; python3 -m pip download --no-index nothing 2>&1 | tail -1""",
    # git
    r"""git init -q repo && cd repo && git config user.email a@b && git config user.name A && echo hi > f && git add f && git commit -qm init && echo more >> f &&
    git diff | head -3 && git stash -q && git stash pop -q && git checkout -qb dev && git commit -qam two && git log --oneline && git branch -a && git status --short &&
    git tag v1 && git show --stat HEAD | head -3 && git blame f | head -1 && git rev-parse HEAD && git gc -q && git fsck 2>&1 | tail -1 && git archive HEAD | tar -t""",
    # C / C++ / make / cmake
    r"""mkdir -p cbuild && cd cbuild && cat > m.c <<'EOF'
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/wait.h>
static void *run(void *p) { return p; }
int main(void) { pthread_t t[4]; for (int i = 0; i < 4; i++) pthread_create(&t[i], 0, run, 0); for (int i = 0; i < 4; i++) pthread_join(t[i], 0);
  void *m = malloc(1 << 24); free(m); pid_t c = fork(); if (!c) _exit(3); int st; waitpid(c, &st, 0); printf("c ok %d\n", WEXITSTATUS(st)); return 0; }
EOF
cat > p.cpp <<'EOF'
#include <iostream>
#include <thread>
#include <vector>
#include <future>
#include <fstream>
int main() { std::vector<std::thread> v; for (int i = 0; i < 4; i++) v.emplace_back([] {}); for (auto &t : v) t.join();
  auto f = std::async(std::launch::async, [] { return 7; }); std::ofstream("o.txt") << f.get(); std::cout << "cpp ok\n"; }
EOF
printf 'all: m p\nm: m.c\n\tgcc -O2 -pthread -o m m.c\np: p.cpp\n\tg++ -O2 -pthread -o p p.cpp\n' > Makefile && make -j4 && ./m && ./p && make clean -n;
mkdir -p cm && printf 'cmake_minimum_required(VERSION 3.10)\nproject(t C)\nadd_executable(t ../m.c)\nfind_package(Threads)\ntarget_link_libraries(t Threads::Threads)\n' > cm/CMakeLists.txt &&
cmake -S cm -B cm/b > /dev/null && cmake --build cm/b -j2 > /dev/null && cm/b/t; gcc -fsanitize=address -g -o asan m.c 2>&1 && ./asan 2>&1 | tail -1""",
    # java
    r"""mkdir -p jv && cd jv && printf 'public class H { public static void main(String[] a) throws Exception { Thread t = new Thread(() -> {}); t.start(); t.join(); System.out.println("java ok"); } }\n' > H.java &&
    javac -J-Xmx256m -J-XX:ReservedCodeCacheSize=64m -J-XX:CompressedClassSpaceSize=64m H.java && java -Xmx256m -XX:ReservedCodeCacheSize=64m -XX:CompressedClassSpaceSize=64m H; java -version 2>&1 | head -1""",
]
NET = [
    "curl -s -o /dev/null -m 20 -w '%{http_code}\\n' https://huggingface.co/api/models?limit=1",
    "wget -q -O- -T 20 https://huggingface.co/api/models?limit=1 | head -c 80; echo",
    "python3 -c \"import urllib.request;print(urllib.request.urlopen('https://huggingface.co/api/models?limit=1',timeout=20).status)\"",
    "pip3 download --no-deps -q -d /tmp/pd six 2>&1 | tail -1; ls /tmp/pd",
    "git ls-remote https://github.com/git/git HEAD 2>&1 | head -1",
]
FIXTURE = {"README.md": b"# project\nsome text x\n", "src/app.py": b"print('hi')\n", "src/test_a.py": b"import unittest\nclass T(unittest.TestCase):\n    def test_a(self): self.assertTrue(True)\n"}


def trace_cmds(path, limit):
    out = []
    for line in open(path):
        s = json.loads(line)
        cwd = (s.get("cwd") or "").rstrip("/")
        for c in s["calls"]:
            if c["tool"] == "bash" and c.get("place") == "JAIL" and isinstance(c["args"].get("command"), str):
                cmd = c["args"]["command"]
                if cwd.startswith("/"):
                    cmd = cmd.replace(cwd, "/workspace")
                out.append(cmd)
    return out[:limit] if limit else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default=os.path.join(HERE, "..", "..", "traces", "norm", "sessions.placed.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--net", action="store_true", help="also trace a few NET-mode calls through the egress proxy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1", help="K/N: run every N-th job starting at K")
    a = ap.parse_args()
    tab = syscall_table()
    lim = {"disk": "512m", "wall_s": 60, "cpu_s": 60}
    jobs = [("synth", c, None) for c in SYNTH] + [("trace", c, None) for c in trace_cmds(a.traces, a.limit)]
    eg = None
    if a.net:
        import egress
        sock = os.path.join(jail.tempfile.mkdtemp(prefix="seccomp-derive-"), "egress.sock")
        eg = egress.Egress(sock, log_path=None)
        jobs += [("net", c, sock) for c in NET]
    sk, sn = map(int, a.shard.split("/"))
    jobs = jobs[sk::sn]
    total, errs, per_src = collections.Counter(), collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    jl = {}
    for k, (src, cmd, sock) in enumerate(jobs):
        j = jl.get(sock)
        if j is None:
            j = jl[sock] = TraceJail(net_sock=sock, limits=lim, seccomp="deny")   # derive under the old denylist
        if os.path.exists(j.trace):
            os.unlink(j.trace)
        r = j.run("exec 2>&1; cd /workspace; " + cmd, files=FIXTURE, shell="/bin/bash")
        if not os.path.exists(j.trace):
            print("no trace for", cmd[:80], r["out"][-200:], file=sys.stderr)
            continue
        calls, e = jailed_syscalls(j.trace, "/bin/bash")
        total.update(calls)
        per_src[src].update(calls)
        for n, c in e.items():
            errs[n].update(c)
        if k % 25 == 0:
            print("%d/%d %s syscalls so far: %d" % (k, len(jobs), src, len(total)), file=sys.stderr, flush=True)
    def nr(n):
        m = re.match(r"syscall_0x([0-9a-f]+)$", n)
        return int(m.group(1), 16) if m else tab.get(n, -1)
    res = {"jobs": len(jobs), "syscalls": {n: {"nr": nr(n), "count": c, "errors": dict(errs.get(n, {}))} for n, c in sorted(total.items())},
           "by_source": {s: sorted(c) for s, c in per_src.items()}}
    json.dump(res, open(a.out, "w"), indent=1)
    print("distinct syscalls: %d (synth %d, trace %d, net %d)" % (len(total), len(per_src["synth"]), len(per_src["trace"]), len(per_src["net"])))


if __name__ == "__main__":
    main()
