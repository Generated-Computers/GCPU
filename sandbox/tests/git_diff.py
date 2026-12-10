"""Differential test of the GPU git (csrc/sbx_git*.h, host build of the device code) against real git 2.50 in the jail.

Every case is a bash script of file edits and git commands (`cmd; echo "[$?]"` per step) run on identical workspace
snapshots by the GPU shell and by bash + git in the jail. Compared:
  - combined stdout + stderr and every exit status (the script's output);
  - the work tree (all files outside .git);
  - .git: HEAD, loose refs, packed-refs, reflogs and config byte for byte, and the set of loose object ids;
  - host `git fsck --strict` of the GPU's .git (written to a temp dir) must be clean, and host git must read the same
    history (`git log --all --format=%H %T %P`) and index (`git ls-files -s`) from it as from the jail's .git.
Commits are deterministic: the scripts export GIT_{AUTHOR,COMMITTER}_{NAME,EMAIL,DATE}.
Host git is only the oracle here; it never runs on the GPU path.

usage: python3 git_diff.py [--n 300] [--seed 1] [--lib PATH] [--show 5] [--survey] [--cases-out FILE]
  --survey: also run the fixed cases built from the git commands agents used (bench jail logs, traces)
  --cases-out: write the scripts (with fixtures) as JSON lines for sh_gpu_test (sh_gpu_cases.py --git)
"""
import argparse
import ctypes
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "py"))
sys.path.insert(0, HERE)
import jail  # noqa: E402

ENV = ("export GIT_AUTHOR_NAME='Ada Agent' GIT_AUTHOR_EMAIL=ada@example.com GIT_COMMITTER_NAME='Ada Agent' "
       "GIT_COMMITTER_EMAIL=ada@example.com GIT_AUTHOR_DATE='@1700000000 +0000' GIT_COMMITTER_DATE='@1700000000 +0000'\n")

WORDS = ["alpha", "beta", "gamma", "delta", "def f(x):", "    return x", "}", "{", "", "# note", "import os", "class A:",
         "    pass", "x = 1", "if x:", "        y", "print(x)", "TODO", "end", "\tindented"]


def rand_text(r, n=None):
    n = r.randint(0, 12) if n is None else n
    lines = [r.choice(WORDS) if r.random() < 0.7 else "line %d" % r.randint(0, 50) for _ in range(n)]
    t = "\n".join(lines)
    if lines and r.random() < 0.9:
        t += "\n"
    return t


def heredoc(path, text):
    # a quoted heredoc reproduces text exactly when it ends with a newline; otherwise printf
    if text.endswith("\n") and "EOF_X" not in text:
        return "cat > %s <<'EOF_X'\n%sEOF_X" % (path, text)
    esc = text.replace("\\", "\\\\").replace("%", "%%").replace("\n", "\\n")
    return "printf %s > %s" % (shquote(esc), path)


def shquote(s):
    return "'" + s.replace("'", "'\\''") + "'"


FILES0 = ["README.md", "src/app.py", "src/util.py", "docs/guide.md", "data.txt", "lib/x/deep.c"]


def gen_case(r, steps):
    """A random script: some setup (init or not), then edits and git commands."""
    files = {}
    for p in FILES0:
        if r.random() < 0.8:
            files[p] = rand_text(r, r.randint(1, 15))
    out = [ENV.strip()]
    known = list(files)
    branches = ["master"]
    out.append(r.choice(["git init -q", "git init", "git init -q -b main"]))
    if "main" in out[-1]:
        branches = ["main"]
    if r.random() < 0.3:
        out.append(heredoc(".gitignore", r.choice(["*.log\nbuild/\n", "__pycache__/\n*.pyc\n", "data.txt\n", "/lib\n!keep.log\n*.log\n"])))
    out.append(r.choice(["git add -A", "git add .", "git add " + " ".join(known[:3] or ["."])]))
    out.append("git commit -q -m 'initial commit'")
    n = 0
    for _ in range(steps):
        x = r.random()
        f = r.choice(known) if known else "new.txt"
        if x < 0.22:
            # edit / create / delete files
            y = r.random()
            if y < 0.45 and known:
                out.append(heredoc(f, rand_text(r)))
            elif y < 0.6 and known:
                out.append("echo %s >> %s" % (shquote(r.choice(WORDS)), f))
            elif y < 0.8:
                p = r.choice(["new%d.txt" % r.randint(0, 5), "src/new%d.py" % r.randint(0, 3), "build/out.log", "notes/a b.txt", "x.log", "pkg/__pycache__/m.pyc"])
                d = os.path.dirname(p)
                out.append(("mkdir -p %s && " % shquote(d) if d else "") + heredoc(shquote(p) if " " in p else p, rand_text(r)))
                if p not in known:
                    known.append(p)
            elif known:
                out.append("rm -f %s" % shquote(f))
        elif x < 0.36:
            out.append(r.choice(["git add -A", "git add .", "git add %s" % shquote(f), "git add -u", "git add src", "git add nope.txt",
                                 "git add '*.py'", "git add -A -n" if r.random() < 0.3 else "git add -v .", "git add build/out.log", "git add x.log"]))
        elif x < 0.48:
            n += 1
            out.append(r.choice(["git commit -q -m 'change %d'" % n, "git commit -m 'change %d'" % n, "git commit -am 'all %d'" % n,
                                 "git commit -m 'subject %d\n\nbody line\n\n\nmore  '" % n, "git commit -q -am 'q %d'" % n,
                                 "git commit --allow-empty -m 'empty %d'" % n, "git commit --amend -m 'amended %d'" % n,
                                 "git commit -q --amend --no-edit", "echo 'from stdin %d' | git commit -q -F -" % n]))
        elif x < 0.62:
            out.append(r.choice(["git status", "git status -s", "git status --short", "git status --porcelain", "git status -sb",
                                 "git status -uno", "git status -u", "git status -s src", "cd src && git status && git status -s; cd /workspace",
                                 "git status --porcelain -b", "git status -- docs"]))
        elif x < 0.76:
            out.append(r.choice(["git diff", "git diff --cached", "git diff --stat", "git diff HEAD", "git diff --name-only", "git diff --name-status",
                                 "git diff --numstat", "git diff --shortstat", "git diff -- %s" % shquote(f), "git diff HEAD~1 HEAD", "git diff HEAD~1",
                                 "git diff --cached --stat", "git diff --quiet; echo q=$?", "git diff --exit-code --stat", "git diff -U1",
                                 "git diff HEAD --stat", "git diff --staged --name-status", "git diff -U0 HEAD", "git diff master", "git diff HEAD^ --stat"]))
        elif x < 0.86:
            out.append(r.choice(["git log", "git log --oneline", "git log --oneline -5", "git log -n 2", "git log --stat", "git log -p -2",
                                 "git log --format='%h %an %s'", "git log --pretty=format:'%H|%P|%ae' ", "git show", "git show --stat",
                                 "git show HEAD~1", "git show HEAD:%s" % shquote(f), "git show -s --format=%B", "git log --oneline -- src",
                                 "git log --reverse --oneline", "git log -1 --format='%ad %cd' --date=iso", "git log --oneline --stat -3",
                                 "git show --name-only", "git log --format=tformat:%s --name-status -2", "git rev-list --count HEAD"]))
        elif x < 0.93:
            b = "feat%d" % r.randint(0, 2)
            out.append(r.choice(["git branch %s" % b, "git checkout -b %s" % b, "git switch -c %s" % b, "git checkout %s" % r.choice(branches + [b]),
                                 "git switch %s" % r.choice(branches + [b]), "git branch", "git branch -v", "git branch -d %s" % b, "git branch -D %s" % b,
                                 "git checkout -q %s" % r.choice(branches), "git branch --show-current", "git checkout HEAD~1", "git checkout -",
                                 "git branch -m %s-renamed" % b, "git merge %s" % b, "git merge --ff-only %s" % b]))
        else:
            out.append(r.choice(["git stash", "git stash list", "git stash pop", "git stash show", "git stash push -m 'wip'", "git stash drop",
                                 "git reset --hard", "git reset --hard -q HEAD", "git reset --soft HEAD~1", "git reset HEAD %s" % shquote(f), "git reset",
                                 "git restore %s" % shquote(f), "git restore --staged %s" % shquote(f), "git checkout -- %s" % shquote(f),
                                 "git tag v%d" % r.randint(0, 3), "git tag -a t%d -m 'tag msg'" % r.randint(0, 2), "git tag", "git rev-parse HEAD",
                                 "git rev-parse --short HEAD", "git rev-parse --abbrev-ref HEAD", "git ls-files", "git ls-files -s", "git ls-tree -r HEAD",
                                 "git ls-files -o --exclude-standard", "git rm -q --cached %s" % shquote(f), "git rm %s" % shquote(f),
                                 "git mv %s moved_%d.txt" % (shquote(f), r.randint(0, 9)), "git config user.name 'Bob B'", "git config --get user.name",
                                 "git describe --tags --always", "git cat-file -p HEAD", "git check-ignore x.log build/out.log data.txt",
                                 "git grep -n line", "git grep -c -i todo", "git grep -l def -- src", "git clean -n", "git clean -nd",
                                 "git clean -fd", "git clean -ndx", "git log --graph --oneline", "git log --graph -3 --stat",
                                 "git log --author=Ada --oneline -3", "git log --grep=change --oneline", "git commit -q -m 'paths' %s" % shquote(f),
                                 "git diff --no-index README.md data.txt", "git check-ignore -v x.log build/out.log"]))
    script = "\n".join(s + "\necho \"[$?]\"" if i > 0 else s for i, s in enumerate(out))
    return script, {k: v.encode() for k, v in files.items()}


def gen_case2(r, steps):
    """Renames (exact and similar), binary files, big files (stat scaling), long / unicode names, sub-directory cwd."""
    files = {}
    big = "\n".join("row %d value %d" % (i, r.randint(0, 9)) for i in range(r.randint(30, 400))) + "\n"
    files["src/big_module_with_a_rather_long_name_for_stat_scaling.py"] = big
    files["src/a.py"] = rand_text(r, 20)
    files["docs/café menu.md"] = rand_text(r, 5)
    files["data/blob.bin"] = None
    out = [ENV.strip(), "git init -q", "mkdir -p data && printf 'BIN\\0\\1\\2data\\n' > data/blob.bin", "git add -A", "git commit -q -m base"]
    for _ in range(steps):
        x = r.random()
        if x < 0.15:
            # similar-content rename: copy with an edit, delete the original
            src = r.choice(["src/a.py", "src/big_module_with_a_rather_long_name_for_stat_scaling.py"])
            dst = r.choice(["lib/a_renamed.py", "src/b.py", "pkg/sub/moved.py"])
            out.append("mkdir -p %s && { cat %s; echo 'extra line'; } > %s && rm -f %s" % (os.path.dirname(dst), src, dst, src))
        elif x < 0.25:
            out.append("git mv %s %s" % (r.choice(["src/a.py", "docs/café\\ menu.md", "src"]), r.choice(["src/z.py", "docs/menu.md", "lib"])))
        elif x < 0.35:
            out.append("printf 'BIN\\0\\3\\4more%d\\n' > data/blob.bin" % r.randint(0, 9))
        elif x < 0.45:
            n = r.randint(1, 120)
            out.append("sed -i '%d,%ds/value/VALUE/' src/big_module_with_a_rather_long_name_for_stat_scaling.py" % (n, n + r.randint(0, 40)))
        elif x < 0.55:
            out.append(r.choice(["git add -A", "git add .", "cd src && git add . && git status -s; cd /workspace", "git add -u"]))
        elif x < 0.65:
            out.append(r.choice(["git commit -q -m 'step'", "git commit -m 'step two'", "git commit -qam 'all'"]))
        elif x < 0.8:
            out.append(r.choice(["git status", "git status -s", "git status --porcelain", "cd docs && git status && git status -s; cd /workspace",
                                 "git diff --stat", "git diff --cached --stat", "git diff HEAD --stat", "git diff --cached -M --name-status",
                                 "git diff --cached", "git diff --numstat HEAD", "git diff --stat=60 HEAD", "git diff --cached --summary",
                                 "cd src && git diff HEAD --stat && git diff --name-only; cd /workspace"]))
        else:
            out.append(r.choice(["git log --stat", "git log --oneline --name-status", "git show --stat", "git log -p -1", "git show --summary",
                                 "git log --numstat --format=%s", "git log --format='%h %s' --shortstat", "git ls-files", "git ls-tree -r HEAD",
                                 "git ls-files -s", "git diff HEAD~1 --stat", "git log --oneline -- src"]))
    script = "\n".join(s + "\necho \"[$?]\"" if i > 0 else s for i, s in enumerate(out))
    fixture = {k: v.encode() for k, v in files.items() if v is not None}
    return script, fixture


def packed_fixture(r):
    """A repository written by host git: history, branches, tags, then gc (pack + idx + packed-refs) -> fixture files."""
    d = tempfile.mkdtemp(prefix="gitpack-", dir=os.environ.get("GITDIFF_TMP"))
    try:
        e = git_env()
        e.update(GIT_AUTHOR_NAME="Host H", GIT_AUTHOR_EMAIL="h@h", GIT_COMMITTER_NAME="Host H", GIT_COMMITTER_EMAIL="h@h")
        def g(*a, date=1690000000):
            e["GIT_AUTHOR_DATE"] = e["GIT_COMMITTER_DATE"] = "@%d +0200" % date
            subprocess.run(["git"] + list(a), cwd=d, env=e, check=True, capture_output=True)
        g("init", "-q", "-b", "main")
        files = {}
        t = 1690000000
        for c in range(r.randint(3, 12)):
            for _ in range(r.randint(1, 4)):
                p = r.choice(FILES0 + ["src/m%d.py" % r.randint(0, 6)])
                txt = files.get(p, "") + rand_text(r, r.randint(1, 30))
                if r.random() < 0.2 and p in files:
                    os.remove(os.path.join(d, p)); files.pop(p); continue
                files[p] = txt
                os.makedirs(os.path.dirname(os.path.join(d, p)) or d, exist_ok=True)
                open(os.path.join(d, p), "w").write(txt)
            g("add", "-A"); t += 3600
            g("commit", "-q", "--allow-empty", "-m", "host commit %d\n\nbody %d" % (c, c), date=t)
            if c == 1:
                g("tag", "v0.1")
            if c == 2:
                g("tag", "-a", "v0.2", "-m", "annotated", date=t)
                g("branch", "side")
        if r.random() < 0.7:
            g("gc", "-q", "--aggressive" if r.random() < 0.3 else "--quiet")
        fx = {}
        for root, ds, fs in os.walk(d):
            for sub in ds:
                rel = os.path.relpath(os.path.join(root, sub), d)
                if rel.startswith(".git/hooks") or rel.startswith(".git/logs") or rel.startswith(".git/info"):
                    continue
                fx[rel + "/"] = b""
            for f in fs:
                full = os.path.join(root, f)
                rel = os.path.relpath(full, d)
                if rel.startswith(".git/hooks/") or rel.startswith(".git/logs/") or rel == ".git/description" or rel.startswith(".git/info/"):
                    continue
                fx[rel] = open(full, "rb").read()
        return fx
    finally:
        shutil.rmtree(d, ignore_errors=True)


def gen_packed(r, steps):
    fx = packed_fixture(r)
    out = [ENV.strip()]
    cmds = ["git log --oneline", "git log --stat -3", "git log -p -2", "git show v0.2", "git show v0.1 --stat", "git status", "git status -s",
            "git diff HEAD~2 --stat", "git diff HEAD~1 HEAD", "git ls-tree -r HEAD", "git cat-file -p HEAD", "git branch -v", "git tag",
            "git rev-parse HEAD~2 side v0.2 v0.2^{commit}", "git describe --tags", "git log --oneline side..main", "git rev-list --count HEAD",
            "echo new >> README.md && git commit -qam 'gpu commit' && git log --oneline -3", "git checkout -q side && git status -s && git log --oneline -2",
            "git diff v0.1 --name-status", "git show HEAD~1:" + r.choice(FILES0), "git stash list", "git log --format='%H %an %ad' -2"]
    for _ in range(steps):
        out.append(r.choice(cmds))
    script = "\n".join(s + "\necho \"[$?]\"" if i > 0 else s for i, s in enumerate(out))
    return script, fx


SURVEY = [
    # the git invocations of bench/agentic jail logs and the opencode traces (see the report): in a repo and not
    "git status 2>/dev/null; echo \"[$?]\"; git status --short 2>/dev/null; echo \"[$?]\"; git log --oneline -5 2>/dev/null; echo \"[$?]\"",
    "git diff --stat 2>/dev/null; echo \"[$?]\"; git diff 2>/dev/null; echo \"[$?]\"; git status --porcelain 2>/dev/null; echo \"[$?]\"",
    "git rev-parse --is-inside-work-tree 2>/dev/null; echo \"[$?]\"; git stash list 2>/dev/null; echo \"[$?]\"",
    "git mv src/util.py src/text.py 2>/dev/null; echo \"[$?]\"; git checkout -- . 2>/dev/null; echo \"[$?]\"",
    "git show HEAD:data.txt >/dev/null 2>&1; echo \"[$?]\"; git diff --quiet -- src/; echo \"[$?]\"; git diff --name-only; echo \"[$?]\"",
    "git status; echo \"[$?]\"; git diff; echo \"[$?]\"; git log --oneline; echo \"[$?]\"; git -C /workspace status --short; echo \"[$?]\"",
    "git --version; git version; git foo; echo \"[$?]\"; git clone https://github.com/x/y; echo \"[$?]\"; git push; echo \"[$?]\"; git pull; echo \"[$?]\"",
]
SURVEY_REPO = [
    "git log --oneline -1; git status --short; git add -A; git commit -q -F - <<'EOF'\nfix: the thing\n\nlonger body\nEOF\necho \"[$?]\"; git log --oneline -3",
    "git checkout -b feature; echo \"[$?]\"; echo x >> README.md; git diff; git commit -qam wip; git checkout master; git merge --ff-only feature; echo \"[$?]\"; git log --oneline",
    "git branch -a; git branch --show-current; git remote -v; echo \"[$?]\"; git tag -a v1.0 -m 'release'; git describe --tags; git rev-list --count HEAD",
    "git show --stat --format='%h %s'; git log --format='%H' -1 --; git ls-files; git ls-tree -r --name-only HEAD; git check-ignore -q x.log; echo \"[$?]\"",
    "git diff --cached --stat; echo y > new.txt; git add --dry-run -A; git rm -q src/util.py; git status --short --; git log --oneline -10 --",
    "git config --global user.name 'G U'; git config user.email g@u; git config --get user.name; git config --list | sort; git status -s",
    "git stash list; echo z >> data.txt; git stash; git stash list; git stash show; git stash pop; git status -s; git diff --stat",
    "cp data.txt d2.txt; echo more >> d2.txt; git diff --no-index data.txt d2.txt; echo \"[$?]\"; git diff --no-index --stat data.txt d2.txt; git diff --no-index data.txt nope; echo \"[$?]\"",
    "git check-ignore -v x.log README.md; echo \"[$?]\"; git check-ignore x.log; git check-ignore -q README.md; echo \"[$?]\"",
]


def fixture_dirs(files):
    return sorted(p[:-1] for p in files if p.endswith("/"))


def run_gpu(L, script, files):
    h = ctypes.c_void_p(L.sbx_ws_new(1 << 14, 64 << 20, 256 << 20))
    for p in fixture_dirs(files):
        pb = ("/workspace/" + p).encode()
        L.sbx_ws_mkdir(h, pb, len(pb))
    for p, d in files.items():
        if p.endswith("/"):
            continue
        pb = ("/workspace/" + p).encode()
        L.sbx_ws_put(h, pb, len(pb), d, len(d))
    cb = ("exec 2>&1\n" + script).encode()
    why = ctypes.create_string_buffer(128)
    st = L.sbx_sh(h, cb, len(cb), why, 128)
    n = ctypes.c_uint32()
    p = L.sbx_ws_out(h, ctypes.byref(n))
    out = ctypes.string_at(p, n.value)
    ws = {}
    dirs = set()
    for i in range(L.sbx_ws_nino(h)):
        pp, np_, dp, dn, fl = ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_uint32()
        L.sbx_ws_ino(h, i, ctypes.byref(pp), ctypes.byref(np_), ctypes.byref(dp), ctypes.byref(dn), ctypes.byref(fl))
        if fl.value & 4 or not fl.value & 1:
            continue
        path = ctypes.string_at(pp, np_.value).decode("utf-8", "surrogateescape")
        if path.startswith("\x01"):
            continue
        if fl.value & 2:
            dirs.add(path)
        else:
            ws[path] = ctypes.string_at(dp, dn.value) if dn.value else b""
    L.sbx_ws_free(h)
    return st, out.decode("utf-8", "replace"), ws, dirs, why.value.decode()


def git_env():
    e = dict(os.environ)
    e.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null", HOME="/nonexistent", LANG="C", GIT_TERMINAL_PROMPT="0")
    for k in list(e):
        if k.startswith("GIT_") and k not in ("GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL", "GIT_TERMINAL_PROMPT"):
            del e[k]
    return e


def host_view(ws):
    """Write a workspace (path -> bytes) to a temp dir and read it back with host git."""
    d = tempfile.mkdtemp(prefix="gitdiff-", dir=os.environ.get("GITDIFF_TMP"))
    try:
        for p, data in ws.items():
            full = os.path.join(d, p)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "wb") as f:
                f.write(data)
        if not os.path.isdir(os.path.join(d, ".git")):
            return None
        for sub in ("objects", "refs/heads", "refs/tags"):
            os.makedirs(os.path.join(d, ".git", sub), exist_ok=True)
        e = git_env()
        def g(*a):
            r = subprocess.run(["git", "-c", "safe.directory=*"] + list(a), cwd=d, env=e, capture_output=True)
            return r.returncode, r.stdout.decode("utf-8", "replace") + r.stderr.decode("utf-8", "replace")
        res = {}
        res["fsck"] = g("fsck", "--strict", "--no-dangling")
        res["log"] = g("log", "--all", "--format=%H %T %P")
        res["ls"] = g("ls-files", "-s")
        res["status"] = g("status", "--porcelain")
        return res
    finally:
        shutil.rmtree(d, ignore_errors=True)


def git_meta(ws):
    """The comparable parts of .git: HEAD, refs, packed-refs, logs, config; loose object ids."""
    meta, objs = {}, set()
    for p, d in ws.items():
        if not p.startswith(".git/"):
            continue
        q = p[5:]
        if q.startswith("objects/") and len(q) == 8 + 2 + 1 + 38:
            objs.add(q[8:10] + q[11:])
        elif q in ("HEAD", "packed-refs", "config", "ORIG_HEAD") or q.startswith("refs/") or q.startswith("logs/"):
            meta[q] = d
    return meta, objs


def compare(script, files, L, jl, verbose=False):
    st, gout, gws, gdirs, why = run_gpu(L, script, files)
    if st == 1000:
        return "unsupported", why
    dirs = fixture_dirs(files)
    files = {p: d for p, d in files.items() if not p.endswith("/")}
    r = jail.Jail.run(jl, "exec 2>&1; cd /workspace; " + script, files=files, shell="/bin/bash", dirs=dirs)
    jws = {p: d for p, d in files.items() if p not in r["deleted"]}
    jws.update(r["changed"])
    problems = []
    if r["exit"] != st:
        problems.append("exit gpu %d jail %d" % (st, r["exit"]))
    import re
    norm = lambda t: re.sub(r"(?m)^/bin/bash: line \d+: ", "/bin/bash: line N: ", t)   # the GPU shell's heredoc line count (not git)
    if norm(r["out"]) != norm(gout):
        problems.append("output")
    wt_g = {p: d for p, d in gws.items() if not p.startswith(".git/") and p != ".git"}
    wt_j = {p: d for p, d in jws.items() if not p.startswith(".git/") and p != ".git"}
    if wt_g != wt_j:
        problems.append("worktree " + str(sorted(set(wt_g.items()) ^ set(wt_j.items()))[:3])[:300])
    mg, og = git_meta(gws)
    mj, oj = git_meta(jws)
    if mg != mj:
        diff = sorted(k for k in set(mg) | set(mj) if mg.get(k) != mj.get(k))
        k0 = diff[0]
        problems.append("git meta " + ", ".join(diff[:6]) + "\n   gpu  %s: %r\n   jail %s: %r" % (k0, (mg.get(k0) or b"<none>")[-600:], k0, (mj.get(k0) or b"<none>")[-600:]))
    if og != oj:
        problems.append("objects gpu-only %d jail-only %d" % (len(og - oj), len(oj - og)))
    hg, hj = host_view(gws), host_view(jws)
    if (hg is None) != (hj is None):
        problems.append("repo existence")
    elif hg:
        if hg["fsck"][0] != 0:
            problems.append("fsck: " + hg["fsck"][1][:200])
        for k in ("log", "ls"):
            if hg[k] != hj[k]:
                problems.append("host git %s differs" % k)
    return ("pass" if not problems else "fail"), (problems, gout, r["out"])


def split_steps(out):
    """outputs of the steps: text before each "[rc]" marker line"""
    import re
    parts = re.split(r"(?m)^(\[\d+\])\n", out)
    steps = []
    for k in range(0, len(parts) - 1, 2):
        steps.append(parts[k] + parts[k + 1])
    steps.append(parts[-1])
    return steps


def show_step(script, gout, jout):
    cmds = [c for c in script.split("\necho \"[$?]\"")]
    import re
    norm = lambda t: re.sub(r"(?m)^/bin/bash: line \d+: ", "/bin/bash: line N: ", t)
    gs, js = split_steps(norm(gout)), split_steps(norm(jout))
    for k in range(max(len(gs), len(js))):
        a = gs[k] if k < len(gs) else "<none>"
        b = js[k] if k < len(js) else "<none>"
        if a != b:
            c = cmds[k].strip() if k < len(cmds) else "?"
            print("  step %d: %s" % (k, c[-300:]))
            print("   gpu : %r" % a[-1500:])
            print("   jail: %r" % b[-1500:])
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=os.path.join(HERE, "..", "csrc", "libsbx_host.so"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--steps", type=int, default=14)
    ap.add_argument("--n2", type=int, default=0, help="cases of renames / binary / big files / sub-directories")
    ap.add_argument("--npacked", type=int, default=0, help="cases on repositories made (and packed) by host git")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--show", type=int, default=4)
    ap.add_argument("--survey", action="store_true")
    ap.add_argument("--cases-out", default=None)
    ap.add_argument("--only", type=int, default=-1)
    a = ap.parse_args()
    L = ctypes.CDLL(a.lib)
    L.sbx_ws_new.restype = ctypes.c_void_p
    L.sbx_ws_out.restype = ctypes.c_void_p
    jl = jail.Jail(limits={"disk": "128m", "wall_s": 60, "cpu_s": 30})
    r = random.Random(a.seed)
    cases = []
    if a.survey:
        base = {p: rand_text(random.Random(7), 6).encode() for p in FILES0}
        base["x.log"] = b"log\n"
        base[".gitignore"] = b"*.log\n"
        for s in SURVEY:
            cases.append(("survey-norepo", ENV + s, dict(base)))
        for s in SURVEY + SURVEY_REPO:
            cases.append(("survey-repo", ENV + "git init -q && git add -A && git commit -qm init\n" + s, dict(base)))
    for i in range(a.n):
        s, f = gen_case(r, a.steps)
        cases.append(("random", s, f))
    for i in range(a.n2):
        s, f = gen_case2(r, a.steps)
        cases.append(("renames-binary-subdir", s, f))
    for i in range(a.npacked):
        s, f = gen_packed(r, 8)
        cases.append(("host-packed-repo", s, f))
    if a.only >= 0:
        cases = [cases[a.only]]
    tot = {"pass": 0, "fail": 0, "unsupported": 0}
    by = {}
    shown = 0
    out_cases = []
    for idx, (kind, s, f) in enumerate(cases):
        res, info = compare(s, f, L, jl)
        tot[res] += 1
        by.setdefault(kind, {"pass": 0, "fail": 0, "unsupported": 0})[res] += 1
        out_cases.append({"kind": kind, "script": s, "files": {k: v.hex() for k, v in f.items()}, "result": res})
        if res == "fail" and shown < a.show:
            shown += 1
            problems, gout, jout = info
            print("=" * 30, "FAIL case %d (%s): %s" % (idx, kind, "; ".join(problems)))
            if "output" in problems:
                show_step(s, gout, jout)
                print("=" * 10)
                continue
            print("  script:\n" + "\n".join("    " + l for l in s.split("\n")[:80]))
        elif res == "unsupported" and shown < a.show:
            print("UNSUPPORTED case %d: %s" % (idx, info))
    print(json.dumps({"total": tot, "by_kind": by}))
    if a.cases_out:
        with open(a.cases_out, "w") as fo:
            for c in out_cases:
                fo.write(json.dumps(c) + "\n")


if __name__ == "__main__":
    main()
