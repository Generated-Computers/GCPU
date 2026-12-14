"""Shared pieces of the agentic correctness benchmark (GCPU vs a conventional vLLM + host-tools stack).

Task layout (bench/agentic/tasks/<name>/):
  repo/          the workspace the agent sees (loaded at /workspace)
  prompt.md      the user request
  test.sh        hidden grader: run in the host jail from /workspace as `bash __grade__/test.sh`; exit 0 = pass
  hidden/        optional hidden grader files, copied to /workspace/__grade__/ next to test.sh
  solution/      reference fix: files overlaid on repo/; optional solution/.deleted lists repo paths to remove
  meta.json      {"category", "difficulty", "needs_exec", "summary"}

Grading: the final workspace (whatever the agent left in /workspace) + __grade__/{test.sh, hidden files} is run in
sandbox/py/jail.py's Jail (bubblewrap, no network, python3.8 stdlib, jq, coreutils) with `bash __grade__/test.sh`.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GCPU = os.path.dirname(os.path.dirname(HERE))
SBX = os.path.join(GCPU, "sandbox")
TASKS = os.path.join(HERE, "tasks")
RESULTS = os.path.join(HERE, "results")
MODEL = os.environ.get("GCPU_MODEL", "")   # the FP8 model view (docs/QWEN4_SETUP.md)
sys.path.insert(0, os.path.join(SBX, "py"))


def pin_jail():
    """Make `import jail` (here, in agentd_host.jail_worker, everywhere in this process) resolve to the pinned
    jail_pinned.py, so grading and both stacks use one fixed jail while sandbox/py/jail.py is being changed."""
    import importlib.util
    if "jail" in sys.modules and getattr(sys.modules["jail"], "_GCPU_BENCH_PINNED", False):
        return sys.modules["jail"]
    spec = importlib.util.spec_from_file_location("jail", os.path.join(HERE, "jail_pinned.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m._GCPU_BENCH_PINNED = True
    sys.modules["jail"] = m
    return m


pin_jail()

GRADE_DIR = "__grade__"
MAX_NEW = 4096            # per-turn output limit (both stacks)
MAX_MODEL_LEN = 32768     # context limit (both stacks)
PROFILE = "offline"       # agentd capability profile (no network); its max_turns (40) is the turn limit


def _read_tree(root):
    out = {}
    if not os.path.isdir(root):
        return out
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            rel = os.path.relpath(p, root)
            if f == "_gitattributes":   # a task's own .gitattributes, stored renamed so git keeps the fixtures byte-exact
                rel = os.path.join(os.path.dirname(rel), ".gitattributes")
            with open(p, "rb") as fh:
                out[rel] = fh.read()
    return out


def task_names(only=None):
    names = sorted((n for n in os.listdir(TASKS) if os.path.isdir(os.path.join(TASKS, n)) and
                    os.path.exists(os.path.join(TASKS, n, "prompt.md"))),
                   key=lambda n: (int(n.split("_")[0]) if n.split("_")[0].isdigit() else 10**9, n))   # 9 < 10 < 100
    if only:
        want = []
        for w in only.split(","):
            w = w.strip()
            if not w:
                continue
            if "-" in w and all(x.isdigit() for x in w.split("-", 1)):
                lo, hi = map(int, w.split("-", 1))
                want.extend(f"{i:02d}" for i in range(lo, hi + 1))
            else:
                want.append(w)
        names = [n for n in names if any(n == w or n.startswith(w + "_") or n.split("_")[0] == w for w in want)]
    return names


def load_task(name):
    d = os.path.join(TASKS, name)
    sol = _read_tree(os.path.join(d, "solution"))
    deleted = []
    if ".deleted" in sol:
        deleted = [x.strip() for x in sol.pop(".deleted").decode().splitlines() if x.strip()]
    meta = {}
    if os.path.exists(os.path.join(d, "meta.json")):
        meta = json.load(open(os.path.join(d, "meta.json")))
    return dict(name=name, dir=d, prompt=open(os.path.join(d, "prompt.md")).read().strip(),
                repo=_read_tree(os.path.join(d, "repo")), solution=sol, deleted=deleted,
                test_sh=open(os.path.join(d, "test.sh"), "rb").read(), hidden=_read_tree(os.path.join(d, "hidden")),
                meta=meta)


def solved_workspace(t):
    ws = dict(t["repo"])
    for p in t["deleted"]:
        ws.pop(p, None)
    ws.update(t["solution"])
    return ws


_JAIL = None


def grade(t, ws, wall_s=120):
    """Run the hidden test in the jail on workspace ws ({relpath: bytes}). Returns dict(passed, exit, out, wall)."""
    global _JAIL
    import jail
    if _JAIL is None:
        _JAIL = jail.Jail(limits=dict(wall_s=wall_s, cpu_s=wall_s, disk="512m"))
    files = {p: d for p, d in ws.items() if not p.startswith(GRADE_DIR + "/")}
    files[GRADE_DIR + "/test.sh"] = t["test_sh"]
    for p, d in t["hidden"].items():
        files[GRADE_DIR + "/" + p] = d
    r = _JAIL.run("exec 2>&1; cd /workspace && bash %s/test.sh" % GRADE_DIR, files=files, shell="/bin/bash")
    return dict(passed=r["exit"] == 0 and not r["killed"], exit=r["exit"], killed=r["killed"], out=r["out"][-3000:],
                wall=round(r["wall"], 2))


def build_prompt(tok, prompt):
    """Chat-template prompt ids (system + tools + user, generation prompt, thinking off) and the length of the
    system+tools prefix (agentd reuses it for subagents). Same as sandbox/tests/agentd_e2e.py."""
    import tools_spec
    msgs = [{"role": "system", "content": tools_spec.SYSTEM}, {"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(msgs, tools=tools_spec.TOOLS, tokenize=True, add_generation_prompt=True,
                                  enable_thinking=False)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    pre = tok.apply_chat_template(msgs[:1], tools=tools_spec.TOOLS, tokenize=True, add_generation_prompt=False,
                                  enable_thinking=False)
    if hasattr(pre, "keys"):
        pre = pre["input_ids"]
    prefix_len = len(pre) if list(ids[:len(pre)]) == list(pre) else 0
    return list(ids), prefix_len


def final_workspace(repo, exp_files, exp_deleted):
    """Rebuild the final workspace from the task's input files and agentd's export (changed files + deletions)."""
    ws = dict(repo)
    for p in exp_deleted:
        ws.pop(p.lstrip("/").replace("workspace/", "", 1) if p.startswith("/workspace/") else p, None)
    for p, d in exp_files.items():
        q = p[len("/workspace/"):] if p.startswith("/workspace/") else p.lstrip("/")
        ws[q] = d
    return ws


def cpu_s(pid):
    """(user + system CPU seconds, state) of a process from /proc."""
    try:
        f = open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()
        return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK"), f[0]
    except OSError:
        return None, "?"


def cpu_s_tree(pid):
    """CPU seconds of a process plus its children that were reaped (cutime/cstime) and its live descendants."""
    tot = 0.0
    try:
        f = open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()
        hz = os.sysconf("SC_CLK_TCK")
        tot += (int(f[11]) + int(f[12]) + int(f[13]) + int(f[14])) / hz
    except OSError:
        return None
    for q in os.listdir("/proc"):
        if not q.isdigit() or int(q) == pid:
            continue
        try:
            g = open("/proc/%s/stat" % q).read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(g[1]) == pid:
            sub = cpu_s_tree(int(q))
            tot += sub or 0.0
    return tot
