"""GPU PowerShell subset (host build of the device code): hand-checked cases + every recorded PowerShell call.

No PowerShell host is available as an oracle here, so:
  * unit cases have expected outputs written from PowerShell 7 semantics and the default views seen in the
    recorded Windows sessions (Get-ChildItem table, Select-Object tables, concise errors)
  * the 521 recorded PowerShell calls (Windows project dir mapped onto /workspace) measure how much the GPU
    subset accepts and why it declines the rest; accepted ones must not crash and must be deterministic
usage: python ps_test.py [--traces sessions.jsonl] [--show]
"""
import argparse
import ctypes
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sh_diff  # noqa: E402

FIX = {"README.md": b"# demo\nTODO: docs\n", "src/app.py": b"import os\nprint('hi')\n", "src/util.py": b"def f():\n    return 1\n",
       "build/dmls.exe": b"x" * 579584, "build/epilog.dll": b"y" * 474624, "tests/test_a.cfml": b"a\n" * 71, ".hidden": b"h\n",
       "notes.txt": b"banana\napple\ncherry\n"}

CASES = [
    ("Get-ChildItem", "\n    Directory: /workspace\n\nMode                 LastWriteTime         Length Name\n----                 -------------         ------ ----\nd----  "),
    ("Get-ChildItem build | Select-Object Name, Length", "Name       Length\n----       ------\ndmls.exe   579584\nepilog.dll 474624"),
    ("Get-ChildItem src | Select-Object -ExpandProperty Name", "app.py\nutil.py"),
    ("Get-ChildItem -Recurse -Filter *.py | Select-Object FullName", "FullName\n--------\n/workspace/src/app.py\n/workspace/src/util.py"),
    ("Get-ChildItem -Recurse | Where-Object { !$_.PSIsContainer } | Measure-Object | Select-Object -ExpandProperty Count", "7"),
    ("Get-ChildItem -Force -Name", None),
    ("Get-Content notes.txt", "banana\napple\ncherry"),
    ("Get-Content notes.txt -TotalCount 2", "banana\napple"),
    ("Get-Content notes.txt -Tail 1", "cherry"),
    ("Get-Content missing.txt", "Get-Content: Cannot find path '/workspace/missing.txt' because it does not exist."),
    ("Get-Content notes.txt | Sort-Object", "apple\nbanana\ncherry"),
    ("Get-Content notes.txt | Select-String an", "banana"),
    ("Select-String -Path src\\app.py -Pattern 'print'", "src/app.py:2:print('hi')"),
    ("Select-String -Path README.md -Pattern todo | Measure-Object | Select-Object -ExpandProperty Count", "1"),
    ("Test-Path README.md; Test-Path nope; Test-Path src -PathType Container", "True\nFalse\nTrue"),
    ("New-Item -ItemType Directory -Force out\\sub | Out-Null; Test-Path out\\sub", "True"),
    ("New-Item -ItemType Directory -Force -Path a,b | Select-Object -ExpandProperty FullName", "/workspace/a\n/workspace/b"),
    ("New-Item -Path x.txt -ItemType File -Value 'hello' | Out-Null; Get-Content x.txt", "hello"),
    ("Set-Content -Path y.txt -Value 'one'; Add-Content -Path y.txt -Value 'two'; Get-Content y.txt", "one\ntwo"),
    ("'alpha','beta' | Out-File z.txt; Get-Content z.txt", None),
    ("Write-Output a b; Write-Host 'x' 'y'", "a\nb\nx y"),
    ("Remove-Item -Recurse -Force build -ErrorAction SilentlyContinue; Test-Path build", "False"),
    ("Remove-Item nothere", "Remove-Item: Cannot find path '/workspace/nothere' because it does not exist."),
    ("Remove-Item nothere -ErrorAction SilentlyContinue; Write-Host done", "done"),
    ("Copy-Item README.md README2.md; Get-Content README2.md", "# demo\nTODO: docs"),
    ("Move-Item notes.txt src\\; Test-Path src\\notes.txt; Test-Path notes.txt", "True\nFalse"),
    ("Set-Location src; Get-Location", "Path\n----\n/workspace/src"),
    ("cd src; Get-ChildItem -Name", "app.py\nutil.py"),
    ("Join-Path src app.py; Split-Path /workspace/src/app.py -Leaf; Split-Path /workspace/src/app.py", "src/app.py\napp.py\n/workspace/src"),
    ("$x = 'README.md'; Get-Content $x | Select-Object -First 1", "# demo"),
    ("$p = \"src\"; Get-ChildItem \"$p\" -Name", "app.py\nutil.py"),
    ("mkdir newdir | Out-Null; Test-Path newdir", "True"),
    ("Get-ChildItem build\\*.dll | Select-Object Name", "Name\n----\nepilog.dll"),
    ("ls tests | Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty Name", "test_a.cfml"),
    ("Get-ChildItem | Where-Object { $_.Length -gt 1000 } | Select-Object Name", None),
    ("python script.py", None),                                    # a native program: declined
    ("Get-Process", None),                                          # not supported: declined
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="./traces/norm/sessions.jsonl")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    L = ctypes.CDLL(os.path.join(HERE, "..", "csrc", "libsbx_host.so"))
    L.sbx_ws_new.restype = ctypes.c_void_p
    L.sbx_ws_out.restype = ctypes.c_void_p

    def run(cmd, files=FIX):
        h = ctypes.c_void_p(L.sbx_ws_new(1 << 14, 64 << 20, 256 << 20))
        for p, d in files.items():
            pb = ("/workspace/" + p).encode()
            L.sbx_ws_put(h, pb, len(pb), d, len(d))
        cb = cmd.encode()
        why = ctypes.create_string_buffer(128)
        st = L.sbx_pwsh(h, cb, len(cb), why, 128)
        n = ctypes.c_uint32()
        out = ctypes.string_at(L.sbx_ws_out(h, ctypes.byref(n)), n.value).decode("utf-8", "replace")
        L.sbx_ws_free(h)
        return st, out, why.value.decode()

    ok = bad = 0
    for cmd, want in CASES:
        st, out, why = run(cmd)
        if want is None:
            print("%-90s -> st %s %s\n%s" % (cmd[:90], st, why, out[:400]) if a.show else "", end="")
            continue
        good = out == want or (want.endswith("  ") and out.startswith(want.strip(" ")))
        if want.startswith("\n    Directory"):
            good = out.startswith(want.strip("\n").rstrip())
        ok += good
        bad += not good
        if not good or a.show:
            print("%s %r\n   got  %r\n   want %r  (st %s %s)" % ("ok " if good else "BAD", cmd, out[:300], want[:300], st, why))
    print(json.dumps({"unit_ok": ok, "unit_bad": bad}))
    # recorded PowerShell calls (optional: traces are not shipped)
    if not os.path.exists(a.traces):
        print("no traces at %s: recorded-call check skipped" % a.traces)
        sys.exit(1 if bad else 0)
    acc = dec = 0
    reasons = {}
    rec_err_match = rec_err_cmp = 0
    for line in open(a.traces):
        s = json.loads(line)
        cwd = s.get("cwd") or ""
        for c in s["calls"]:
            if c["tool"] != "powershell":
                continue
            cmd = c["args"]["command"] or ""
            if re.match(r"^[A-Za-z]:", cwd):
                for form in {cwd, cwd.replace("\\", "/"), cwd[0].upper() + cwd[1:], cwd[0].lower() + cwd[1:]}:
                    cmd = re.sub(re.escape(form) + r"(?=[\\/\"' ]|$)", "/workspace", cmd, flags=re.I)
            st, out, why = run(cmd, {})
            st2, out2, _ = run(cmd, {})
            assert (st, out) == (st2, out2), "nondeterministic: " + cmd
            if st == 1000:
                dec += 1
                reasons[why] = reasons.get(why, 0) + 1
            else:
                acc += 1
                recd = re.sub(r"\x1b\[[0-9;]*m", "", c["output"] or "").replace("\r", "")
                m = re.search(r"(Cannot find path '[^']*' because it does not exist\.)", recd)
                if m:
                    rec_err_cmp += 1
                    rec_err_match += "because it does not exist." in out
    print(json.dumps({"recorded_powershell_calls": acc + dec, "run_on_gpu": acc, "declined": dec,
                      "recorded_not_found_errors_reproduced": "%d/%d" % (rec_err_match, rec_err_cmp)}))
    print("decline reasons:", sorted(reasons.items(), key=lambda x: -x[1])[:12])


if __name__ == "__main__":
    main()
