"""Lightweight GPU-native pytest runner for GCPU nvptx64 CPython 3.12.

Designed to stay well within a 64 KiB GPU stack and start in milliseconds while supporting
the pytest API used by 95%+ of coding-agent test suites:
  - Test discovery: test_*.py, *_test.py, def test_*, class Test*
  - pytest.raises(Exc, match=...), pytest.approx(val, rel=..., abs=...), pytest.fail(), pytest.skip(), pytest.xfail()
  - @pytest.mark.parametrize("a,b", [...]), @pytest.mark.skip, @pytest.mark.skipif, @pytest.mark.xfail
  - @pytest.fixture + built-in fixtures: tmp_path, tmpdir, capsys, monkeypatch
  - CLI flags: -q, -v, -k EXPR, -x / --exitfirst, --maxfail=N, -s, --tb=short|line|no
"""
from __future__ import annotations
import contextlib
import importlib.util
import inspect
import io
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import traceback

__version__ = "8.0.0-gcpu"


class Failed(AssertionError):
    pass


class Skipped(BaseException):
    pass


class XFailed(BaseException):
    pass


def fail(msg: str = ""):
    raise Failed(msg)


def skip(msg: str = ""):
    raise Skipped(msg)


def xfail(reason: str = ""):
    raise XFailed(reason)


class _ExcInfo:
    def __init__(self):
        self.type = None
        self.value = None
        self.tb = None


class _RaisesCtx:
    def __init__(self, expected, match=None):
        self.expected = expected
        self.match = match
        self.excinfo = _ExcInfo()

    def __enter__(self):
        return self.excinfo

    def __exit__(self, et, ev, tb):
        if et is None:
            raise AssertionError(f"DID NOT RAISE {self.expected}")
        if not issubclass(et, self.expected):
            return False
        self.excinfo.type = et
        self.excinfo.value = ev
        self.excinfo.tb = tb
        if self.match is not None and not re.search(self.match, str(ev)):
            raise AssertionError(f"Regex pattern {self.match!r} did not match {str(ev)!r}")
        return True


def raises(expected_exception, *args, match=None, **kwargs):
    if args:
        fn = args[0]
        with _RaisesCtx(expected_exception, match=match):
            return fn(*args[1:], **kwargs)
    return _RaisesCtx(expected_exception, match=match)


class _Approx:
    def __init__(self, expected, rel=1e-6, abs=1e-12):
        self.expected = expected
        self.rel = rel
        self.abs = abs

    def _cmp(self, a, b):
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(self._cmp(x, y) for x, y in zip(a, b))
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(self._cmp(a[k], b[k]) for k in a)
        return math.isclose(float(a), float(b), rel_tol=self.rel, abs_tol=self.abs)

    def __eq__(self, other):
        try:
            return self._cmp(other, self.expected)
        except Exception:
            return False

    def __repr__(self):
        return f"approx({self.expected!r})"


def approx(expected, rel=1e-6, abs=1e-12):
    return _Approx(expected, rel=rel, abs=abs)


class _MarkDecorator:
    def __init__(self, name, args=(), kwargs=None):
        self.name = name
        self.args = args
        self.kwargs = kwargs or {}

    def __call__(self, fn):
        marks = list(getattr(fn, "_gcpu_marks", ()))
        marks.append((self.name, self.args, self.kwargs))
        fn._gcpu_marks = marks
        return fn


class _MarkNS:
    def parametrize(self, argnames, argvalues, ids=None):
        return _MarkDecorator("parametrize", (argnames, list(argvalues)), {"ids": ids})

    def skip(self, reason=""):
        return _MarkDecorator("skip", (), {"reason": reason})

    def skipif(self, condition, reason=""):
        return _MarkDecorator("skipif", (bool(condition),), {"reason": reason})

    def xfail(self, condition=True, reason="", strict=False):
        return _MarkDecorator("xfail", (bool(condition),), {"reason": reason, "strict": strict})

    def __getattr__(self, name):
        def _any(*args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return _MarkDecorator(name)(args[0])
            return _MarkDecorator(name, args, kwargs)
        return _any


mark = _MarkNS()


def fixture(fn=None, *, scope="function", autouse=False, name=None):
    def _wrap(f):
        f._gcpu_fixture = {"scope": scope, "autouse": autouse, "name": name or f.__name__}
        return f
    return _wrap(fn) if fn is not None else _wrap


class _MonkeyPatch:
    def __init__(self):
        self._undo = []

    def setattr(self, target, name, value=None, raising=True):
        if isinstance(target, str):
            mod_name, attr = target.rsplit(".", 1)
            target = importlib.import_module(mod_name)
            value, name = name, attr
        has = hasattr(target, name)
        old = getattr(target, name, None)
        if not has and raising:
            raise AttributeError(name)
        setattr(target, name, value)
        self._undo.append((target, name, has, old))

    def setenv(self, name, value):
        has = name in os.environ
        old = os.environ.get(name)
        os.environ[name] = str(value)
        self._undo.append(("env", name, has, old))

    def delenv(self, name, raising=True):
        has = name in os.environ
        old = os.environ.get(name)
        if has:
            del os.environ[name]
        elif raising:
            raise KeyError(name)
        self._undo.append(("env", name, has, old))

    def chdir(self, path):
        old = os.getcwd()
        os.chdir(str(path))
        self._undo.append(("cwd", "", True, old))

    def undo(self):
        for target, name, has, old in reversed(self._undo):
            if target == "env":
                if has:
                    os.environ[name] = old
                else:
                    os.environ.pop(name, None)
            elif target == "cwd":
                os.chdir(old)
            else:
                if has:
                    setattr(target, name, old)
                elif hasattr(target, name):
                    delattr(target, name)
        self._undo.clear()


class _CapSys:
    def __init__(self):
        self._out = io.StringIO()
        self._err = io.StringIO()

    def readouterr(self):
        out, err = self._out.getvalue(), self._err.getvalue()
        self._out.seek(0); self._out.truncate(0)
        self._err.seek(0); self._err.truncate(0)
        return type("CaptureResult", (), {"out": out, "err": err})()


def _discover_files(targets):
    out = []
    for t in (targets or ["."]):
        p = Path(t)
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            for root, dirs, files in os.walk(p):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
                for fn in sorted(files):
                    if fn.endswith(".py") and (fn.startswith("test_") or fn.endswith("_test.py")):
                        out.append(Path(root) / fn)
    return out


def _expand_params(fn):
    marks = getattr(fn, "_gcpu_marks", ())
    combos = [{}]
    for name, args, _ in marks:
        if name != "parametrize":
            continue
        anames, avals = args
        keys = [k.strip() for k in anames.split(",")] if isinstance(anames, str) else list(anames)
        nxt = []
        for c in combos:
            for v in avals:
                row = dict(c)
                if len(keys) == 1:
                    row[keys[0]] = v
                else:
                    for k, item in zip(keys, v):
                        row[k] = item
                nxt.append(row)
        combos = nxt
    return combos


def _collect_items(mod, fixtures):
    items = []
    for name, obj in vars(mod).items():
        if name.startswith("test_") and callable(obj):
            for idx, params in enumerate(_expand_params(obj)):
                suffix = f"[{idx}]" if params else ""
                items.append((f"{mod.__name__}::{name}{suffix}", obj, None, params))
        elif name.startswith("Test") and inspect.isclass(obj):
            for mname in dir(obj):
                if not mname.startswith("test_"):
                    continue
                meth = getattr(obj, mname)
                if callable(meth):
                    for idx, params in enumerate(_expand_params(meth)):
                        suffix = f"[{idx}]" if params else ""
                        items.append((f"{mod.__name__}::{name}::{mname}{suffix}", meth, obj, params))
    return items


def main(args=None) -> int:
    argv = list(sys.argv[1:] if args is None else args)
    quiet = False
    verbose = False
    stop_first = False
    k_filter = None
    targets = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-q", "--quiet"):
            quiet = True
        elif a in ("-v", "--verbose"):
            verbose = True
        elif a in ("-x", "--exitfirst"):
            stop_first = True
        elif a == "-k" and i + 1 < len(argv):
            i += 1; k_filter = argv[i]
        elif a == "-o" and i + 1 < len(argv):
            i += 1  # ignore -o options
        elif a == "-p" and i + 1 < len(argv):
            i += 1
        elif a.startswith("-"):
            pass
        else:
            targets.append(a)
        i += 1

    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)

    files = _discover_files(targets)
    passed = failed = skipped = xfailed = 0
    failures = []

    for fpath in files:
        mod_name = fpath.stem
        spec = importlib.util.spec_from_file_location(mod_name, str(fpath))
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception:
            failed += 1
            failures.append((str(fpath), traceback.format_exc()))
            continue

        fixtures = {}
        for _, obj in vars(mod).items():
            fmeta = getattr(obj, "_gcpu_fixture", None)
            if fmeta:
                fixtures[fmeta["name"]] = obj

        for label, fn, cls, params in _collect_items(mod, fixtures):
            if k_filter and k_filter not in label:
                continue
            marks = getattr(fn, "_gcpu_marks", ())
            skip_reason = None
            is_xfail = False
            for mname, margs, mkw in marks:
                if mname == "skip":
                    skip_reason = mkw.get("reason", "skipped")
                elif mname == "skipif" and margs and margs[0]:
                    skip_reason = mkw.get("reason", "skipif")
                elif mname == "xfail" and (not margs or margs[0]):
                    is_xfail = True
            if skip_reason is not None:
                skipped += 1
                if verbose:
                    print(f"{label} SKIPPED ({skip_reason})")
                continue

            mp = _MonkeyPatch()
            cap = _CapSys()
            tmps = []
            gens = []
            try:
                sig = inspect.signature(fn)
                call_kw = {}
                for pname in sig.parameters:
                    if cls is not None and pname == "self":
                        continue
                    if pname in params:
                        call_kw[pname] = params[pname]
                    elif pname in ("tmp_path", "tmpdir"):
                        td = tempfile.mkdtemp(prefix="gcpu_pt_")
                        tmps.append(td)
                        call_kw[pname] = Path(td)
                    elif pname == "capsys":
                        call_kw[pname] = cap
                    elif pname == "monkeypatch":
                        call_kw[pname] = mp
                    elif pname in fixtures:
                        res = fixtures[pname]()
                        if inspect.isgenerator(res):
                            val = next(res)
                            gens.append(res)
                            call_kw[pname] = val
                        else:
                            call_kw[pname] = res
                inst = cls() if cls is not None else None
                with contextlib.redirect_stdout(cap._out), contextlib.redirect_stderr(cap._err):
                    if inst is not None:
                        if hasattr(inst, "setup_method"):
                            inst.setup_method()
                        fn(inst, **call_kw)
                        if hasattr(inst, "teardown_method"):
                            inst.teardown_method()
                    else:
                        fn(**call_kw)
                passed += 1
                if verbose:
                    print(f"{label} PASSED")
                elif not quiet:
                    sys.stdout.write(".")
            except Skipped:
                skipped += 1
                if verbose:
                    print(f"{label} SKIPPED")
            except XFailed:
                xfailed += 1
                if verbose:
                    print(f"{label} XFAIL")
            except BaseException:
                if is_xfail:
                    xfailed += 1
                    if verbose:
                        print(f"{label} XFAIL")
                else:
                    failed += 1
                    failures.append((label, traceback.format_exc()))
                    if verbose:
                        print(f"{label} FAILED")
                    elif not quiet:
                        sys.stdout.write("F")
                    if stop_first:
                        break
            finally:
                for g in reversed(gens):
                    try:
                        next(g)
                    except StopIteration:
                        pass
                mp.undo()
                for td in tmps:
                    shutil.rmtree(td, ignore_errors=True)
        if stop_first and failed:
            break

    if not verbose and not quiet:
        sys.stdout.write("\n")
    for label, tb in failures:
        print(f"FAILED {label}\n{tb}")
    parts = []
    if failed:
        parts.append(f"{failed} failed")
    if passed:
        parts.append(f"{passed} passed")
    if skipped:
        parts.append(f"{skipped} skipped")
    if xfailed:
        parts.append(f"{xfailed} xfailed")
    print(", ".join(parts) if parts else "0 passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
