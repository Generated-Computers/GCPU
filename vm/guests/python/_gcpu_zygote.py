"""GCPU python3 zygote.

Runs once when the CPython image is built: interpreter start-up, then the modules most tool calls need
(unittest and friends) are imported, the heap is frozen for the GC, and the process reads /dev/gcpu-request. There
it parks; rvvm writes the parked process to a snapshot (rvvm run --snapshot). Every `python3 ...` an agent runs
on the GPU is a copy of that snapshot whose read returns the request: cwd, argv and environment. From there this
file does what CPython's main() does for that command line (-c, -m, a script, stdin, the usual flags), so the
agent sees the same behaviour as a fresh `python3` process, minus the start-up cost.
"""
import sys, os

_startup = set(sys.modules)

import builtins, io, types, importlib, importlib.util, importlib.machinery, runpy, atexit, traceback, warnings  # noqa: E401
# what `python3 -m unittest` and typical agent scripts import
import unittest, unittest.main, unittest.loader, unittest.runner, unittest.case, unittest.mock  # noqa: E401
import argparse, collections, collections.abc, contextlib, copy, csv, dataclasses, datetime, decimal, difflib  # noqa: E401
import enum, fnmatch, fractions, functools, glob, hashlib, heapq, bisect, inspect, itertools, json, logging  # noqa: E401
import math, operator, pathlib, pprint, random, re, shlex, shutil, statistics, string, struct, tempfile  # noqa: E401
import textwrap, time, typing, ast, base64, configparser, string, numbers, abc, weakref, codecs, locale  # noqa: E401
import subprocess, threading, signal, platform, uuid, zoneinfo, calendar, gettext, tokenize, linecache  # noqa: E401
import json.decoder, json.encoder, email.utils, urllib.parse, html, xml.etree.ElementTree, io, queue, secrets  # noqa: E401
import sqlite3, sqlite3.dbapi2, getopt, optparse, colorsys, array, itertools, keyword, traceback  # noqa: E401

_preloaded = set(sys.modules) - _startup
_preloaded_by_top = {}
for _m in _preloaded:
    _preloaded_by_top.setdefault(_m.partition(".")[0], []).append(_m)
_preloaded_py = frozenset(k + ".py" for k in _preloaded_by_top)
_preloaded_dirs = frozenset(_preloaded_by_top)
_preloaded_any = _preloaded_py | _preloaded_dirs

# No threads or child processes on the GPU: say so (instead of "can't start new thread" / ENOSYS)
import _thread  # noqa: E402
import errno as _errno  # noqa: E402


def _no_thread(*a, **k):
    raise RuntimeError("can't start new thread: threads are not available on this GPU system")


_thread.start_new_thread = _no_thread
_thread.start_new = _no_thread
threading._start_new_thread = _no_thread


def _no_child(self, args, *a, **k):
    prog = args if isinstance(args, (str, bytes)) else (list(args)[:1] or ["?"])[0]
    raise OSError(_errno.ENOSYS, "not available on this GPU system: starting a process (%s)" % os.fsdecode(prog))


subprocess.Popen._execute_child = _no_child
os.system = lambda cmd: (_ for _ in ()).throw(OSError(_errno.ENOSYS, "not available on this GPU system: os.system"))
_ZFILE = __file__ if "__file__" in globals() else "<zygote>"
_USAGE = ("usage: python3 [option] ... [-c cmd | -m mod | file | -] [arg] ...\n"
          "Try `python -h' for more information.\n")

# the regular expressions a `python3 -m unittest` call compiles (argparse, the discovery pattern): compiled now,
# they are in re's cache for every call
for _p, _f in (("^-\\d+$|^-\\d*\\.\\d+$", 0), ("\\s+", re.ASCII), ("\\n\\n\\n+", 0), ("([A])", 0),
               ("(-*A?-*)(-*A?-*)(-*A?-*)", 0), (fnmatch.translate("test*.py"), 0), (fnmatch.translate("*.py"), 0),
               ("(-*A-*)", 0), ("(-*A-*)(-*A-*)", 0), ("(-*A*-*)", 0)):
    re.compile(_p, _f)

# unittest's argument parsers (17 argparse actions, ~2 M instructions) built once here; a call that needs the same
# ones (same program name and options) gets these objects. Each call is its own copy of the process, so a call
# cannot change them for the next one.
_TP = sys.modules["unittest.main"].TestProgram
_tp_init_parsers = _TP._initArgParsers
_tp_parsers = {}


def _tp_key(self):
    return (self.progName, self.failfast is None, self.catchbreak is None, self.buffer is None, self.testNamePatterns is None)


def _tp_cached_init(self):
    hit = _tp_parsers.get(_tp_key(self))
    if hit is None:
        return _tp_init_parsers(self)
    if self.failfast is None:
        self.failfast = False
    if self.catchbreak is None:
        self.catchbreak = False
    if self.buffer is None:
        self.buffer = False
    if self.testNamePatterns is None:
        self.testNamePatterns = []
    self._main_parser, self._discovery_parser = hit
    self._main_parser.print_help = self._print_help


_tp = _TP.__new__(_TP)
_tp.progName = os.path.basename(sys.executable or "python3") + " -m unittest"
_k = _tp_key(_tp)
_tp_init_parsers(_tp)
_tp_parsers[_k] = (_tp._main_parser, _tp._discovery_parser)
_TP._initArgParsers = _tp_cached_init
del _tp, _k

import gc  # noqa: E402
gc.collect()
gc.freeze()                       # the preloaded heap is never traversed again by the collector


def _request():
    fd = os.open("/dev/gcpu-request", os.O_RDONLY)
    data = os.read(fd, 1 << 20)   # <- the snapshot is taken here
    os.close(fd)
    parts = data.split(b"\0")
    cwd = os.fsdecode(parts[0])
    argc = int(parts[1])
    argv = [os.fsdecode(x) for x in parts[2:2 + argc]]
    env = {}
    for x in parts[2 + argc:]:
        if not x:
            continue
        k, _, v = x.partition(b"=")
        env[os.fsdecode(k)] = os.fsdecode(v)
    return cwd, argv, env


def _exit_code(e):
    c = e.code
    if c is None:
        return 0
    if isinstance(c, int):
        return c & 0xFF
    try:
        sys.stdout.flush()        # like CPython: what the program printed comes before the message
    except Exception:  # noqa: BLE001
        pass
    try:
        sys.stderr.write(str(c) + "\n")
    except Exception:  # noqa: BLE001
        pass
    return 1


def _strip_tb(tb):
    while tb is not None and tb.tb_frame.f_code.co_filename == _ZFILE:
        tb = tb.tb_next
    return tb


def _flush():
    for f in (sys.stdout, sys.stderr):
        try:
            f.flush()
        except Exception:  # noqa: BLE001
            pass


def _main():
    cwd, argv, env = _request()
    prog = argv[0] if argv else "python3"
    try:
        os.chdir(cwd)
    except OSError:
        pass
    for k in list(os.environ):
        if k not in env:
            del os.environ[k]
    for k, v in env.items():
        if os.environ.get(k) != v:
            os.environ[k] = v
    sys.pycache_prefix = env.get("PYTHONPYCACHEPREFIX") or None
    if env.get("PYTHONDONTWRITEBYTECODE"):
        sys.dont_write_bytecode = True
    random.seed()                 # a fresh seed per call (getrandom is reseeded for every request)
    args = argv[1:]
    mode, target, rest = "stdin", None, []
    no_path = False
    warn = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "-":
            rest = args[i + 1:]
            break
        if a == "--":
            if i + 1 < len(args):
                mode, target, rest = "file", args[i + 1], args[i + 2:]
            break
        if not a.startswith("-") or len(a) == 1:
            mode, target, rest = "file", a, args[i + 1:]
            break
        if a in ("-V", "--version"):
            print("Python " + sys.version.split()[0])
            return 0
        if a == "-VV":
            print("Python " + sys.version)
            return 0
        if a in ("-h", "-?", "--help"):
            print(_USAGE.splitlines()[0])
            return 0
        if a.startswith("--"):
            sys.stderr.write("unknown option %s\n%s" % (a, _USAGE))
            return 2
        j = 1
        done = False
        while j < len(a):
            ch = a[j]
            if ch in "cmWX":
                val = a[j + 1:]
                if not val:
                    i += 1
                    if i >= len(args):
                        sys.stderr.write("Argument expected for the -%s option\n%s" % (ch, _USAGE))
                        return 2
                    val = args[i]
                if ch == "c":
                    mode, target, rest = "c", val, args[i + 1:]
                    done = True
                elif ch == "m":
                    mode, target, rest = "m", val, args[i + 1:]
                    done = True
                elif ch == "W":
                    warn.append(val)
                break
            if ch == "u":
                pass                              # outputs are captured whole: buffering does not change them
            elif ch == "B":
                sys.dont_write_bytecode = True
            elif ch in "IP":
                no_path = True
            elif ch in "EsSqObdviR":
                pass
            else:
                sys.stderr.write("Unknown option: -%s\n%s" % (ch, _USAGE))
                return 2
            j += 1
        if done:
            break
        i += 1
    if warn:
        sys.warnoptions.extend(warn)
        warnings._processoptions(warn)
    # sys.argv and sys.path[0] as CPython sets them
    if mode == "c":
        sys.argv = ["-c"] + rest
        p0 = ""
    elif mode == "m":
        sys.argv = ["-m"] + rest
        p0 = os.getcwd()
    elif mode == "file":
        sys.argv = [target] + rest
        p0 = os.path.dirname(os.path.abspath(target))
    else:
        sys.argv = ["-" if args[:1] == ["-"] else ""] + rest
        p0 = ""
    if not no_path:
        sys.path.insert(0, p0)
        # modules preloaded by the zygote that this directory shadows (a local statistics.py, ...) are dropped, so
        # the import finds the local one, as in a fresh interpreter
        try:
            d = p0 or os.getcwd()
            names = os.listdir(d)
            if not _preloaded_any.isdisjoint(names):
                for nm in _preloaded_any.intersection(names):
                    if nm.endswith(".py"):
                        for m in _preloaded_by_top[nm[:-3]]:
                            sys.modules.pop(m, None)
                    elif os.path.isfile(os.path.join(d, nm, "__init__.py")):
                        for m in _preloaded_by_top[nm]:
                            sys.modules.pop(m, None)
        except OSError:
            pass
    # (no importlib.invalidate_caches(): sys.path[0] is new to this process, and in 3.12 that call imports
    # importlib.metadata, ~30 M instructions)
    main = types.ModuleType("__main__")
    main.__dict__["__builtins__"] = builtins
    sys.modules["__main__"] = main
    try:
        if mode == "c":
            exec(compile(target, "<string>", "exec"), main.__dict__)
        elif mode == "m":
            runpy._run_module_as_main(target, alter_argv=True)
        elif mode == "file":
            path = target
            if os.path.isdir(path):
                runpy.run_path(path, run_name="__main__")
            else:
                try:
                    with open(path, "rb") as f:
                        src = f.read()
                except OSError as e:
                    sys.stderr.write("%s: can't open file %r: [Errno %d] %s\n" % (prog, os.path.abspath(path), e.errno, e.strerror))
                    return 2
                main.__file__ = path
                main.__cached__ = None
                exec(compile(src, path, "exec"), main.__dict__)
        else:
            src = sys.stdin.buffer.read()
            exec(compile(src, "<stdin>", "exec"), main.__dict__)
    except SystemExit as e:
        return _exit_code(e)
    except BaseException as e:  # noqa: BLE001
        tb = _strip_tb(e.__traceback__)
        try:
            sys.stdout.flush()    # like CPython's PyErr_Print: stdout first, then the traceback
        except Exception:  # noqa: BLE001
            pass
        try:
            sys.excepthook(type(e), e.with_traceback(tb), tb)
        except Exception:  # noqa: BLE001
            traceback.print_exception(type(e), e, tb)
        return 1
    return 0


_code = 0
try:
    _code = _main()
except SystemExit as _e:
    _code = _exit_code(_e)
try:
    atexit._run_exitfuncs()
except Exception:  # noqa: BLE001
    pass
_flush()
os._exit(_code)
