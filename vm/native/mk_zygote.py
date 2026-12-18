"""Native zygote: vm/guests/python/_gcpu_zygote.py with its last block (serve the request, os._exit) turned into a
function _serve() that returns the exit code: native CPython is not forked from a parked process; the device
runtime restores the snapshot taken after INIT and calls _serve() (vm/native/npy_glue.c).
usage: python3 mk_zygote.py SRC DST"""
import sys

src = open(sys.argv[1]).read()
tail = "\n_code = 0\ntry:\n    _code = _main()\n"
k = src.index(tail)
body = src[:k]
# optional C modules this build may lack (sqlite3: not compiled for nvptx yet): preload what exists
body = body.replace("import sqlite3, sqlite3.dbapi2, getopt,", "try:\n    import sqlite3, sqlite3.dbapi2  # noqa: E401\nexcept ImportError:\n    pass\nimport getopt,")
body = body.replace("    except SystemExit as e:\n", "    except _GcpuHardExit:\n        raise\n    except SystemExit as e:\n")
serve = '''


_orig_sp_run = subprocess.run


def _gcpu_sp_run(*popenargs, input=None, capture_output=False, timeout=None, check=False, **kwargs):
    cmd = popenargs[0] if popenargs else kwargs.get("args")
    if (kwargs.get("shell") or not isinstance(cmd, (list, tuple)) or len(cmd) < 2
            or not isinstance(cmd[0], (str, bytes, os.PathLike))):
        return _orig_sp_run(*popenargs, input=input, capture_output=capture_output, timeout=timeout, check=check, **kwargs)
    exe = os.fsdecode(cmd[0])
    base = os.path.basename(exe)
    if exe != sys.executable and base not in ("python", "python3", "python3.12"):
        return _orig_sp_run(*popenargs, input=input, capture_output=capture_output, timeout=timeout, check=check, **kwargs)
    argv = [os.fsdecode(a) for a in cmd[1:]]
    i = 0
    while i < len(argv) and argv[i].startswith("-") and argv[i] not in ("-m", "-c", "-"):
        if argv[i] in ("-u", "-B", "-S", "-E", "-I", "-s", "-O", "-OO"):
            i += 1
        else:
            return _orig_sp_run(*popenargs, input=input, capture_output=capture_output, timeout=timeout, check=check, **kwargs)
    if i >= len(argv):
        return _orig_sp_run(*popenargs, input=input, capture_output=capture_output, timeout=timeout, check=check, **kwargs)
    mode = argv[i]
    if mode in ("-m", "-c"):
        if i + 1 >= len(argv):
            return _orig_sp_run(*popenargs, input=input, capture_output=capture_output, timeout=timeout, check=check, **kwargs)
        target = argv[i + 1]
        sub_argv = [target] + argv[i + 2:]
    else:
        mode = "file"
        target = argv[i]
        sub_argv = argv[i:]

    text = bool(kwargs.get("text") or kwargs.get("universal_newlines") or kwargs.get("encoding") or kwargs.get("errors"))
    enc = kwargs.get("encoding") or "utf-8"
    errs = kwargs.get("errors") or "replace"
    cap_out = capture_output or kwargs.get("stdout") == subprocess.PIPE
    cap_err = capture_output or kwargs.get("stderr") == subprocess.PIPE
    err_to_out = kwargs.get("stderr") == subprocess.STDOUT
    cwd = kwargs.get("cwd")
    env = kwargs.get("env")

    old_argv, old_path = sys.argv[:], sys.path[:]
    old_cwd = os.getcwd()
    old_env = dict(os.environ) if env is not None else None
    old_in, old_out, old_err = sys.stdin, sys.stdout, sys.stderr
    old_mods = dict(sys.modules)

    out_buf = io.StringIO() if (cap_out or err_to_out) else None
    err_buf = out_buf if err_to_out else (io.StringIO() if cap_err else None)
    if input is not None:
        in_str = input if isinstance(input, str) else input.decode(enc, errs)
        sys.stdin = io.StringIO(in_str)
    elif kwargs.get("stdin") == subprocess.DEVNULL:
        sys.stdin = io.StringIO("")
    if out_buf is not None:
        sys.stdout = out_buf
    elif kwargs.get("stdout") == subprocess.DEVNULL:
        sys.stdout = io.StringIO()
    if err_buf is not None:
        sys.stderr = err_buf
    elif kwargs.get("stderr") == subprocess.DEVNULL:
        sys.stderr = io.StringIO()

    rc = 0
    try:
        if cwd is not None:
            os.chdir(os.fsdecode(cwd))
        if env is not None:
            os.environ.clear()
            for k, v in env.items():
                os.environ[os.fsdecode(k)] = os.fsdecode(v)
        sys.argv = sub_argv
        if mode == "-m":
            if "" not in sys.path:
                sys.path.insert(0, "")
            # clear non-preloaded modules so fresh env/globals apply to the target module
            for _m in list(sys.modules):
                if _m not in _startup and _m not in _preloaded:
                    sys.modules.pop(_m, None)
            runpy.run_module(target, run_name="__main__", alter_sys=True)
        elif mode == "-c":
            sys.argv = ["-c"] + sub_argv[1:]
            exec(compile(target, "<string>", "exec"), {"__name__": "__main__", "__builtins__": builtins})
        else:
            pdir = os.path.dirname(os.path.abspath(target))
            sys.path.insert(0, pdir)
            runpy.run_path(target, run_name="__main__")
    except SystemExit as _e:
        rc = _exit_code(_e)
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        rc = 1
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path
        sys.stdin, sys.stdout, sys.stderr = old_in, old_out, old_err
        os.chdir(old_cwd)
        if old_env is not None:
            os.environ.clear()
            os.environ.update(old_env)
        for _m in list(sys.modules):
            if _m not in old_mods:
                sys.modules.pop(_m, None)
        sys.modules.update(old_mods)

    out_val = None
    if cap_out:
        s = out_buf.getvalue()
        out_val = s if text else s.encode(enc, errs)
    err_val = None
    if cap_err and not err_to_out:
        s = err_buf.getvalue()
        err_val = s if text else s.encode(enc, errs)
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, output=out_val, stderr=err_val)
    return subprocess.CompletedProcess(cmd, rc, out_val, err_val)


subprocess.run = _gcpu_sp_run


class _GcpuHardExit(BaseException):
    def __init__(self, code=0):
        self.code = code


os._exit = lambda code=0: (_ for _ in ()).throw(_GcpuHardExit(code))


def _serve():
    _code = 0
    _run_atexit = True
    try:
        _code = _main()
    except _GcpuHardExit as _e:
        _code = int(_e.code) & 255
        _run_atexit = False
    except SystemExit as _e:
        _code = _exit_code(_e)
    if _run_atexit and atexit._ncallbacks():
        try:
            atexit._run_exitfuncs()
        except Exception:  # noqa: BLE001
            pass
    _flush()
    return _code
'''
open(sys.argv[2], "w").write(body.rstrip() + "\n" + serve)
