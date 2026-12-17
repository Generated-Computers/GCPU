/* npy_glue.c - CPython's hooks for the GCPU device runtime (gcpu_rt.cpp): INIT starts the interpreter like
 * `python3 -I` and imports the native zygote (vm/native/mk_zygote.py); CALL runs one request (_serve()). */
#define Py_BUILD_CORE 1
#include "Python.h"
#include "pycore_interp.h"

void __gcpu_set_breaker(int *);
void _PyObject_BlockCache(int on);          /* obmalloc.c: in memory that does not survive the kernel */

static char *zargv[] = {"/usr/bin/python3", "-I", "-c", "pass", NULL};

int gcpu_main_init(void)
{
    _PyObject_BlockCache(1);
    PyStatus st;
    PyPreConfig pre;
    PyPreConfig_InitPythonConfig(&pre);
    pre.parse_argv = 1;
    st = Py_PreInitializeFromBytesArgs(&pre, 4, zargv);
    if (PyStatus_Exception(st)) return 2;
    PyConfig cfg;
    PyConfig_InitPythonConfig(&cfg);
    cfg.parse_argv = 1;
    cfg.install_signal_handlers = 0;
    st = PyConfig_SetBytesString(&cfg, &cfg.program_name, "/usr/bin/python3");
    if (!PyStatus_Exception(st)) st = PyConfig_SetBytesString(&cfg, &cfg.executable, "/usr/bin/python3");
    if (!PyStatus_Exception(st)) st = PyConfig_SetBytesArgv(&cfg, 4, zargv);
    if (!PyStatus_Exception(st)) st = Py_InitializeFromConfig(&cfg);
    PyConfig_Clear(&cfg);
    if (PyStatus_Exception(st)) {
        fprintf(stderr, "npy: init failed: %s: %s\n", st.func ? st.func : "?", st.err_msg ? st.err_msg : "?");
        return 3;
    }
    const char *z = getenv("GCPU_ZYGOTE");
    PyObject *m = PyImport_ImportModule(z && *z ? z : "_gcpu_zygote_n");
    if (!m) { PyErr_Print(); return 4; }
    Py_DECREF(m);
    _PyObject_BlockCache(0);
    __gcpu_set_breaker((int *)&PyInterpreterState_Main()->ceval.eval_breaker._value);
    return 0;
}

int gcpu_main_call(void)
{
    _PyObject_BlockCache(1);
    const char *z = getenv("GCPU_ZYGOTE");
    PyObject *m = PyImport_ImportModule(z && *z ? z : "_gcpu_zygote_n");
    if (!m) { PyErr_Print(); return 120; }
    PyObject *r = PyObject_CallMethod(m, "_serve", NULL);
    Py_DECREF(m);
    if (!r) { PyErr_Print(); return 1; }
    long c = PyLong_AsLong(r);
    Py_DECREF(r);
    return (int)c;
}
