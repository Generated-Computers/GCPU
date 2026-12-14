"""GCPU nvptx64: _PyUnicode_InitStaticStrings (Include/internal/pycore_unicodeobject_generated.h) is ~2,800
straight-line interning calls, 117k PTX lines in one function, which dominates ptxas time. Under __NVPTX__ it
becomes a loop over a table of the same objects (it runs once, at interpreter start).
usage: python3 table_static_strings.py CPYTHON_SRC_DIR"""
import os
import re
import sys

p = os.path.join(sys.argv[1], "Include", "internal", "pycore_unicodeobject_generated.h")
s = open(p).read()
if "__NVPTX__" in s:
    sys.exit(0)
head = "_PyUnicode_InitStaticStrings(PyInterpreterState *interp) {\n    PyObject *string;\n"
k = s.index(head) + len(head)
exprs = re.findall(r"^    string = (.*);$", s, re.M)
table = ("#ifdef __NVPTX__\n    static PyObject *const gcpu_tab[] = {\n" + "".join("        %s,\n" % e for e in exprs) +
         "    };\n    for (unsigned long i = 0; i < sizeof gcpu_tab / sizeof gcpu_tab[0]; i++) {\n"
         "        string = gcpu_tab[i];\n        _PyUnicode_InternStatic(interp, &string);\n    }\n#else\n")
end = s.index("}\n/* End auto-generated code */")
s = s[:k] + table + s[k:end] + "#endif\n" + s[end:]
open(p, "w").write(s)
print("table_static_strings: %d strings" % len(exprs))
