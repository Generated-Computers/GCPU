"""Change some argparse definitions in a copy of the workspace (argv[1]) to check the generator follows them."""
import os
import sys

root = sys.argv[1]


def edit(rel, old, new):
    path = os.path.join(root, rel)
    with open(path) as f:
        text = f.read()
    if old not in text:
        sys.exit("FAIL: %s was changed unexpectedly (cannot find %r)" % (rel, old))
    with open(path, "w") as f:
        f.write(text.replace(old, new, 1))


edit("devtool/commands/serve.py", 'help="port to listen on")\n',
     'help="port to listen on")\n    p.add_argument("--host", default="127.0.0.1", help="interface to bind")\n')
edit("devtool/commands/build.py", 'type=int, default=4,', 'type=int, default=8,')
edit("devtool/commands/clean.py", 'SUMMARY = "Remove build output and caches."', 'SUMMARY = "Remove generated files."')
edit("devtool/commands/lint.py", 'help="fix what can be fixed automatically")\n',
     'help="fix what can be fixed automatically")\n'
     '    p.add_argument("-x", "--exclude", metavar="GLOB", action="append", help="skip matching files")\n')
edit("devtool/commands/init.py", 'TEMPLATES = ["basic", "blog", "docs"]', 'TEMPLATES = ["basic", "blog", "docs", "shop"]')
