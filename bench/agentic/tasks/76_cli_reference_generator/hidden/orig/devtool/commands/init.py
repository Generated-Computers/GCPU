"""devtool init: create a new project."""
import os

SUMMARY = "Create a new project skeleton."
TEMPLATES = ["basic", "blog", "docs"]


def register(subparsers):
    p = subparsers.add_parser("init", help=SUMMARY, description=SUMMARY)
    p.add_argument("name", help="name of the project directory")
    p.add_argument("--template", choices=TEMPLATES, default="basic", help="starter template")
    p.add_argument("--force", action="store_true", help="overwrite an existing directory")
    p.set_defaults(func=run)


def run(args):
    if os.path.exists(args.name) and not args.force:
        print("devtool: %s already exists (use --force)" % args.name)
        return 1
    os.makedirs(os.path.join(args.name, "content"), exist_ok=True)
    with open(os.path.join(args.name, "site.ini"), "w") as f:
        f.write("[site]\ntemplate = %s\n" % args.template)
    return 0
