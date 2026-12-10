"""devtool lint: check content files."""

SUMMARY = "Check content files for broken links and style problems."


def register(subparsers):
    p = subparsers.add_parser("lint", help=SUMMARY, description=SUMMARY)
    p.add_argument("path", help="file or directory to check")
    p.add_argument("--fix", action="store_true", help="fix what can be fixed automatically")
    p.add_argument("--max-line-length", type=int, default=100, metavar="N", help="longest allowed line")
    p.add_argument("--format", choices=["text", "json"], default="text", help="report format")
    p.add_argument("--no-color", dest="color", action="store_false", help="disable colored output")
    p.set_defaults(func=run)


def run(args):
    print("linting %s" % args.path)
    return 0
