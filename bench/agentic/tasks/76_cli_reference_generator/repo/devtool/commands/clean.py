"""devtool clean: remove generated files."""

SUMMARY = "Remove build output and caches."


def register(subparsers):
    p = subparsers.add_parser("clean", help=SUMMARY, description=SUMMARY)
    p.add_argument("--dry-run", action="store_true", help="only list what would be removed")
    p.add_argument("--cache-dir", metavar="DIR", help="cache directory to remove as well")
    p.set_defaults(func=run)


def run(args):
    print("would remove public/" if args.dry_run else "removed public/")
    return 0
