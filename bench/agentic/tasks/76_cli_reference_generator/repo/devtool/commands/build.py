"""devtool build: render the site."""

SUMMARY = "Build the site into the output directory."


def register(subparsers):
    p = subparsers.add_parser("build", help=SUMMARY, description=SUMMARY)
    p.add_argument("-o", "--out-dir", metavar="DIR", default="public", help="output directory")
    p.add_argument("-j", "--jobs", type=int, default=4, metavar="N", help="number of parallel workers")
    p.add_argument("--drafts", action="store_true", help="also render pages marked as drafts")
    p.add_argument("--base-url", help="URL the site will be served from")
    p.add_argument("--minify", choices=["none", "html", "all"], default="html", help="what to minify")
    p.set_defaults(func=run)


def run(args):
    print("building into %s with %d workers" % (args.out_dir, args.jobs))
    return 0
