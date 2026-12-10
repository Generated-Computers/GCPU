"""devtool serve: preview the built site."""

SUMMARY = "Serve the built site locally."


def register(subparsers):
    p = subparsers.add_parser("serve", help=SUMMARY, description=SUMMARY)
    p.add_argument("-p", "--port", type=int, default=8000, help="port to listen on")
    p.add_argument("--root", metavar="DIR", default="public", help="directory to serve")
    p.add_argument("--open", action="store_true", help="open the site in a browser")
    p.set_defaults(func=run)


def run(args):
    print("serving %s on http://localhost:%d/" % (args.root, args.port))
    return 0
