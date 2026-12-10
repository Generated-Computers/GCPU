"""python3 -m webfetch URL [--timeout SECONDS] [--retries N] [--backoff SECONDS] [-o FILE]"""
import argparse
import sys

from .client import Client
from .errors import FetchError


def build_parser():
    ap = argparse.ArgumentParser(prog="webfetch", description="GET a URL and print the body.")
    ap.add_argument("url")
    ap.add_argument("--timeout", type=float, default=10.0, metavar="SECONDS")
    ap.add_argument("--retries", type=int, default=0, metavar="N", help="retry transient failures N times")
    ap.add_argument("--backoff", type=float, default=0.5, metavar="SECONDS",
                    help="sleep SECONDS * 2**(k-1) before the k-th retry")
    ap.add_argument("-o", "--output", default=None, metavar="FILE", help="write the body to FILE")
    return ap


def main(argv=None, transport=None):
    args = build_parser().parse_args(argv)
    if transport is None:
        from .transports import urllib_transport as transport
    try:
        body = Client(transport, timeout=args.timeout, retries=args.retries, backoff=args.backoff).get(args.url)
    except (FetchError, ValueError) as e:
        print("webfetch: %s" % e, file=sys.stderr)
        return 1
    if args.output:
        with open(args.output, "w") as f:
            f.write(body)
    else:
        sys.stdout.write(body)
    return 0
