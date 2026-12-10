"""Print one page of a text file's lines."""
import argparse
import sys

from .paginator import InvalidPage, Paginator


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pagekit", description=__doc__)
    ap.add_argument("file")
    ap.add_argument("--per-page", type=int, default=10)
    ap.add_argument("--page", default="1")
    ap.add_argument("--orphans", type=int, default=0)
    args = ap.parse_args(argv)
    with open(args.file) as fh:
        lines = [line.rstrip("\n") for line in fh]
    paginator = Paginator(lines, args.per_page, orphans=args.orphans)
    try:
        page = paginator.page(args.page)
    except InvalidPage as e:
        sys.stderr.write("error: %s\n" % e)
        return 2
    for line in page:
        print(line)
    print("Page %d of %d (items %d-%d of %d)" % (page.number, paginator.num_pages, page.start_index,
                                                 page.end_index, paginator.count))
    return 0
