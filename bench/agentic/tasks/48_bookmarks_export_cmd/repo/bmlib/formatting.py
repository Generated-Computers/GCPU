"""Human-readable output of the `list` command."""


def format_line(b):
    """'   3  Python docs <https://docs.python.org/3/>  [docs, python]'"""
    title = b.title or b.url
    line = "%4d  %s <%s>" % (b.id, title, b.url)
    if b.tags:
        line += "  [%s]" % ", ".join(b.tags)
    return line


def format_list(bookmarks):
    return "".join(format_line(b) + "\n" for b in bookmarks)
