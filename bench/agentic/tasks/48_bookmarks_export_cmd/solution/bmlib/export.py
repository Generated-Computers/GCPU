"""Export formats for the `export` command."""
import csv
import io
import json

FORMATS = ("json", "csv", "md")


def export_json(bookmarks):
    items = [b.to_dict() for b in bookmarks]
    return json.dumps(items, indent=2, ensure_ascii=False) + "\n"


def export_csv(bookmarks):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["id", "url", "title", "tags", "added"])
    for b in bookmarks:
        w.writerow([b.id, b.url, b.title, ";".join(b.tags), b.added])
    return buf.getvalue()


def _md_title(text):
    return text.replace("[", "\\[").replace("]", "\\]")


def export_md(bookmarks):
    lines = ["# Bookmarks", ""]
    for b in bookmarks:
        line = "- [%s](%s)" % (_md_title(b.title or b.url), b.url)
        line += "".join(" #" + t for t in b.tags)
        lines.append(line)
    return "\n".join(lines) + "\n"


EXPORTERS = {"json": export_json, "csv": export_csv, "md": export_md}
