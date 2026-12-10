"""Markdown export of the whole database."""


def export_markdown(repo):
    """All notes of the NoteRepository `repo` as one Markdown document."""
    notes = repo.list()
    if not notes:
        return "# Notes\n\n(no notes)\n"
    out = ["# Notes\n"]
    for n in notes:
        out.append("\n## %s\n" % n.title)
        if n.body:
            out.append("\n%s\n" % n.body.rstrip("\n"))
        if n.tags:
            out.append("\nTags: %s\n" % ", ".join(n.tags))
    return "".join(out)
