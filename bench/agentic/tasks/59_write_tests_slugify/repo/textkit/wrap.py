"""Line wrapping for plain-text e-mails."""


def wrap(text, width=72):
    """Greedy word wrap: words are separated by single spaces, a line is never longer than `width` unless it
    holds a single word that is longer. Returns a list of lines (empty for blank text)."""
    if width < 1:
        raise ValueError("width must be >= 1")
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = word if not line else line + " " + word
    if line:
        lines.append(line)
    return lines


def shorten(text, width, placeholder="..."):
    """Collapse whitespace and, if the result is longer than `width`, cut it at a word boundary and append
    `placeholder` so that the result fits in `width`."""
    words = text.split()
    full = " ".join(words)
    if len(full) <= width:
        return full
    out = ""
    for word in words:
        candidate = word if not out else out + " " + word
        if len(candidate) + len(placeholder) > width:
            break
        out = candidate
    return out + placeholder
