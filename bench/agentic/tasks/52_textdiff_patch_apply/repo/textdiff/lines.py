"""Lines keep their line terminator; only '\n' separates lines.

split_lines("a\nb") == ["a\n", "b"]   (the last line has no newline)
split_lines("a\n") == ["a\n"]
split_lines("") == []
"""

NO_NEWLINE = "\\ No newline at end of file\n"


def split_lines(text):
    lines = text.split("\n")
    out = [line + "\n" for line in lines[:-1]]
    if lines[-1]:
        out.append(lines[-1])
    return out


def join_lines(lines):
    return "".join(lines)
