"""Output formatting."""


def contact_line(c):
    """'name <email> phone' (no trailing space when there is no phone)."""
    line = "%s <%s>" % (c["name"], c["email"])
    if c.get("phone"):
        line += " " + c["phone"]
    return line
