from .util import total


def main(lines):
    """Print the invoice total."""
    print("Total: %.2f" % total(lines))
