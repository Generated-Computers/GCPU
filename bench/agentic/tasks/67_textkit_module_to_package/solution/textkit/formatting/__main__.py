"""Demo: python3 -m textkit.formatting"""
from .durations import format_duration, parse_duration
from .numbers import format_number, format_percent, human_bytes
from .tables import format_table


def _demo():
    downloads = [
        ("alpha.tar.gz", 1536, 0.256, 3725),
        ("beta.iso", 4700000000, 1.0, 59),
        ("gamma.zip", 12, 0.0004, 90061),
    ]
    print(format_table(
        [(name, human_bytes(size), format_percent(done), format_duration(eta)) for name, size, done, eta in downloads],
        headers=["file", "size", "done", "eta"], align=["left", "right", "right", "right"]))
    print()
    print(format_table([("files", 3), ("bytes", 4700001548), ("ratio", 0.3335)], headers=["stat", "value"]))
    print()
    print("format_number(1234567.891) =", format_number(1234567.891))
    print("human_bytes(1536, binary=True) =", human_bytes(1536, binary=True))
    print("parse_duration('1h 30m') =", parse_duration("1h 30m"))


if __name__ == "__main__":
    _demo()
