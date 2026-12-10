"""Load an SQL dump (like the snapshots in fixtures/) into a new SQLite database file.

Usage: python -m shopdb.load DUMP.sql DATABASE
"""
import os
import sqlite3
import sys


def load_dump(sql_path, conn):
    with open(sql_path, encoding="utf-8") as f:
        conn.executescript(f.read())


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("usage: python -m shopdb.load DUMP.sql DATABASE", file=sys.stderr)
        return 2
    if os.path.exists(argv[1]):
        print("%s already exists" % argv[1], file=sys.stderr)
        return 1
    conn = sqlite3.connect(argv[1])
    load_dump(argv[0], conn)
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    conn.close()
    print("loaded %s into %s (schema version %d)" % (argv[0], argv[1], version))
    return 0


if __name__ == "__main__":
    sys.exit(main())
