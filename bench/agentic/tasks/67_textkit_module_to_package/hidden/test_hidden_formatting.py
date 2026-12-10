import json
import os
import subprocess
import sys
import unittest

import textkit
import textkit.formatting as fmt
import textkit.formatting._text as text_mod
import textkit.formatting.durations as durations
import textkit.formatting.numbers as numbers
import textkit.formatting.tables as tables

HERE = os.path.dirname(os.path.abspath(__file__))
PUBLIC = {
    tables: ["ALIGNMENTS", "DEFAULT_ALIGN", "column_widths", "format_row", "format_table"],
    numbers: ["format_number", "human_bytes", "format_percent"],
    durations: ["format_duration", "parse_duration"],
}
PRIVATE = ["_visible_len", "_pad"]


class Layout(unittest.TestCase):
    def test_is_a_package(self):
        self.assertTrue(hasattr(fmt, "__path__"), "textkit.formatting is not a package")
        self.assertFalse(os.path.exists(os.path.join("textkit", "formatting.py")), "textkit/formatting.py still exists")

    def test_definitions_live_in_submodules(self):
        for mod, names in PUBLIC.items():
            for name in names:
                obj = getattr(mod, name)
                if callable(obj):
                    self.assertEqual(obj.__module__, mod.__name__, name)
        for name in PRIVATE:
            self.assertEqual(getattr(text_mod, name).__module__, "textkit.formatting._text", name)

    def test_reexports_are_the_same_objects(self):
        for mod, names in PUBLIC.items():
            for name in names:
                self.assertIs(getattr(fmt, name), getattr(mod, name), name)
        for name in PRIVATE:
            self.assertIs(getattr(fmt, name), getattr(text_mod, name), name)
        self.assertEqual(fmt.DEFAULT_ALIGN, "left")
        self.assertEqual(tuple(fmt.ALIGNMENTS), ("left", "right", "center"))
        self.assertEqual(sorted(fmt.__all__), sorted(n for names in PUBLIC.values() for n in names))
        self.assertIs(textkit.format_table, tables.format_table)
        self.assertIs(textkit.parse_duration, durations.parse_duration)

    def test_star_import(self):
        ns = {}
        exec("from textkit.formatting import *", ns)
        for names in PUBLIC.values():
            for name in names:
                self.assertIn(name, ns)

    def test_fresh_imports(self):
        for stmt in ["import textkit.formatting.tables", "import textkit.formatting.numbers",
                     "import textkit.formatting.durations", "import textkit.formatting._text",
                     "from textkit.formatting.tables import format_table; print(format_table([[1]]))",
                     "from textkit.formatting import _pad, _visible_len, format_table",
                     "import textkit.wrap, textkit.cli, textkit.report"]:
            r = subprocess.run([sys.executable, "-c", stmt], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertEqual(r.returncode, 0, "%s failed: %s" % (stmt, r.stderr.decode()[-500:]))

    def test_demo(self):
        r = subprocess.run([sys.executable, "-m", "textkit.formatting"], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE)
        self.assertEqual(r.returncode, 0, r.stderr.decode()[-500:])
        with open(os.path.join(HERE, "demo.out")) as f:
            self.assertEqual(r.stdout.decode(), f.read())


class Behaviour(unittest.TestCase):
    def test_golden(self):
        with open(os.path.join(HERE, "golden.json")) as f:
            g = json.load(f)
        self.assertEqual(fmt.format_table([("x", 1.5, None), ("\x1b[31mred\x1b[0m", -12000, "z"),
                                           ("long name here", 0, True)], headers=["a", "b", "c"]), g["table"])
        self.assertEqual(fmt.format_table([[1, 2], [333, "q"]], align="center"), g["table_noh"])
        self.assertEqual(fmt.format_row(["a", "bb"], [4, 4, 2], ["right", "center"], sep=":"), g["row"])
        self.assertEqual(fmt.column_widths([["\x1b[1mxx\x1b[0m", "y"], ["abc"]]), g["widths"])
        self.assertEqual([fmt.format_number(-9876543.21), fmt.format_number(0.005), fmt.format_number(12, decimals=1),
                          fmt.format_number(1e6, sep=".")], g["num"])
        self.assertEqual([fmt.human_bytes(0), fmt.human_bytes(1000), fmt.human_bytes(1048576, binary=True),
                          fmt.human_bytes(-2500), fmt.human_bytes(10 ** 18)], g["bytes"])
        self.assertEqual([fmt.format_percent(1), fmt.format_percent(0.12345, 3)], g["pct"])
        self.assertEqual([fmt.format_duration(0), fmt.format_duration(86400), fmt.format_duration(3600.9),
                          fmt.format_duration(-90061)], g["dur"])
        self.assertEqual([fmt.parse_duration("2d 4h 5m 6s"), fmt.parse_duration("10M"), fmt.parse_duration("0")],
                         g["parse"])
        self.assertEqual([fmt._pad("\x1b[1mab\x1b[0m", 4, "center"), fmt._visible_len("\x1b[0;1mabc")], g["pad"])
        with self.assertRaises(ValueError):
            fmt.parse_duration("5 parsecs")
        with self.assertRaises(ValueError):
            fmt.format_row(["a"], [3], "middle")

    def test_cli(self):
        r = subprocess.run([sys.executable, "-m", "textkit", "duration", "1h30m", "59"], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE)
        self.assertEqual((r.returncode, r.stdout.decode()), (0, "1h 30m 00s\n59s\n"), r.stderr.decode()[-300:])
        r = subprocess.run([sys.executable, "-m", "textkit", "bytes", "--binary", "1536"], stdout=subprocess.PIPE)
        self.assertEqual(r.stdout.decode(), "1.5 KiB\n")


if __name__ == "__main__":
    unittest.main()
