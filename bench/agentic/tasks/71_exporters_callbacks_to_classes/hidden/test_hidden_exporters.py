import inspect
import io
import os
import subprocess
import sys
import unittest

from tabular import exporters
from tabular.exporters import Exporter, available_formats, get_exporter
from tabular.plugins import load_plugin
from tabular.run import export

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
PLUGIN = os.path.join(WS, "plugins", "html_exporter.py")


def golden(name):
    with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
        return f.read()


def cli(*args):
    p = subprocess.run([sys.executable, "-m", "tabular"] + list(args), cwd=WS, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True, encoding="utf-8", timeout=30)
    return p.returncode, p.stdout, p.stderr


class Outputs(unittest.TestCase):
    def test_golden_via_cli(self):
        inputs = {"people": "examples/people.csv", "tricky": "__grade__/data/tricky.csv",
                  "empty": "__grade__/data/empty.csv"}
        for base, path in inputs.items():
            for fmt in ["csv", "json", "md", "html"]:
                code, out, err = cli(path, "--plugin", "plugins/html_exporter.py", "-f", fmt)
                self.assertEqual((code, err), (0, ""), "%s %s" % (base, fmt))
                self.assertEqual(out, golden("%s.%s" % (base, fmt)), "%s as %s" % (base, fmt))
        self.assertEqual(cli("examples/people.csv", "-f", "md", "-c", "score,name")[1], golden("people_cols.md"))
        self.assertEqual(cli("__grade__/data/tricky.csv", "--plugin", "plugins/html_exporter.py", "-f", "html",
                             "-c", "note,key")[1], golden("tricky_cols.html"))
        self.assertEqual(cli("--list-formats", "--plugin", "plugins/html_exporter.py"), (0, "csv\nhtml\njson\nmd\n", ""))
        self.assertEqual(cli("examples/people.csv", "-f", "html"), (2, "", "tabular: unknown format: html\n"))


class Hierarchy(unittest.TestCase):
    def test_builtin_classes(self):
        for cls_name, fmt in [("CsvExporter", "csv"), ("JsonExporter", "json"), ("MarkdownExporter", "md")]:
            cls = getattr(exporters, cls_name)
            self.assertTrue(issubclass(cls, Exporter), cls_name)
            self.assertEqual(cls.name, fmt)
            self.assertIs(get_exporter(fmt), cls)
        self.assertTrue(inspect.isabstract(Exporter))
        self.assertIsNone(Exporter.name)

    def test_old_api_removed(self):
        self.assertFalse(hasattr(exporters, "EXPORTERS"))
        self.assertFalse(hasattr(exporters, "register_exporter"))

    def test_abstract_enforced(self):
        with self.assertRaises(TypeError):
            Exporter(io.StringIO(), ["a"])

        class NoRow(Exporter):
            def begin(self):
                pass

        with self.assertRaises(TypeError):
            NoRow(io.StringIO(), ["a"])

    def test_auto_registration_and_defaults(self):
        calls = []

        class Recorder(Exporter):
            name = "hidden-rec"

            def write_row(self, values):
                calls.append((id(self), self.out, list(self.columns), values))

        self.assertIs(get_exporter("hidden-rec"), Recorder)
        self.assertIn("hidden-rec", available_formats())
        out = io.StringIO()
        self.assertEqual(export([{"a": 1, "b": None}, ("x", 2.5)], ("a", "b"), "hidden-rec", out), 2)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual([c[1:] for c in calls], [(out, ["a", "b"], ["1", ""]), (out, ["a", "b"], ["x", "2.5"])])
        self.assertEqual(calls[0][0], calls[1][0])
        self.assertEqual(export([], ["a"], "hidden-rec", io.StringIO()), 0)

    def test_call_order(self):
        log = []

        class Tracer(Exporter):
            name = "hidden-trace"

            def begin(self):
                log.append(("begin", self.columns))

            def write_row(self, values):
                log.append(("row", values))

            def end(self):
                log.append(("end",))

        export([[1, 2]], iter(["p", "q"]), "hidden-trace", io.StringIO())
        export([], ["p"], "hidden-trace", io.StringIO())
        self.assertEqual(log, [("begin", ["p", "q"]), ("row", ["1", "2"]), ("end",), ("begin", ["p"]), ("end",)])

    def test_unnamed_subclasses_not_registered(self):
        before = available_formats()

        class Intermediate(Exporter):
            def write_row(self, values):
                self.out.write("|".join(values) + "\n")

        class LoudCsv(exporters.CsvExporter):
            def write_row(self, values):
                super().write_row([v.upper() for v in values])

        self.assertEqual(available_formats(), before)
        self.assertIs(get_exporter("csv"), exporters.CsvExporter)

        class Piped(Intermediate):
            name = "hidden-piped"

        out = io.StringIO()
        export([["a", "b"]], ["x", "y"], "hidden-piped", out)
        self.assertEqual(out.getvalue(), "a|b\n")
        self.assertEqual(available_formats(), sorted(before + ["hidden-piped"]))

    def test_duplicate_name(self):
        class First(Exporter):
            name = "hidden-dup"

            def write_row(self, values):
                pass

        with self.assertRaises(ValueError) as cm:
            class Second(Exporter):
                name = "hidden-dup"

                def write_row(self, values):
                    pass
        self.assertIn("hidden-dup", str(cm.exception))
        self.assertIs(get_exporter("hidden-dup"), First)
        with self.assertRaises(ValueError):
            class ThirdCsv(Exporter):
                name = "csv"

                def write_row(self, values):
                    pass
        self.assertIs(get_exporter("csv"), exporters.CsvExporter)

    def test_unknown(self):
        with self.assertRaises(ValueError) as cm:
            get_exporter("nope")
        self.assertEqual(str(cm.exception), "unknown format: nope")
        with self.assertRaises(ValueError) as cm:
            export([], ["a"], "nope2", io.StringIO())
        self.assertEqual(str(cm.exception), "unknown format: nope2")

    def test_plugin_is_a_subclass(self):
        mod = load_plugin(PLUGIN)
        self.assertTrue(issubclass(mod.HtmlExporter, Exporter))
        self.assertEqual(mod.HtmlExporter.name, "html")
        self.assertIs(get_exporter("html"), mod.HtmlExporter)
        out = io.StringIO()
        export([["<x>"]], ["c&d"], "html", out)
        self.assertEqual(out.getvalue(), '<table>\n  <thead>\n    <tr><th>c&amp;d</th></tr>\n  </thead>\n  <tbody>\n'
                                         '    <tr class="odd"><td>&lt;x&gt;</td></tr>\n  </tbody>\n</table>\n'
                                         '<!-- 1 rows -->\n')


if __name__ == "__main__":
    unittest.main()
