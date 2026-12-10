import io
import unittest

from tabular import exporters
from tabular.run import export

COLS = ["id", "name"]
ROWS = [{"id": 1, "name": "a|b"}, {"id": 2, "name": None}, (3, 'say "hi"')]


def render(fmt, rows=ROWS, cols=COLS):
    out = io.StringIO()
    n = export(rows, cols, fmt, out)
    return n, out.getvalue()


class Builtins(unittest.TestCase):
    def test_csv(self):
        self.assertEqual(render("csv"), (3, 'id,name\n1,a|b\n2,\n3,"say ""hi"""\n'))

    def test_json(self):
        self.assertEqual(render("json"), (3, '[\n  {"id": "1", "name": "a|b"},\n  {"id": "2", "name": ""},\n'
                                             '  {"id": "3", "name": "say \\"hi\\""}\n]\n'))
        self.assertEqual(render("json", rows=[]), (0, "[]\n"))

    def test_md(self):
        self.assertEqual(render("md")[1], "| id  | name     |\n|-----|----------|\n| 1   | a\\|b     |\n"
                                          "| 2   |          |\n| 3   | say \"hi\" |\n")

    def test_unknown(self):
        with self.assertRaises(ValueError):
            render("xml")

    def test_formats(self):
        self.assertTrue({"csv", "json", "md"} <= set(exporters.available_formats()))


class Registration(unittest.TestCase):
    def test_custom_format(self):
        class TsvTestExporter(exporters.Exporter):
            name = "tsv-test"

            def write_row(self, values):
                self.out.write("\t".join(values) + "\n")

        self.assertIs(exporters.get_exporter("tsv-test"), TsvTestExporter)
        self.assertEqual(render("tsv-test"), (3, '1\ta|b\n2\t\n3\tsay "hi"\n'))
        with self.assertRaises(ValueError):
            class Again(exporters.Exporter):
                name = "tsv-test"

                def write_row(self, values):
                    pass

    def test_abstract(self):
        with self.assertRaises(TypeError):
            exporters.Exporter(io.StringIO(), COLS)


if __name__ == "__main__":
    unittest.main()
