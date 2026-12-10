import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*args):
    p = subprocess.run([sys.executable, "-m", "tabular"] + list(args), cwd=ROOT, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True, encoding="utf-8")
    return p.returncode, p.stdout, p.stderr


class Cli(unittest.TestCase):
    def test_csv_columns(self):
        code, out, _ = run("examples/people.csv", "-c", "name,score")
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines()[:2], ["name,score", "Ada Lovelace,98"])

    def test_html_plugin(self):
        code, out, _ = run("examples/people.csv", "--plugin", "plugins/html_exporter.py", "-f", "html", "-c", "name")
        self.assertEqual(code, 0)
        self.assertIn('<tr class="even"><td>Grace &quot;Amazing&quot; Hopper</td></tr>', out)
        self.assertTrue(out.endswith("<!-- 4 rows -->\n"))

    def test_unknown_format(self):
        self.assertEqual(run("examples/people.csv", "-f", "xml"), (2, "", "tabular: unknown format: xml\n"))


if __name__ == "__main__":
    unittest.main()
