import unittest

from textpipe import TransformError, names, run


class TestTransforms(unittest.TestCase):
    def test_case(self):
        self.assertEqual(run("Ab\n", ["upper"]), "AB\n")
        self.assertEqual(run("Ab\n", ["lower"]), "ab\n")

    def test_strip_keeps_endings(self):
        self.assertEqual(run("a  \r\nb\t\nc ", ["strip"]), "a\r\nb\nc")

    def test_squeeze(self):
        self.assertEqual(run("a\n\n\n  \nb\n\n", ["squeeze"]), "a\n\nb\n\n")

    def test_replace_head_chain(self):
        self.assertEqual(run("x1\nx2\nx3\n", ["replace:x:y", "head:2"]), "y1\ny2\n")

    def test_errors(self):
        for spec, msg in [("nope", "unknown transform: nope"), ("head:x", "head: bad count 'x'"),
                          ("head", "head: expected 1 to 1 argument(s), got 0"),
                          ("upper:1", "upper: expected 0 to 0 argument(s), got 1")]:
            with self.assertRaises(TransformError) as cm:
                run("text", [spec])
            self.assertEqual(str(cm.exception), msg)

    def test_names(self):
        for n in ["head", "lower", "replace", "squeeze", "strip", "upper"]:
            self.assertIn(n, names())
        self.assertEqual(names(), sorted(names()))


if __name__ == "__main__":
    unittest.main()
