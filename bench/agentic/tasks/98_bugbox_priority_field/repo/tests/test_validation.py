import unittest

from bugbox.validation import ValidationError, check_choice, check_label, check_title


class ValidationTest(unittest.TestCase):
    def test_choice(self):
        self.assertEqual(check_choice("b", ("a", "b"), "thing"), "b")
        with self.assertRaises(ValidationError) as cm:
            check_choice("c", ("a", "b"), "thing")
        self.assertEqual(str(cm.exception), "invalid thing 'c' (expected one of: a, b)")

    def test_title(self):
        self.assertEqual(check_title(" a \t b "), "a b")
        for bad in ("", "   ", "x" * 81):
            with self.assertRaises(ValidationError):
                check_title(bad)

    def test_label(self):
        self.assertEqual(check_label("ui-2"), "ui-2")
        for bad in ("UI", "-x", "a b", ""):
            with self.assertRaises(ValidationError):
                check_label(bad)


if __name__ == "__main__":
    unittest.main()
