import unittest

from envmap.values import decode_value, encode_value


class ValueTests(unittest.TestCase):
    def test_encode(self):
        self.assertEqual(encode_value("hello"), "hello")
        self.assertEqual(encode_value(8080), "8080")
        self.assertEqual(encode_value(0.5), "0.5")

    def test_decode(self):
        self.assertEqual(decode_value("8080"), 8080)
        self.assertEqual(decode_value("0.5"), 0.5)
        self.assertEqual(decode_value("hello"), "hello")
        self.assertEqual(decode_value(""), "")


if __name__ == "__main__":
    unittest.main()
