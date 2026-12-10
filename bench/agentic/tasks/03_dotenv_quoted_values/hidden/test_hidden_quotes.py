import os
import tempfile
import unittest

import envfile
from envfile import EnvSyntaxError, parse


class HiddenQuotes(unittest.TestCase):
    def test_reported_file(self):
        text = ('DB_URL=postgres://app:secret@db/app?sslmode=require\n'
                'GREETING="hello # not a comment"   # shown on the home page\n')
        self.assertEqual(parse(text), {"DB_URL": "postgres://app:secret@db/app?sslmode=require",
                                       "GREETING": "hello # not a comment"})

    def test_load_file(self):
        fd, path = tempfile.mkstemp(suffix=".env")
        os.close(fd)
        try:
            with open(path, "w") as fh:
                fh.write('export QS=a=1&b=2   # query\nPW="p@ss #word=x"\n')
            self.assertEqual(envfile.load(path), {"QS": "a=1&b=2", "PW": "p@ss #word=x"})
        finally:
            os.remove(path)

    def test_equals_in_values(self):
        self.assertEqual(parse("A=x=y=z"), {"A": "x=y=z"})
        self.assertEqual(parse("B = k=v  # c"), {"B": "k=v"})
        self.assertEqual(parse("C='=='"), {"C": "=="})
        self.assertEqual(parse("D=\"a=b\""), {"D": "a=b"})

    def test_hash_inside_single_quotes(self):
        self.assertEqual(parse("PATTERN='a # b'  # comment"), {"PATTERN": "a # b"})
        self.assertEqual(parse("RAW='${HOME} # x'"), {"RAW": "${HOME} # x"})

    def test_hash_inside_double_quotes_with_escapes(self):
        self.assertEqual(parse('MSG="say \\"hi\\" # now"   # trailing'), {"MSG": 'say "hi" # now'})
        self.assertEqual(parse('ML="one # 1\\ntwo"'), {"ML": "one # 1\ntwo"})

    def test_interpolation_with_hash(self):
        got = parse('BASE=/srv\nDATA="${BASE}/data # x"\nUSERDIR="${HOME} #h"\n', {"HOME": "/home/u"})
        self.assertEqual(got["DATA"], "/srv/data # x")
        self.assertEqual(got["USERDIR"], "/home/u #h")

    def test_unquoted_still_strips_comments(self):
        got = parse("PORT=5432 # db port\nURL=/page#top\nSPACED = some value  # c\nTAB=x\t# c\n")
        self.assertEqual(got, {"PORT": "5432", "URL": "/page#top", "SPACED": "some value", "TAB": "x"})

    def test_errors_still_raised(self):
        for bad in ('BAD="abc', "BAD='abc", "NOEQUALS", "9X=1"):
            with self.assertRaises(EnvSyntaxError):
                parse(bad)
        with self.assertRaises(EnvSyntaxError) as cm:
            parse('A=1\n\n# c\nQ="never closed # oops\n')
        self.assertEqual(cm.exception.lineno, 4)


if __name__ == "__main__":
    unittest.main()
