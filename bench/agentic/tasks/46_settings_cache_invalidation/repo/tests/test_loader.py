import json
import os
import tempfile
import unittest

from cfgstore import dump_json, load_json


class LoaderTests(unittest.TestCase):
    def test_roundtrip(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "s.json")
        with open(p, "w") as f:
            json.dump({"db": {"port": 1}}, f)
        s = load_json(p)
        s.set("db.host", "h")
        dump_json(s, p)
        with open(p) as f:
            self.assertEqual(json.load(f), {"db": {"host": "h", "port": 1}})

    def test_top_level_must_be_object(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "s.json")
        with open(p, "w") as f:
            f.write("[1, 2]")
        with self.assertRaises(ValueError):
            load_json(p)


if __name__ == "__main__":
    unittest.main()
