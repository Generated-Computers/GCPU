import contextlib
import io
import os
import tempfile
import unittest

from confini import ConfigError, load
from confini.cli import main


class HiddenInclude(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, rel, text):
        p = os.path.join(self.d, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)
        return p

    def err(self, path):
        with self.assertRaises(ConfigError) as cm:
            load(path)
        return str(cm.exception)

    def test_basic_merge_and_section_restore(self):
        main_ini = self.write("main.ini", '[server]\nhost = example.org\nport = 80\n@include "extra.ini"\n'
                                          'timeout = 30\n[db]\nname = main\n')
        self.write("extra.ini", "[server]\nport = 8080\ndebug = yes\n[cache]\nsize = 64\n")
        self.assertEqual(load(main_ini), {"server": {"host": "example.org", "port": 8080, "debug": True,
                                                     "timeout": 30},
                                          "db": {"name": "main"}, "cache": {"size": 64}})

    def test_later_definitions_win(self):
        main_ini = self.write("main.ini", "@include base.ini\n[server]\nport = 9\n[x]\na = 1\n@include base.ini\n")
        self.write("base.ini", "[server]\nport = 1\nhost = h\n[x]\na = 2\n")
        self.assertEqual(load(main_ini), {"server": {"port": 1, "host": "h"}, "x": {"a": 2}})
        main2 = self.write("main2.ini", "[x]\na = 5\n@include base.ini\na = 6\n")
        self.assertEqual(load(main2)["x"], {"a": 6})

    def test_relative_to_including_file(self):
        main_ini = self.write("app/main.ini", "[app]\nname = demo\n@include conf.d/db.ini\nlevel = 3\n")
        self.write("app/conf.d/db.ini", '@include "../common.ini"\n[db]\nuser = u\n')
        self.write("app/common.ini", "[common]\nregion = eu\n")
        self.write("common.ini", "[common]\nregion = WRONG\n")
        cwd = os.getcwd()
        self.assertNotEqual(os.path.realpath(cwd), os.path.realpath(os.path.join(self.d, "app")))
        self.assertEqual(load(main_ini), {"app": {"name": "demo", "level": 3}, "db": {"user": "u"},
                                          "common": {"region": "eu"}})

    def test_relative_load_path(self):
        self.write("rel/main.ini", "@include sub/x.ini\n")
        self.write("rel/sub/x.ini", "[x]\nv = 1\n")
        cwd = os.getcwd()
        os.chdir(self.d)
        try:
            self.assertEqual(load("rel/main.ini"), {"x": {"v": 1}})
        finally:
            os.chdir(cwd)

    def test_absolute_path(self):
        other = self.write("elsewhere/abs.ini", "[abs]\nok = true\n")
        main_ini = self.write("main.ini", '[m]\nk = 1\n@include "%s"\n' % other)
        self.assertEqual(load(main_ini), {"m": {"k": 1}, "abs": {"ok": True}})

    def test_diamond_is_not_a_cycle(self):
        main_ini = self.write("main.ini", "@include a.ini\n@include b.ini\n[main]\nx = 1\n")
        self.write("a.ini", "@include shared.ini\n[a]\nv = 1\n")
        self.write("b.ini", "[b]\nv = 2\n@include shared.ini\n")
        self.write("shared.ini", "[shared]\ncount = 7\n")
        self.assertEqual(load(main_ini), {"a": {"v": 1}, "b": {"v": 2}, "shared": {"count": 7}, "main": {"x": 1}})

    def test_cycle(self):
        main_ini = self.write("main.ini", "[m]\nx = 1\n@include a.ini\n")
        self.write("a.ini", "@include b.ini\n")
        self.write("b.ini", "[b]\ny = 2\n@include a.ini\n")
        self.assertEqual(self.err(main_ini), "include cycle: main.ini -> a.ini -> b.ini -> a.ini")

    def test_self_cycle(self):
        p = self.write("self.ini", '[s]\nx = 1\n@include "self.ini"\n')
        self.assertEqual(self.err(p), "include cycle: self.ini -> self.ini")

    def test_cycle_back_to_top(self):
        main_ini = self.write("top.ini", "@include sub/mid.ini\n")
        self.write("sub/mid.ini", "@include ../top.ini\n")
        self.assertEqual(self.err(main_ini), "include cycle: top.ini -> mid.ini -> top.ini")

    def test_missing(self):
        main_ini = self.write("main.ini", '[a]\nx = 1\n@include "nope.ini"\n')
        self.assertEqual(self.err(main_ini), main_ini + ":3: cannot include 'nope.ini': file not found")

    def test_missing_nested(self):
        main_ini = self.write("main.ini", "@include inc/inc.ini\n")
        self.write("inc/inc.ini", "\n@include gone.ini\n")
        msg = self.err(main_ini)
        self.assertTrue(msg.endswith("inc.ini:2: cannot include 'gone.ini': file not found"), msg)

    def test_error_in_included_file(self):
        main_ini = self.write("main.ini", "[a]\nx = 1\n@include extra.ini\n")
        self.write("extra.ini", "[e]\n???\n")
        msg = self.err(main_ini)
        self.assertTrue(msg.endswith("extra.ini:2: expected 'key = value'"), msg)

    def test_included_file_starts_without_section(self):
        main_ini = self.write("main.ini", "[a]\nx = 1\n@include inc.ini\n")
        self.write("inc.ini", "y = 2\n")
        msg = self.err(main_ini)
        self.assertTrue(msg.endswith("inc.ini:1: key outside of a section"), msg)

    def test_cli(self):
        main_ini = self.write("main.ini", "[server]\nport = 80\n@include extra.ini\n")
        self.write("extra.ini", "[server]\nport = 8080\n")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main([main_ini, "--get", "server.port"]), 0)
        self.assertEqual(out.getvalue(), "8080\n")


if __name__ == "__main__":
    unittest.main()
