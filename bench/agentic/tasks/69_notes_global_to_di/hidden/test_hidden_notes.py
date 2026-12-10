import contextlib
import importlib
import io
import os
import pkgutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import notes
from notes import cli, config
from notes.db import Database
from notes.export import export_markdown
from notes.repo import NoteRepository

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def all_modules():
    mods = [notes]
    for info in pkgutil.iter_modules(notes.__path__):
        if info.name == "__main__":
            continue
        mods.append(importlib.import_module("notes." + info.name))
    return mods


class ModuleState(unittest.TestCase):
    def test_no_global_connection(self):
        for m in all_modules():
            for name, value in vars(m).items():
                self.assertNotIsInstance(value, sqlite3.Connection, "%s.%s" % (m.__name__, name))
                self.assertNotIsInstance(value, Database, "%s.%s" % (m.__name__, name))
        import notes.db as dbmod
        self.assertFalse(hasattr(dbmod, "get_conn"), "notes.db.get_conn still exists")
        self.assertFalse(hasattr(dbmod, "_conn"), "notes.db._conn still exists")
        self.assertFalse(hasattr(config, "DB_PATH"), "notes.config.DB_PATH still exists")

    def test_default_db_path_is_looked_up_per_call(self):
        old = dict(os.environ)
        try:
            os.environ["NOTES_DB"] = "/tmp/somewhere/else.db"
            self.assertEqual(os.fspath(config.default_db_path()), "/tmp/somewhere/else.db")
            del os.environ["NOTES_DB"]
            os.environ["HOME"] = "/tmp/fakehome"
            self.assertEqual(os.fspath(config.default_db_path()), "/tmp/fakehome/.notes.db")
        finally:
            os.environ.clear()
            os.environ.update(old)


class DatabaseObject(unittest.TestCase):
    def test_memory_and_context_manager(self):
        with Database(":memory:") as db:
            self.assertIsInstance(db, Database)
            self.assertIsInstance(db.conn, sqlite3.Connection)
            self.assertEqual(db.conn.execute("PRAGMA foreign_keys").fetchone()[0], 1)
            conn = db.conn
        with self.assertRaises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")

    def test_close(self):
        db = Database(":memory:")
        db.close()
        with self.assertRaises(sqlite3.ProgrammingError):
            db.conn.execute("SELECT 1")

    def test_tilde_is_expanded(self):
        with tempfile.TemporaryDirectory() as home:
            old = os.environ.get("HOME")
            os.environ["HOME"] = home
            try:
                with Database("~/sub.db") as db:
                    NoteRepository(db).add("x")
            finally:
                os.environ["HOME"] = old
            self.assertTrue(os.path.exists(os.path.join(home, "sub.db")))


class Isolation(unittest.TestCase):
    def test_two_files_in_one_process(self):
        with tempfile.TemporaryDirectory() as d:
            db1, db2 = Database(os.path.join(d, "one.db")), Database(os.path.join(d, "two.db"))
            r1, r2 = NoteRepository(db1), NoteRepository(db2)
            self.assertEqual(r1.add("first in one", tags=["a"]), 1)
            self.assertEqual(r2.add("first in two"), 1)
            self.assertEqual(r2.add("second in two", tags=["a"]), 2)
            self.assertEqual(r1.add("second in one"), 2)
            self.assertEqual([n.title for n in r1.list()], ["first in one", "second in one"])
            self.assertEqual([n.title for n in r2.list()], ["first in two", "second in two"])
            self.assertEqual([n.title for n in r1.list("a")], ["first in one"])
            self.assertEqual([n.title for n in r2.search("TWO")], ["first in two", "second in two"])
            self.assertEqual(r1.search("two"), [])
            self.assertTrue(r2.delete(1))
            self.assertEqual(r1.get(1).title, "first in one")
            self.assertIsNone(r2.get(1))
            self.assertIn("first in one", export_markdown(r1))
            self.assertNotIn("first in one", export_markdown(r2))
            db1.close()
            self.assertEqual(len(r2.list()), 1)
            db2.close()

    def test_two_memory_databases(self):
        a, b = Database(":memory:"), Database(":memory:")
        NoteRepository(a).add("only in a")
        self.assertEqual(NoteRepository(b).list(), [])
        self.assertEqual(len(NoteRepository(a).list()), 1)


class RepositoryBehaviour(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")
        self.repo = NoteRepository(self.db)

    def tearDown(self):
        self.db.close()

    def test_methods(self):
        r = self.repo
        a = r.add("  Alpha ", "body A", ["X", " y ", "x"])
        b = r.add("Beta", tags=("y",))
        c = r.add("Gamma", body="mentions alpha too")
        n = r.get(a)
        self.assertEqual((n.id, n.title, n.body, n.tags), (a, "Alpha", "body A", ["x", "y"]))
        self.assertEqual(r.get(b).body, "")
        self.assertIsNone(r.get(99))
        self.assertEqual([x.id for x in r.list()], [a, b, c])
        self.assertEqual([x.id for x in r.list(tag="Y")], [a, b])
        self.assertEqual([x.id for x in r.search("ALPHA")], [a, c])
        with self.assertRaises(ValueError):
            r.add(" ")
        self.assertTrue(r.delete(a))
        self.assertFalse(r.delete(a))
        self.assertEqual([x.id for x in r.list(tag="x")], [])
        self.assertEqual(export_markdown(r), "# Notes\n\n## Beta\n\nTags: y\n\n## Gamma\n\nmentions alpha too\n")


def run_main(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class CliMain(unittest.TestCase):
    def test_main_returns_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.db")
            self.assertEqual(run_main("--db", p, "add", "Hello", "--tag", "t1"), (0, "added note 1\n", ""))
            self.assertEqual(run_main("--db", p, "show", "5"), (1, "", "note 5 not found\n"))
            self.assertEqual(run_main("--db", p, "rm", "5"), (1, "", "note 5 not found\n"))
            self.assertEqual(run_main("--db", p, "show", "1"), (0, "# Hello\n\ntags: t1\n", ""))
            self.assertEqual(run_main("--db", p, "add", "  ")[0], 2)
            with Database(p) as db:
                self.assertEqual([n.title for n in NoteRepository(db).list()], ["Hello"])


class CliSubprocess(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = os.path.join(self.tmp.name, "home")
        os.mkdir(self.home)
        self.env = {k: v for k, v in os.environ.items() if k != "NOTES_DB"}
        self.env["HOME"] = self.home
        self.env["PYTHONPATH"] = WS

    def tearDown(self):
        self.tmp.cleanup()

    def cli(self, *args, env=None):
        p = subprocess.run([sys.executable, "-m", "notes"] + list(args), cwd=self.tmp.name, env=env or self.env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
        return p.returncode, p.stdout, p.stderr

    def titles(self, path):
        with Database(path) as db:
            return [n.title for n in NoteRepository(db).list()]

    def test_db_option_end_to_end(self):
        p = os.path.join(self.tmp.name, "a.db")
        self.assertEqual(self.cli("--db", p, "add", "Buy milk", "--tag", "home", "--tag", "Errands"),
                         (0, "added note 1\n", ""))
        self.assertEqual(self.cli("--db", p, "add", "Call Bob", "--body", "about the invoice"),
                         (0, "added note 2\n", ""))
        self.assertEqual(self.cli("--db", p, "list"), (0, "  1  Buy milk  [errands, home]\n  2  Call Bob\n", ""))
        self.assertEqual(self.cli("--db", p, "search", "INVOICE"), (0, "  2  Call Bob\n", ""))
        self.assertEqual(self.cli("--db", p, "export"),
                         (0, "# Notes\n\n## Buy milk\n\nTags: errands, home\n\n## Call Bob\n\nabout the invoice\n", ""))
        self.assertEqual(self.cli("--db", p, "rm", "1"), (0, "deleted note 1\n", ""))
        self.assertEqual(self.cli("--db", p, "show", "1"), (1, "", "note 1 not found\n"))
        self.assertFalse(os.path.exists(os.path.join(self.home, ".notes.db")), "--db ignored: ~/.notes.db was used")

    def test_env_var_and_precedence(self):
        p_env = os.path.join(self.tmp.name, "env.db")
        p_opt = os.path.join(self.tmp.name, "opt.db")
        env = dict(self.env, NOTES_DB=p_env)
        self.assertEqual(self.cli("add", "from env", env=env)[0], 0)
        self.assertEqual(self.titles(p_env), ["from env"])
        self.assertEqual(self.cli("--db", p_opt, "add", "from option", env=env)[0], 0)
        self.assertEqual(self.titles(p_opt), ["from option"], "--db must win over $NOTES_DB")
        self.assertEqual(self.titles(p_env), ["from env"], "--db must win over $NOTES_DB")
        self.assertEqual(self.cli("list", env=env), (0, "  1  from env\n", ""))
        self.assertFalse(os.path.exists(os.path.join(self.home, ".notes.db")))

    def test_default_path(self):
        self.assertEqual(self.cli("add", "home note")[0], 0)
        self.assertEqual(self.titles(os.path.join(self.home, ".notes.db")), ["home note"])


if __name__ == "__main__":
    unittest.main()
