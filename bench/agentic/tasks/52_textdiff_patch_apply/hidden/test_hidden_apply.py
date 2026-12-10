import io
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

import textdiff
from textdiff import PatchError, unified_diff
from textdiff.cli import main
from textdiff.patch import apply_patch

WORDS = ["alpha", "beta", "gamma", "delta", "", "  indented", "x = 1", "x = 2", "}", "{", "end"]


def random_text(rng, n):
    lines = [rng.choice(WORDS) + ("" if rng.random() < 0.7 else str(rng.randint(0, 9))) for _ in range(n)]
    text = "\n".join(lines)
    if lines and rng.random() < 0.75:
        text += "\n"
    return text


def mutate(rng, text):
    lines = text.split("\n")
    for _ in range(rng.randint(0, 6)):
        op = rng.randint(0, 2)
        i = rng.randint(0, len(lines))
        if op == 0:
            lines.insert(i, rng.choice(WORDS) + "!")
        elif op == 1 and i < len(lines):
            del lines[i]
        elif i < len(lines):
            lines[i] = lines[i] + "?"
    out = "\n".join(lines)
    r = rng.random()
    if r < 0.15 and out.endswith("\n"):
        out = out[:-1]
    elif r < 0.3 and out and not out.endswith("\n"):
        out += "\n"
    return out


class RoundTrip(unittest.TestCase):
    def test_exported(self):
        self.assertIs(textdiff.apply_patch, apply_patch)

    def test_example_files(self):
        ex = os.path.join(os.getcwd(), "examples")
        def read(name):
            with open(os.path.join(ex, name), encoding="utf-8", newline="") as f:
                return f.read()
        old, new, patch = read("greeting_old.txt"), read("greeting_new.txt"), read("greeting.patch")
        self.assertEqual(apply_patch(old, patch), new)
        self.assertEqual(apply_patch(new, patch, reverse=True), old)

    def test_random_round_trips(self):
        rng = random.Random(1234)
        for case in range(400):
            a = random_text(rng, rng.randint(0, 25))
            b = mutate(rng, a) if rng.random() < 0.85 else random_text(rng, rng.randint(0, 6))
            ctx = rng.choice([0, 1, 2, 3])
            p = unified_diff(a, b, context=ctx)
            self.assertEqual(apply_patch(a, p), b, "case %d ctx %d\n%r\n%r\n%s" % (case, ctx, a, b, p))
            self.assertEqual(apply_patch(b, p, reverse=True), a, "reverse case %d ctx %d\n%s" % (case, ctx, p))

    def test_newline_at_eof(self):
        for a, b in [("x\ny", "x\ny\n"), ("x\ny\n", "x\ny"), ("x\ny", "x\nz"), ("", "only"), ("only", ""),
                     ("a\n", "a\nb"), ("a", "b\na")]:
            p = unified_diff(a, b)
            self.assertEqual(apply_patch(a, p), b, (a, b))
            self.assertEqual(apply_patch(b, p, reverse=True), a, (a, b))

    def test_empty_patch(self):
        self.assertEqual(apply_patch("a\nb\n", ""), "a\nb\n")
        self.assertEqual(apply_patch("a\nb", "--- a\n+++ b\n"), "a\nb")

    def test_headers_optional_and_ignored(self):
        p = "diff --git a/f b/f\nindex 1..2\n--- a/f\n+++ b/f\n@@ -2 +2 @@\n-b\n+B\n"
        self.assertEqual(apply_patch("a\nb\nc\n", p), "a\nB\nc\n")
        self.assertEqual(apply_patch("a\nb\nc\n", "@@ -2 +2 @@\n-b\n+B\n"), "a\nB\nc\n")

    def test_patch_without_final_newline(self):
        self.assertEqual(apply_patch("a\nb\nc\n", "@@ -2 +2 @@\n-b\n+B"), "a\nB\nc\n")


NUMS = "".join("line %d\n" % i for i in range(1, 31))


class Offsets(unittest.TestCase):
    def setUp(self):
        self.new = NUMS.replace("line 5\n", "LINE FIVE\n").replace("line 22\n", "line 22\nadded\n")
        self.patch = unified_diff(NUMS, self.new)

    def test_exact(self):
        self.assertEqual(apply_patch(NUMS, self.patch), self.new)

    def test_shifted_down(self):
        self.assertEqual(apply_patch("top 1\ntop 2\n" + NUMS, self.patch), "top 1\ntop 2\n" + self.new)
        self.assertEqual(apply_patch("t\nt\nt\n" + NUMS, self.patch), "t\nt\nt\n" + self.new)

    def test_shifted_up(self):
        drop = ["line 1\n", "line 12\n", "line 13\n"]
        text, want = NUMS, self.new
        for d in drop:
            text, want = text.replace(d, ""), want.replace(d, "")
        self.assertEqual(apply_patch(text, self.patch), want)

    def test_second_hunk_shifted_only(self):
        text = NUMS.replace("line 12\n", "line 12\nextra\nextra\n")
        want = self.new.replace("line 12\n", "line 12\nextra\nextra\n")
        self.assertEqual(apply_patch(text, self.patch), want)

    def test_too_far(self):
        with self.assertRaises(PatchError) as cm:
            apply_patch("t\nt\nt\nt\n" + NUMS, self.patch)
        self.assertEqual(str(cm.exception), "hunk 1 does not apply")

    def test_second_hunk_fails(self):
        text = NUMS.replace("line 21\n", "line twenty-one\n")
        with self.assertRaises(PatchError) as cm:
            apply_patch(text, self.patch)
        self.assertEqual(str(cm.exception), "hunk 2 does not apply")

    def test_changed_removed_line(self):
        with self.assertRaises(PatchError) as cm:
            apply_patch(NUMS.replace("line 5\n", "line 5 \n"), self.patch)
        self.assertEqual(str(cm.exception), "hunk 1 does not apply")

    def test_newline_status_must_match(self):
        p = unified_diff("a\nb", "a\nB")
        with self.assertRaises(PatchError):
            apply_patch("a\nb\n", p)

    def test_later_shift_preferred(self):
        p = "@@ -3,2 +3,2 @@\n-a\n+A\n b\n"
        self.assertEqual(apply_patch("0\na\nb\na\nb\n", p), "0\na\nb\nA\nb\n")
        p = "@@ -4,1 +4,1 @@\n-a\n+A\n"
        self.assertEqual(apply_patch("a\nx\na\nx\na\nx\na\n", p), "a\nx\na\nx\nA\nx\na\n")

    def test_no_overlap_with_previous_hunk(self):
        p = "@@ -2 +2 @@\n-a\n+A\n@@ -3 +3 @@\n-a\n+B\n"
        # hunk 2 would match at its own position only if hunk 1 had not consumed it; it must go to the next 'a'
        self.assertEqual(apply_patch("x\nx\na\nx\na\n", p), "x\nx\nA\nx\nB\n")
        with self.assertRaises(PatchError) as cm:
            apply_patch("x\na\nx\n", p)
        self.assertEqual(str(cm.exception), "hunk 2 does not apply")

    def test_reverse_fails_on_old_text(self):
        with self.assertRaises(PatchError):
            apply_patch(NUMS, self.patch, reverse=True)


class Malformed(unittest.TestCase):
    def check(self, patch):
        with self.assertRaises(PatchError) as cm:
            apply_patch("a\nb\nc\nd\n", patch)
        self.assertTrue(str(cm.exception).startswith("malformed patch"), str(cm.exception))

    def test_malformed(self):
        self.check("@@ -1,3 +1,3 @@\n a\n-b\n+B\n")             # truncated
        self.check("@@ -1,2 +1,2 @@\n a\n-b\n+B\n c\n")         # more lines than the header says
        self.check("@@ -1,2 +1,2 @@\n a\n*b\n+B\n")              # bad prefix
        self.check("@@ -1,x +1 @@\n-a\n+A\n")                    # bad header
        self.check("@@ -1 +1 @@\n-a\n+A\ngarbage\n")            # trailing junk after a hunk


class Cli(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.file = os.path.join(self.dir, "f.txt")
        self.patch = os.path.join(self.dir, "f.patch")
        with open(self.file, "w") as f:
            f.write(NUMS)
        with open(self.patch, "w") as f:
            f.write(unified_diff(NUMS, NUMS.replace("line 5\n", "five\n").replace("line 25\n", "")))

    def tearDown(self):
        shutil.rmtree(self.dir)

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(list(argv))
        return rc, out.getvalue(), err.getvalue()

    def content(self):
        with open(self.file, newline="") as f:
            return f.read()

    def test_apply_and_reverse(self):
        self.assertEqual(self.run_cli("apply", self.file, self.patch), (0, "%s: applied 2 hunks\n" % self.file, ""))
        self.assertEqual(self.content(), NUMS.replace("line 5\n", "five\n").replace("line 25\n", ""))
        self.assertEqual(self.run_cli("apply", "--reverse", self.file, self.patch),
                         (0, "%s: applied 2 hunks\n" % self.file, ""))
        self.assertEqual(self.content(), NUMS)

    def test_check(self):
        self.assertEqual(self.run_cli("apply", "--check", self.file, self.patch),
                         (0, "%s: 2 hunks apply cleanly\n" % self.file, ""))
        self.assertEqual(self.content(), NUMS)

    def test_failure_leaves_file(self):
        with open(self.file, "w") as f:
            f.write(NUMS.replace("line 24\n", "changed\n"))
        rc, out, err = self.run_cli("apply", self.file, self.patch)
        self.assertEqual((rc, out, err), (2, "", "error: hunk 2 does not apply\n"))
        self.assertEqual(self.content(), NUMS.replace("line 24\n", "changed\n"))

    def test_module(self):
        r = subprocess.run([sys.executable, "-m", "textdiff", "apply", "--check", self.file, self.patch],
                           stdout=subprocess.PIPE, universal_newlines=True)
        self.assertEqual((r.returncode, r.stdout), (0, "%s: 2 hunks apply cleanly\n" % self.file))


if __name__ == "__main__":
    unittest.main()
