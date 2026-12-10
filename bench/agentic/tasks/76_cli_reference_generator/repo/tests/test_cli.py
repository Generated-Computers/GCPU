import unittest

from devtool.cli import build_parser


class CliTest(unittest.TestCase):
    def test_build_defaults(self):
        args = build_parser().parse_args(["build"])
        self.assertEqual((args.out_dir, args.jobs, args.drafts, args.minify), ("public", 4, False, "html"))

    def test_serve_port(self):
        self.assertEqual(build_parser().parse_args(["serve", "-p", "9000"]).port, 9000)

    def test_lint_no_color(self):
        args = build_parser().parse_args(["lint", "content", "--no-color"])
        self.assertEqual((args.path, args.color), ("content", False))

    def test_subcommand_order(self):
        sub = [a for a in build_parser()._actions if a.dest == "command"][0]
        self.assertEqual(list(sub.choices), ["init", "build", "serve", "lint", "clean"])


if __name__ == "__main__":
    unittest.main()
