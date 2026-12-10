from helpers import StoreCase


class ListTests(StoreCase):
    def test_default_lists_open_tasks_in_id_order(self):
        rc, out = self.run_cli("list")
        self.assertEqual(rc, 0)
        self.assertEqual(out.splitlines(), [
            "[ ]   2  Update dependencies #chore",
            "[ ]   3  Write release notes (due 2024-03-01) #docs",
            "[ ]   4  Plan Q2, budget (due 2024-02-01)",
        ])

    def test_status_all(self):
        rc, out = self.run_cli("list", "--status", "all")
        self.assertEqual(out.splitlines()[0], "[x]   1  Fix login bug #bug #auth")
        self.assertEqual(len(out.splitlines()), 4)

    def test_tag_filter(self):
        rc, out = self.run_cli("list", "--status", "all", "--tag", "bug")
        self.assertEqual(out, "[x]   1  Fix login bug #bug #auth\n")

    def test_nothing_matches(self):
        rc, out = self.run_cli("list", "--tag", "nope")
        self.assertEqual(out, "no tasks\n")
