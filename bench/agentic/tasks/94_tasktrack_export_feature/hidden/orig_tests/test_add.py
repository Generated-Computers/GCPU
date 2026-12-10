from helpers import StoreCase


class AddTests(StoreCase):
    def test_add_assigns_next_id(self):
        rc, out = self.run_cli("add", "Buy milk")
        self.assertEqual(rc, 0)
        self.assertEqual(out, "added task 5\n")
        data = self.stored()
        self.assertEqual(data["next_id"], 6)
        self.assertEqual(data["tasks"][-1], {"id": 5, "title": "Buy milk", "status": "open", "due": None,
                                             "tags": []})

    def test_due_and_tags(self):
        self.run_cli("add", "Ship it", "--due", "2024-05-01", "--tag", "release", "--tag", "q2")
        t = self.stored()["tasks"][-1]
        self.assertEqual(t["due"], "2024-05-01")
        self.assertEqual(t["tags"], ["release", "q2"])

    def test_bad_due_is_a_usage_error(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_cli("add", "x", "--due", "tomorrow")
        self.assertEqual(cm.exception.code, 2)

    def test_empty_title(self):
        rc, out = self.run_cli("add", "   ")
        self.assertEqual(rc, 1)
        self.assertEqual(len(self.stored()["tasks"]), 4)
