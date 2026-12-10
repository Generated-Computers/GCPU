import unittest

from bugbox.models import Issue


class IssueTest(unittest.TestCase):
    def test_round_trip(self):
        issue = Issue(7, "Title", "closed", "ann", ["a", "b"])
        self.assertEqual(Issue.from_dict(issue.to_dict()), issue)

    def test_old_record_defaults(self):
        issue = Issue.from_dict({"id": "3", "title": "Old"})
        self.assertEqual(issue, Issue(3, "Old", "open", None, []))
        self.assertEqual(issue.priority, "normal")

    def test_priority_round_trip(self):
        issue = Issue(1, "t", priority="urgent")
        self.assertEqual(issue.to_dict()["priority"], "urgent")
        self.assertEqual(Issue.from_dict(issue.to_dict()), issue)

    def test_null_labels(self):
        self.assertEqual(Issue.from_dict({"id": 1, "title": "t", "labels": None}).labels, [])


if __name__ == "__main__":
    unittest.main()
