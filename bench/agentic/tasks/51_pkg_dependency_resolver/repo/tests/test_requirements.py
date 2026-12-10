import unittest

from pkgres import Constraint, RequirementError, parse_requirement


class RequirementTests(unittest.TestCase):
    def test_parse(self):
        r = parse_requirement(" http>=1.5,<3 ")
        self.assertEqual((r.name, str(r.constraint), r.text), ("http", ">=1.5,<3", "http>=1.5,<3"))
        r = parse_requirement("log")
        self.assertEqual((r.name, str(r.constraint)), ("log", ""))

    def test_allows(self):
        c = parse_requirement("http>=1.5,<3").constraint
        self.assertTrue(c.allows("1.5"))
        self.assertTrue(c.allows("2.9.9"))
        self.assertFalse(c.allows("3.0.0"))
        self.assertFalse(c.allows("1.4"))
        self.assertTrue(Constraint.parse("!=1.0").allows("1.0.1"))
        self.assertFalse(Constraint.parse("!=1.0").allows("1.0.0"))
        self.assertTrue(Constraint().allows("7"))

    def test_bad(self):
        for bad in ["", "Web", "web>=", "web>>1", "web 1.0", "web>=1,", "1web"]:
            with self.assertRaises(RequirementError, msg=bad):
                parse_requirement(bad)


if __name__ == "__main__":
    unittest.main()
