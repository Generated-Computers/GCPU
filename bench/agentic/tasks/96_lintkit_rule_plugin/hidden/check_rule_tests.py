"""tests/test_rules.py must have a passing TestLK006 class with at least 3 tests (CONTRIBUTING.md step 6)."""
import io
import sys
import unittest

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/tests")
try:
    import test_rules
except Exception as e:  # noqa: BLE001
    print("FAIL: cannot import tests/test_rules.py: %s" % e)
    sys.exit(1)
cls = getattr(test_rules, "TestLK006", None)
if cls is None:
    print("FAIL: tests/test_rules.py has no TestLK006 class")
    sys.exit(1)
suite = unittest.TestLoader().loadTestsFromTestCase(cls)
res = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
if suite.countTestCases() < 3:
    print("FAIL: TestLK006 has %d tests (bad fixture, good fixture and edge cases expected)" % suite.countTestCases())
    sys.exit(1)
if not res.wasSuccessful():
    print("FAIL: TestLK006 does not pass")
    sys.exit(1)
