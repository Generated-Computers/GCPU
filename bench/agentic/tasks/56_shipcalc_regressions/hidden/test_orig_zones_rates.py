import unittest

from shipcalc import base_rate, zone_for


class TestZones(unittest.TestCase):
    def test_country_default(self):
        self.assertEqual(zone_for("DE", "10115"), 1)
        self.assertEqual(zone_for("fr", "75001"), 2)
        self.assertEqual(zone_for("GB", "SW1A 1AA"), 4)
        self.assertEqual(zone_for("US", "10001"), 6)

    def test_prefix(self):
        self.assertEqual(zone_for("DE", "27498"), 3)
        self.assertEqual(zone_for("de", "259 80"), 2)
        self.assertEqual(zone_for("FR", "20000"), 3)

    def test_unknown_country(self):
        with self.assertRaises(ValueError):
            zone_for("XX", "123")


class TestRates(unittest.TestCase):
    def test_inside_brackets(self):
        self.assertEqual(base_rate(1, 500), 490)
        self.assertEqual(base_rate(1, 1500), 590)
        self.assertEqual(base_rate(2, 7000), 2190)
        self.assertEqual(base_rate(6, 300), 1990)

    def test_bracket_bounds_inclusive(self):
        self.assertEqual(base_rate(1, 1000), 490)
        self.assertEqual(base_rate(1, 1001), 590)
        self.assertEqual(base_rate(2, 31500), 3290)

    def test_above_top_bracket(self):
        self.assertEqual(base_rate(1, 32000), 1690 + 50)
        self.assertEqual(base_rate(1, 32001), 1690 + 2 * 50)
        self.assertEqual(base_rate(6, 21000), 8990 + 2 * 250)


if __name__ == "__main__":
    unittest.main()
