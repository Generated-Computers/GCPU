import unittest

from shipcalc import Parcel, pct_of, surcharge_lines, volume_discount_pct, fmt


class TestMoney(unittest.TestCase):
    def test_pct_of(self):
        self.assertEqual(pct_of(590, "8.5"), 50)
        self.assertEqual(pct_of(1050, 5), 53)
        self.assertEqual(pct_of(0, 10), 0)

    def test_fmt(self):
        self.assertEqual([fmt(c) for c in (1234, -5, 0, -905)], ["12.34", "-0.05", "0.00", "-9.05"])


class TestSurcharges(unittest.TestCase):
    def test_fuel_only(self):
        self.assertEqual(surcharge_lines(Parcel(1000, (30, 20, 10)), 1, 590), [("fuel 8.5%", 50)])

    def test_remote_and_oversize(self):
        lines = surcharge_lines(Parcel(4000, (40, 130, 30)), 5, 6490)
        self.assertEqual(lines, [("oversize", 1500), ("remote area", 350), ("fuel 8.5%", 709)])

    def test_explicit_list(self):
        mine = [("base", 490)]
        out = surcharge_lines(Parcel(1000, (30, 20, 10)), 1, 490, mine)
        self.assertIs(out, mine)
        self.assertEqual(mine, [("base", 490), ("fuel 8.5%", 42)])


class TestDiscounts(unittest.TestCase):
    def test_tiers(self):
        self.assertEqual(volume_discount_pct(0), 0)
        self.assertEqual(volume_discount_pct(120), 5)
        self.assertEqual(volume_discount_pct(600), 10)
        self.assertEqual(volume_discount_pct(2500), 15)


if __name__ == "__main__":
    unittest.main()
