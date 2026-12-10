import unittest
from decimal import Decimal

from shipcalc import Parcel, parse_parcel
from shipcalc.surcharges import is_oversize


class TestParcel(unittest.TestCase):
    def test_parse(self):
        p = parse_parcel("1.2kg 30x20x10cm")
        self.assertEqual(p.weight_g, 1200)
        self.assertEqual(p.dims, (30, 20, 10))
        p = parse_parcel("12oz 4x6x2in")
        self.assertEqual(p.weight_g, 340)
        self.assertEqual(p.dims, (Decimal("10.16"), Decimal("15.24"), Decimal("5.08")))
        with self.assertRaises(ValueError):
            parse_parcel("heavy box")

    def test_volumetric(self):
        self.assertEqual(Parcel(1000, (30, 20, 10)).volumetric_g(), 1200)
        self.assertEqual(Parcel(100, (33, 21, 11)).volumetric_g(), 1525)
        self.assertEqual(Parcel(1000, (30, 20, 10)).billable_g(), 1200)
        self.assertEqual(Parcel(5000, (30, 20, 10)).billable_g(), 5000)

    def test_length_and_girth(self):
        p = Parcel(1000, (30, 20, 10))
        self.assertEqual((p.length, p.girth), (30, 60))
        p = Parcel(1000, (40, 130, 30))
        self.assertEqual((p.length, p.girth), (130, 140))

    def test_oversize(self):
        self.assertTrue(is_oversize(Parcel(1000, (40, 130, 30))))
        self.assertTrue(is_oversize(Parcel(1000, (100, 60, 50))))
        self.assertFalse(is_oversize(Parcel(1000, (100, 30, 20))))
        self.assertFalse(is_oversize(Parcel(1000, (20, 100, 30))))


if __name__ == "__main__":
    unittest.main()
