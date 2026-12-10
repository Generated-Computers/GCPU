import csv
import itertools
import os
import unittest
from decimal import Decimal

from shipcalc import (Parcel, base_rate, parse_parcel, quote, surcharge_lines, to_grams, volume_discount_pct,
                      zone_for)
from shipcalc.surcharges import is_oversize

HERE = os.path.dirname(os.path.abspath(__file__))


class HiddenUnits(unittest.TestCase):
    def test_exact_rounding(self):
        cases = [("1.005", "kg", 1005), ("2.5", "g", 3), ("12.5", "g", 13), ("0.5", "g", 1), ("0.49", "g", 0),
                 (Decimal("0.0005"), "kg", 1), (0.1, "kg", 100), ("2", "oz", 57), ("3.5", "lb", 1588),
                 ("2.205", "kg", 2205), ("4.35", "kg", 4350), ("0.0125", "kg", 13), (0.0125, "kg", 13),
                 ("10", "lb", 4536), ("1.1", "oz", 31)]
        for value, unit, grams in cases:
            got = to_grams(value, unit)
            self.assertEqual(got, grams, (value, unit))
            self.assertIsInstance(got, int)

    def test_halves_up_everywhere(self):
        for n in range(0, 300, 7):
            self.assertEqual(to_grams("%d.5" % n, "g"), n + 1, n)
            self.assertEqual(to_grams("%d.4" % n, "g"), n, n)

    def test_parse_rounding(self):
        self.assertEqual(parse_parcel("1.005kg 10x10x10cm").weight_g, 1005)
        self.assertEqual(parse_parcel("2oz 1x1x1in").weight_g, 57)


class HiddenParcel(unittest.TestCase):
    def test_orientation_does_not_matter(self):
        for dims, length, girth, over in [((30, 110, 60), 110, 180, False), ((125, 20, 10), 125, 60, True),
                                          ((90, 90, 30), 90, 240, True), ((80, 40, 60), 80, 200, False),
                                          ((10, 10, 10), 10, 40, False)]:
            for perm in itertools.permutations(dims):
                p = Parcel(1000, perm)
                self.assertEqual((p.length, p.girth, is_oversize(p)), (length, girth, over), perm)

    def test_parsed_orientation(self):
        p = parse_parcel("2kg 20x15x121cm")
        self.assertEqual((p.length, p.girth), (121, 70))
        self.assertTrue(is_oversize(p))


class HiddenZones(unittest.TestCase):
    def test_longest_prefix(self):
        cases = [("DE", "25999", 3), ("DE", "25 999", 3), ("de", "25980", 2), ("DE", "25900", 2),
                 ("DE", "27498", 3), ("DE", "27499", 1), ("AT", "6691", 3), ("at", "6020", 2), ("GB", "ze1 0aa", 5),
                 ("GB", "ZE2 9XX", 5), ("GB", "HS1 2AB", 5), ("GB", "EH1 1AA", 4), ("NL", "1011 AB", 1),
                 ("FR", "20000", 3), ("FR", "75001", 2), ("CH", "8001", 4), (" us ", "10001", 6)]
        for cc, pc, zone in cases:
            self.assertEqual(zone_for(cc, pc), zone, (cc, pc))

    def test_unknown_country(self):
        with self.assertRaisesRegex(ValueError, "no zone for country 'XX'"):
            zone_for("xx", "1")


class HiddenRates(unittest.TestCase):
    def table(self):
        t = {}
        with open(os.path.join(HERE, "rates.orig.csv"), newline="") as f:
            for r in csv.DictReader(f):
                t.setdefault(int(r["zone"]), []).append((int(r["max_g"]), int(r["cents"])))
        return t

    def test_every_bracket_bound(self):
        for zone, rows in self.table().items():
            prev = 0
            for i, (max_g, cents) in enumerate(rows):
                self.assertEqual(base_rate(zone, max_g), cents, (zone, max_g))
                self.assertEqual(base_rate(zone, prev + 1), cents, (zone, prev + 1))
                if i + 1 < len(rows):
                    self.assertEqual(base_rate(zone, max_g + 1), rows[i + 1][1], (zone, max_g + 1))
                prev = max_g

    def test_started_blocks(self):
        extra = {1: 50, 2: 90, 3: 120, 4: 150, 5: 180, 6: 250}
        for zone, rows in self.table().items():
            top_max, top = rows[-1]
            self.assertEqual(base_rate(zone, top_max + 1), top + extra[zone])
            self.assertEqual(base_rate(zone, top_max + 500), top + extra[zone])
            self.assertEqual(base_rate(zone, top_max + 501), top + 2 * extra[zone])
            self.assertEqual(base_rate(zone, top_max + 2000), top + 4 * extra[zone])

    def test_small(self):
        self.assertEqual(base_rate(3, 1), 1190)
        self.assertEqual(base_rate(6, 500), 1990)
        self.assertEqual(base_rate(6, 501), 2490)


class HiddenSurcharges(unittest.TestCase):
    def test_repeated_calls_independent(self):
        p = Parcel(4000, (130, 40, 30))
        first = surcharge_lines(p, 3, 4490)
        for _ in range(3):
            self.assertEqual(surcharge_lines(p, 3, 4490), first)
        self.assertEqual(first, [("oversize", 1500), ("remote area", 350), ("fuel 8.5%", 539)])
        self.assertEqual(surcharge_lines(Parcel(500, (10, 10, 10)), 1, 490), [("fuel 8.5%", 42)])

    def test_explicit_lists(self):
        a, b = [], [("x", 1)]
        surcharge_lines(Parcel(500, (10, 10, 10)), 1, 490, a)
        surcharge_lines(Parcel(500, (10, 10, 10)), 5, 490, b)
        self.assertEqual(a, [("fuel 8.5%", 42)])
        self.assertEqual(b, [("x", 1), ("remote area", 350), ("fuel 8.5%", 71)])

    def test_quotes_repeatable(self):
        p = parse_parcel("1.2kg 30x20x10cm")
        totals = [quote(p, "DE", "10115").total for _ in range(4)]
        self.assertEqual(totals, [640] * 4)
        q1 = quote(parse_parcel("3kg 50x40x30cm"), "FR", "20090", monthly_parcels=99)
        q2 = quote(parse_parcel("3kg 50x40x30cm"), "FR", "20090", monthly_parcels=99)
        self.assertEqual(q1.lines, q2.lines)
        self.assertEqual(q1.lines, [("base (zone 3, 12000 g)", 4490), ("remote area", 350), ("fuel 8.5%", 411)])


class HiddenDiscounts(unittest.TestCase):
    def test_thresholds(self):
        for n, pct in [(0, 0), (99, 0), (100, 5), (101, 5), (499, 5), (500, 10), (999, 10), (1000, 15),
                       (10 ** 6, 15)]:
            self.assertEqual(volume_discount_pct(n), pct, n)

    def test_quote_discounts(self):
        p = parse_parcel("800g 20x15x5cm")
        self.assertEqual(quote(p, "DE", "10115", monthly_parcels=500).lines[-1], ("volume discount 10%", -53))
        self.assertEqual(quote(p, "DE", "10115", monthly_parcels=1000).lines[-1], ("volume discount 15%", -80))


if __name__ == "__main__":
    unittest.main()
