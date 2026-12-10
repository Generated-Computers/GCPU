import unittest

from shipcalc import parse_parcel, quote


class TestQuote(unittest.TestCase):
    def test_domestic(self):
        q = quote(parse_parcel("1.2kg 30x20x10cm"), "DE", "10115")
        self.assertEqual(q.lines, [("base (zone 1, 1200 g)", 590), ("fuel 8.5%", 50)])
        self.assertEqual(q.total, 640)

    def test_render(self):
        q = quote(parse_parcel("800g 20x15x5cm"), "AT", "6691", monthly_parcels=120)
        self.assertEqual(q.render(), "\n".join([
            "base (zone 3, 800 g)            11.90",
            "remote area                      3.50",
            "fuel 8.5%                        1.31",
            "volume discount 5%              -0.84",
            "total                           15.87",
        ]))

    def test_island_oversize(self):
        q = quote(parse_parcel("4kg 40x130x30cm"), "GB", "ZE1 0AA", monthly_parcels=600)
        self.assertEqual(q.lines, [("base (zone 5, 31200 g)", 6490), ("oversize", 1500), ("remote area", 350),
                                   ("fuel 8.5%", 709), ("volume discount 10%", -905)])
        self.assertEqual(q.total, 8144)

    def test_heavy(self):
        q = quote(parse_parcel("40kg 60x40x40cm"), "DE", "25999", monthly_parcels=1000)
        self.assertEqual(q.total, 6345)


if __name__ == "__main__":
    unittest.main()
