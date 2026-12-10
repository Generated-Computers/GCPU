PRICES = {"apple": 0.5, "pear": 0.65}


def price_for(item):
    return PRICES.get(item, 1.0)
