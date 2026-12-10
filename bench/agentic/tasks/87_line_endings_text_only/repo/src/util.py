def total(lines):
    s = 0.0
    for qty, price in lines:
        s += qty * price
    return round(s, 2)
