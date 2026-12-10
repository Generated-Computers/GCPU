"""Validation rules for payment records (one JSON object per line in data/records.jsonl).

    from validate import validate
    problems = validate(record)      # [] when the record is valid

CLI (single record):  python3 validate.py '{"id": 1, ...}'
"""
import datetime
import json
import re
import sys

CURRENCIES = {"EUR": 2, "USD": 2, "GBP": 2, "JPY": 0}          # allowed currencies -> decimal places
MAX_AMOUNT = {"EUR": 10000, "USD": 12000, "GBP": 9000, "JPY": 1500000}
EMAIL = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$")
SKU = re.compile(r"^[A-Z]{2}-\d{4}$")
FIRST_DAY, LAST_DAY = datetime.date(2023, 1, 1), datetime.date(2024, 12, 31)


def luhn_ok(digits):
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def check_amount(amount, currency):
    if not isinstance(amount, str) or not re.match(r"^\d+(\.\d+)?$", amount):
        return "amount must be a decimal string"
    places = len(amount.split(".")[1]) if "." in amount else 0
    if currency in CURRENCIES and places != CURRENCIES[currency]:
        return "amount must have %d decimal places for %s" % (CURRENCIES[currency], currency)
    value = float(amount)
    if value <= 0:
        return "amount must be positive"
    if currency in MAX_AMOUNT and value > MAX_AMOUNT[currency]:
        return "amount above the %s limit" % currency
    return None


def check_sku(sku):
    if not isinstance(sku, str) or not SKU.match(sku):
        return "bad sku format"
    if sum(int(c) for c in sku[3:]) % 9 == 0:       # digit sum divisible by 9 is reserved for internal items
        return "reserved sku"
    return None


def validate(rec):
    problems = []
    if not isinstance(rec.get("id"), int) or isinstance(rec.get("id"), bool) or rec["id"] <= 0:
        problems.append("id must be a positive integer")
    acct = rec.get("account")
    if not isinstance(acct, str) or not acct.isdigit() or not 12 <= len(acct) <= 19:
        problems.append("account must be 12-19 digits")
    elif not luhn_ok(acct):
        problems.append("account checksum failed")
    cur = rec.get("currency")
    if cur not in CURRENCIES:
        problems.append("unknown currency")
    p = check_amount(rec.get("amount"), cur)
    if p:
        problems.append(p)
    try:
        day = datetime.datetime.strptime(rec.get("date") or "", "%Y-%m-%d").date()
        if not FIRST_DAY <= day <= LAST_DAY:
            problems.append("date out of range")
    except ValueError:
        problems.append("invalid date")
    if not isinstance(rec.get("email"), str) or not EMAIL.match(rec["email"]):
        problems.append("invalid email")
    p = check_sku(rec.get("sku"))
    if p:
        problems.append(p)
    return problems


if __name__ == "__main__":
    r = validate(json.loads(sys.argv[1]))
    print("OK" if not r else "; ".join(r))
    sys.exit(1 if r else 0)
