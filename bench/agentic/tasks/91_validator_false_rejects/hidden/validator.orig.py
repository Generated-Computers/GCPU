"""Validate signup rows against SPEC.md.

usage: python3 validator.py data/signups.csv
Prints one line per rejected row ("<id>: <problem>; <problem>") and a summary line.
"""
import csv
import re
import sys

REF_DATE = (2024, 6, 1)
MIN_AGE = 13
CALLING_CODES = {"US": "1", "CA": "1", "GB": "44", "DE": "49", "NL": "31"}

USERNAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.]{2,15}")
LOCAL_RE = re.compile(r"[A-Za-z0-9._%-]{1,64}")
LABEL_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
TLD_RE = re.compile(r"[A-Za-z]{2,}")
DATE_RE = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})")
POSTCODE_RE = {
    "US": re.compile(r"[0-9]{5}(?:-[0-9]{4})?"),
    "CA": re.compile(r"[A-Z][0-9][A-Z] [0-9][A-Z][0-9]"),
    "GB": re.compile(r"[A-Z]{1,2}[0-9][A-Z0-9]? [0-9][A-Z]{2}"),
    "DE": re.compile(r"[0-9]{5}"),
    "NL": re.compile(r"[1-9][0-9]{3} [A-Z]{2}"),
}
NL_BANNED = {"SA", "SD", "SS"}


def is_leap(year):
    return year % 4 == 0 and year % 100 != 0


def days_in_month(year, month):
    if month == 2:
        return 29 if is_leap(year) else 28
    return 30 if month in (4, 6, 9, 11) else 31


def check_username(u):
    if not USERNAME_RE.fullmatch(u):
        return "username: bad format"
    if ".." in u:
        return "username: consecutive dots"
    return None


def check_email(e):
    if e.count("@") != 1:
        return "email: needs exactly one @"
    local, domain = e.split("@")
    if not LOCAL_RE.fullmatch(local) or local[0] == "." or local[-1] == "." or ".." in local:
        return "email: bad local part"
    labels = domain.split(".")
    if len(labels) < 2 or not all(LABEL_RE.fullmatch(l) for l in labels):
        return "email: bad domain"
    if not TLD_RE.fullmatch(labels[-1]):
        return "email: bad TLD"
    return None


def check_birthdate(b):
    m = DATE_RE.fullmatch(b)
    if not m:
        return "birthdate: not YYYY-MM-DD"
    y, mo, d = (int(x) for x in m.groups())
    if not 1 <= mo <= 12 or not 1 <= d <= days_in_month(y, mo):
        return "birthdate: no such date"
    if y < 1900:
        return "birthdate: before 1900"
    cutoff = (REF_DATE[0] - MIN_AGE, REF_DATE[1], REF_DATE[2])
    if (y, mo, d) >= cutoff:
        return "birthdate: younger than %d" % MIN_AGE
    return None


def check_phone(p, country):
    if p == "":
        return None
    for code in sorted(set(CALLING_CODES.values())):
        if p.startswith("+" + code):
            rest = p[1 + len(code):]
            break
    else:
        return "phone: unknown calling code"
    if not re.fullmatch(r"(?: ?[0-9])+", rest):
        return "phone: bad characters"
    if not 6 <= len(rest.replace(" ", "")) <= 12:
        return "phone: wrong number of digits"
    return None


def check_postcode(pc, country):
    rx = POSTCODE_RE.get(country)
    if rx is None:
        return None  # unknown country, reported by check_country
    if not rx.fullmatch(pc):
        return "postcode: bad format for %s" % country
    if country == "NL" and pc[-2:] in NL_BANNED:
        return "postcode: letters %s not allowed" % pc[-2:]
    return None


def check_country(c):
    return None if c in CALLING_CODES else "country: unsupported"


def validate(row):
    """List of problems of one row (a dict with the CSV columns); empty means valid."""
    problems = [
        check_username(row["username"]),
        check_email(row["email"]),
        check_birthdate(row["birthdate"]),
        check_country(row["country"]),
        check_phone(row["phone"], row["country"]),
        check_postcode(row["postcode"], row["country"]),
    ]
    return [p for p in problems if p]


def main(path):
    total = rejected = 0
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total += 1
            problems = validate(row)
            if problems:
                rejected += 1
                print("%s: %s" % (row["id"], "; ".join(problems)))
    print("%d rows, %d rejected" % (total, rejected))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/signups.csv")
