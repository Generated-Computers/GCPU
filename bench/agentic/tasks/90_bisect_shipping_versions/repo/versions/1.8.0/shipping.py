"""Shipping quote calculator, version 1.8.0. The pricing rules are in RULES.md."""
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP

__version__ = "1.8.0"

BASE = {"A": Decimal("4.90"), "B": Decimal("7.50"), "C": Decimal("12.00"), "D": Decimal("21.50")}
PER_HALF_KG = {"A": Decimal("1.20"), "B": Decimal("1.80"), "C": Decimal("2.60"), "D": Decimal("4.10")}
INCLUDED_KG = Decimal("1")
EXPRESS_FACTOR = Decimal("0.5")
INSURANCE_RATE = Decimal("0.015")
INSURANCE_FREE = Decimal("100")
FUEL_RATE = Decimal("0.08")
MAX_WEIGHT_KG = Decimal("30")
CENT = Decimal("0.01")


def _dec(x):
    # str() first so that floats like 2.7 become Decimal("2.7"), not the binary expansion
    return x if isinstance(x, Decimal) else Decimal(str(x))


def _round_steps(value):
    """Round a step count up: a started half-kilo is charged as a full one."""
    return int(value.to_integral_value(rounding=ROUND_CEILING))


def _half_kg_steps(weight):
    """Number of started half-kilos above the included weight."""
    extra = weight - INCLUDED_KG
    if extra <= 0:
        return 0
    return _round_steps(extra / Decimal("0.5"))


def quote(weight_kg, zone, express=False, insured_value=0):
    """Price of one parcel in EUR, rounded to cents (RULES.md)."""
    weight = _dec(weight_kg)
    insured = _dec(insured_value)
    if weight <= 0:
        raise ValueError("weight must be positive")
    if weight > MAX_WEIGHT_KG:
        raise ValueError("parcels over %s kg are not accepted" % MAX_WEIGHT_KG)
    zone = zone.upper()
    if zone not in BASE:
        raise ValueError("unknown zone %r" % (zone,))
    charge = BASE[zone] + PER_HALF_KG[zone] * _half_kg_steps(weight)
    if express:
        charge += charge * EXPRESS_FACTOR
    if insured > INSURANCE_FREE:
        charge += (insured - INSURANCE_FREE) * INSURANCE_RATE
    charge += charge * FUEL_RATE
    return charge.quantize(CENT, rounding=ROUND_HALF_UP)


def quote_breakdown(weight_kg, zone, express=False, insured_value=0):
    """The quote plus the rule inputs it was computed from (for the invoice page)."""
    weight = _dec(weight_kg)
    return {"zone": zone.upper(), "weight_kg": str(weight), "express": bool(express),
            "insured_value": str(_dec(insured_value)),
            "total": str(quote(weight_kg, zone, express=express, insured_value=insured_value))}
