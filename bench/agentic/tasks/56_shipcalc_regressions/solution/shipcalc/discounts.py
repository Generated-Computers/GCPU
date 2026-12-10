"""Volume discounts for business customers."""

# monthly parcel count threshold -> discount percent
VOLUME_TIERS = {100: 5, 500: 10, 1000: 15}


def volume_discount_pct(monthly_parcels):
    """Discount percent for a customer shipping `monthly_parcels` parcels a month: the percentage of the
    highest threshold the count reaches (100+ -> 5, 500+ -> 10, 1000+ -> 15), 0 below 100."""
    for threshold in sorted(VOLUME_TIERS, reverse=True):
        if monthly_parcels >= threshold:
            return VOLUME_TIERS[threshold]
    return 0
