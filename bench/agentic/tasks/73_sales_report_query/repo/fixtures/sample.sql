-- small sample of the shop database (Dec 2025 - Feb 2026)
INSERT INTO customers (id, name, region) VALUES
    (1, 'Acme Corp', 'north'),
    (2, 'Birch & Co', 'south'),
    (3, 'Cobalt Ltd', 'north'),
    (4, 'Dune Traders', 'east'),
    (5, 'Elm Studio', 'south');

INSERT INTO orders (id, customer_id, placed_at, amount_cents, status) VALUES
    (1, 1, '2026-01-05T09:30:00', 12000, 'paid'),
    (2, 1, '2026-01-19T16:45:00', 4550, 'shipped'),
    (3, 2, '2026-01-31T14:05:00', 8900, 'paid'),
    (4, 3, '2026-01-12T11:00:00', 3000, 'cancelled'),
    (5, 3, '2025-12-30T10:00:00', 7000, 'paid'),
    (6, 4, '2026-01-20T08:15:00', 2500, 'paid'),
    (7, 4, '2026-02-01T00:00:00', 9900, 'paid'),
    (8, 2, '2026-01-08T13:20:00', 3100, 'shipped'),
    (9, 5, '2026-02-14T12:00:00', 1500, 'paid');
