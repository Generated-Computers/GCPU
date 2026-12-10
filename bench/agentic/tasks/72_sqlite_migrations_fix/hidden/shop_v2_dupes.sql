-- version 2 snapshot whose emails collide once normalised: migration 3 must fail and roll back
PRAGMA user_version = 2;
PRAGMA foreign_keys=OFF;
BEGIN TRANSACTION;
CREATE TABLE customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT
        , phone TEXT);
INSERT INTO customers VALUES(1,'Bob Marley','Bob@X.com ','555-0001');
INSERT INTO customers VALUES(2,'Alice Liddell',NULL,NULL);
INSERT INTO customers VALUES(3,'Bobby Tables','bob@x.com','555-0003');
CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
            total_cents INTEGER NOT NULL,
            placed_at TEXT NOT NULL
        );
INSERT INTO orders VALUES(1,1,100,'2026-04-01T10:00:00');
INSERT INTO orders VALUES(2,3,-100,'2026-04-02T10:00:00');
INSERT INTO orders VALUES(3,2,300,'2026-04-03T10:00:00');
CREATE INDEX idx_customers_phone ON customers(phone);
CREATE INDEX idx_orders_customer ON orders(customer_id);
COMMIT;
