-- Snapshot of the production shop database at schema version 2.
PRAGMA user_version = 2;
PRAGMA foreign_keys=OFF;
BEGIN TRANSACTION;
CREATE TABLE customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT
        , phone TEXT);
INSERT INTO customers VALUES(1,'Ada Lovelace','ada@example.com','+44 20 7946 0001');
INSERT INTO customers VALUES(2,'Alan Turing',NULL,NULL);
INSERT INTO customers VALUES(4,'Katherine Johnson','KJ@nasa.gov','+1 757 555 0104');
INSERT INTO customers VALUES(6,'Donald Knuth','  knuth@cs.stanford.edu','+1 650 555 0106');
INSERT INTO customers VALUES(7,'Frances Allen','   ',NULL);
INSERT INTO customers VALUES(9,'Ken Thompson','ken@bell-labs.com','+1 908 555 0109');
INSERT INTO customers VALUES(12,'Radia Perlman','radia@example.org','+1 978 555 0112');
CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
            total_cents INTEGER NOT NULL,
            placed_at TEXT NOT NULL
        );
INSERT INTO orders VALUES(1,1,1999,'2026-03-01T10:00:00');
INSERT INTO orders VALUES(2,4,35000,'2026-03-02T11:11:11');
INSERT INTO orders VALUES(3,4,-35000,'2026-03-05T09:00:00');
INSERT INTO orders VALUES(4,6,4200,'2026-03-06T14:30:00');
INSERT INTO orders VALUES(5,7,780,'2026-03-07T16:00:00');
INSERT INTO orders VALUES(8,9,15000,'2026-03-09T08:00:00');
INSERT INTO orders VALUES(9,12,99,'2026-03-10T23:59:59');
INSERT INTO orders VALUES(10,2,1234,'2026-03-11T07:07:07');
INSERT INTO orders VALUES(11,12,-99,'2026-03-12T10:00:00');
CREATE INDEX idx_customers_phone ON customers(phone);
CREATE INDEX idx_orders_customer ON orders(customer_id);
COMMIT;
