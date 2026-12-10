-- Snapshot of the production shop database at schema version 1.
PRAGMA user_version = 1;
PRAGMA foreign_keys=OFF;
BEGIN TRANSACTION;
CREATE TABLE customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT
        );
INSERT INTO customers VALUES(1,'Ada Lovelace','Ada@Example.com');
INSERT INTO customers VALUES(2,'Alan Turing',NULL);
INSERT INTO customers VALUES(3,'Grace Hopper','  grace@navy.mil ');
INSERT INTO customers VALUES(5,'Edsger Dijkstra','');
INSERT INTO customers VALUES(8,'Barbara Liskov','barbara@mit.edu');
CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
            total_cents INTEGER NOT NULL,
            placed_at TEXT NOT NULL
        );
INSERT INTO orders VALUES(1,1,1999,'2026-01-03T10:00:00');
INSERT INTO orders VALUES(2,1,-500,'2026-01-04T09:30:00');
INSERT INTO orders VALUES(3,3,12000,'2026-01-10T17:45:12');
INSERT INTO orders VALUES(4,5,250,'2026-02-01T00:00:00');
INSERT INTO orders VALUES(6,8,4999,'2026-02-14T12:00:00');
INSERT INTO orders VALUES(7,2,100,'2026-02-20T08:15:00');
COMMIT;
