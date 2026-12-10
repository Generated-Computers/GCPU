"""sqlite persistence for orders."""
import sqlite3

from .models import LineItem, Order

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY,
    customer TEXT NOT NULL,
    tax_pct INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS line_items (
    order_id INTEGER NOT NULL REFERENCES orders(id),
    pos INTEGER NOT NULL,
    sku TEXT NOT NULL,
    description TEXT NOT NULL,
    unit_price TEXT NOT NULL,  -- exact decimal string
    qty INTEGER NOT NULL,
    PRIMARY KEY (order_id, pos)
);
"""


class OrderStore:
    def __init__(self, path):
        self.conn = sqlite3.connect(path)
        self.conn.executescript(SCHEMA)

    def close(self):
        self.conn.close()

    def save(self, order):
        """Insert or replace an order and its line items."""
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO orders (id, customer, tax_pct) VALUES (?, ?, ?)",
                              (order.order_id, order.customer, order.tax_pct))
            self.conn.execute("DELETE FROM line_items WHERE order_id = ?", (order.order_id,))
            for pos, item in enumerate(order.items):
                self.conn.execute("INSERT INTO line_items VALUES (?, ?, ?, ?, ?, ?)",
                                  (order.order_id, pos, item.sku, item.description, str(item.unit_price), item.qty))

    def load(self, order_id):
        """The order with this id, or None."""
        row = self.conn.execute("SELECT id, customer, tax_pct FROM orders WHERE id = ?", (order_id,)).fetchone()
        if row is None:
            return None
        cur = self.conn.execute(
            "SELECT sku, description, unit_price, qty FROM line_items WHERE order_id = ? ORDER BY pos", (order_id,))
        items = [LineItem(sku, desc, price, qty) for sku, desc, price, qty in cur]
        return Order(row[0], row[1], items, tax_pct=row[2])

    def find_orders_by_customer(self, customer):
        """All orders of this customer (exact name match), by id."""
        rows = self.conn.execute("SELECT id FROM orders WHERE customer = ? ORDER BY id", (customer,)).fetchall()
        return [self.load(r[0]) for r in rows]
