"""Business operations used by the CLI and the web frontend."""
from .errors import OrderNotFound
from .pricing import apply_discount


class OrderService:
    def __init__(self, store):
        self.store = store

    def place(self, order):
        self.store.save(order)
        return order.order_id

    def get_order(self, order_id):
        """The order with this id; raises OrderNotFound if there is no such order."""
        order = self.store.load(order_id)
        if order is None:
            raise OrderNotFound(order_id)
        return order

    def orders_for(self, customer):
        return self.store.find_orders_by_customer(customer)

    def quote(self, order_id, discount_pct):
        """(regular total, total with `discount_pct` % off) of a stored order."""
        order = self.get_order(order_id)
        discounted = apply_discount(order, discount_pct)
        return order.total(), discounted.total()
