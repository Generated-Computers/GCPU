"""orderdesk exceptions."""


class OrderNotFound(LookupError):
    """Raised when there is no order with the requested id."""

    def __init__(self, order_id):
        super().__init__(order_id)
        self.order_id = order_id

    def __str__(self):
        return "order %s not found" % (self.order_id,)
