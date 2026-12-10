"""orderdesk command line: python -m orderdesk --db FILE {show,invoice,customer,quote} ..."""
import argparse

from .invoices import write_invoice
from .service import OrderService
from .storage import OrderStore


def main(argv=None):
    ap = argparse.ArgumentParser(prog="orderdesk")
    ap.add_argument("--db", default="orders.db", help="sqlite database (default: orders.db)")
    sub = ap.add_subparsers(dest="cmd")
    sub.required = True
    p = sub.add_parser("show", help="print an order")
    p.add_argument("order_id", type=int)
    p = sub.add_parser("invoice", help="write the invoice of an order to a file")
    p.add_argument("order_id", type=int)
    p.add_argument("out")
    p = sub.add_parser("customer", help="list the orders of a customer")
    p.add_argument("name")
    p = sub.add_parser("quote", help="price of an order with a discount")
    p.add_argument("order_id", type=int)
    p.add_argument("percent", type=int)
    args = ap.parse_args(argv)

    store = OrderStore(args.db)
    svc = OrderService(store)
    try:
        if args.cmd == "show":
            order = svc.get_order(args.order_id)
            if order is None:
                print("no such order")
                return 1
            print("order %d for %s" % (order.order_id, order.customer))
            for item in order.items:
                print("  %s x%d @ %.2f EUR" % (item.sku, item.qty, item.unit_price))
            print("Total: %.2f EUR" % order.total())
        elif args.cmd == "invoice":
            order = svc.get_order(args.order_id)
            write_invoice(order, args.out)
            print("wrote %s" % args.out)
        elif args.cmd == "customer":
            for order in svc.orders_for(args.name):
                print("%d %.2f EUR" % (order.order_id, order.total()))
        elif args.cmd == "quote":
            regular, discounted = svc.quote(args.order_id, args.percent)
            print("regular %.2f EUR, with %d%% off %.2f EUR" % (regular, args.percent, discounted))
    finally:
        store.close()
    return 0
