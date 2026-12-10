# Hardware store inventory exports

Nightly exports from the stock system, all CSV with a header row (RFC 4180 quoting):

- `data/products.csv`: `sku,name,supplier_id,reorder_level,target_level,discontinued`
  (`discontinued` is `yes` or `no`)
- `data/stock.csv`: `sku,warehouse,qty`, the quantity on hand per warehouse (BER, HAM, MUC).
  A product can have several rows, also several for the same warehouse (one per storage bin),
  or none at all when we have nothing in stock. It may also still list old SKUs that were
  removed from the catalogue.
- `data/suppliers.csv`: `supplier_id,name,email`
