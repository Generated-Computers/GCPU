"""CSV export."""
import csv


def export_csv(client, resource, fields, out, batch_size=50, filters=None):
    """Write the records of `resource` to the text stream `out` as CSV with the given fields (header row first,
    missing fields empty). `batch_size` records are requested per API call. Returns the number of records written."""
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(fields)
    records = client.list_items(resource, batch_size, filters)
    for record in records:
        writer.writerow(["" if record.get(f) is None else record.get(f) for f in fields])
    return len(records)
