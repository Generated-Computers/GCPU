"""Summary report for a batch of transfers."""
from textkit.formatting.durations import format_duration
from textkit.formatting.numbers import format_percent, human_bytes
from textkit.formatting.tables import format_table


def transfer_report(transfers, title="Transfers"):
    """transfers: iterable of (name, bytes_done, bytes_total, seconds). Returns the report as a string."""
    rows = []
    done_total = size_total = secs_total = 0
    for name, done, total, secs in transfers:
        rows.append((name, human_bytes(done), human_bytes(total),
                     format_percent(done / total if total else 1.0), format_duration(secs)))
        done_total += done
        size_total += total
        secs_total += secs
    rows.append(("total", human_bytes(done_total), human_bytes(size_total),
                 format_percent(done_total / size_total if size_total else 1.0), format_duration(secs_total)))
    table = format_table(rows, headers=["name", "done", "size", "%", "time"],
                         align=["left", "right", "right", "right", "right"])
    return "%s\n%s\n\n%s" % (title, "=" * len(title), table)
