"""Text reports about job runs."""
from datetime import timedelta

from jobctl.durations import format_duration


def run_summary(runs):
    """runs: (job name, seconds taken as float) pairs. One line per job, sorted by name:

        "<name>: <n> runs, total <duration>, longest <duration>"   (durations rounded to whole seconds)
    """
    by_job = {}
    for name, secs in runs:
        by_job.setdefault(name, []).append(secs)
    lines = []
    for name in sorted(by_job):
        xs = by_job[name]
        lines.append("%s: %d runs, total %s, longest %s" % (
            name, len(xs), format_duration(timedelta(seconds=round(sum(xs)))),
            format_duration(timedelta(seconds=round(max(xs))))))
    return "\n".join(lines)
