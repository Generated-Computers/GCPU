"""jobctl command line.

    jobctl parse DURATION     print the duration in seconds
    jobctl fmt SECONDS        print SECONDS formatted like "1h30m"
    jobctl check FILE         validate a jobs file and print one line per job
"""
import argparse
import sys
from datetime import timedelta

from jobctl.config import load_jobs
from jobctl.durations import format_duration, parse_duration


def main(argv=None):
    p = argparse.ArgumentParser(prog="jobctl")
    sub = p.add_subparsers(dest="cmd", metavar="COMMAND")
    sub.required = True
    sub.add_parser("parse", help="print a duration in seconds").add_argument("duration")
    sub.add_parser("fmt", help="format a number of seconds").add_argument("seconds", type=int)
    sub.add_parser("check", help="validate a jobs file").add_argument("file")
    args = p.parse_args(argv)
    try:
        if args.cmd == "parse":
            print(int(parse_duration(args.duration).total_seconds()))
        elif args.cmd == "fmt":
            print(format_duration(timedelta(seconds=args.seconds)))
        else:
            for job in load_jobs(args.file):
                print("%s: every %s, timeout %s, retries %d" % (
                    job.name, format_duration(timedelta(seconds=job.interval)), format_duration(timedelta(seconds=job.timeout)),
                    job.retries))
    except ValueError as e:
        print("jobctl: %s" % e, file=sys.stderr)
        return 1
    return 0
