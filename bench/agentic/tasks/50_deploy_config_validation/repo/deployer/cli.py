"""python3 -m deployer plan FILE"""
import argparse
import sys

from .config import apply_defaults, read_json
from .plan import make_plan


def cmd_plan(path):
    cfg = apply_defaults(read_json(path))
    for line in make_plan(cfg):
        print(line)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="deployer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="print the rollout plan of a config")
    p.add_argument("file")
    a = ap.parse_args(argv)
    return cmd_plan(a.file)
