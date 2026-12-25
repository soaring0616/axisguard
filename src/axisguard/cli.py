"""Command line: ``axisguard show FILE`` and ``axisguard diff OLD NEW``."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from . import baseline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="axisguard", description="Inspect saved baselines.")
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("show", help="print a baseline")
    show.add_argument("file")
    diff = commands.add_parser("diff", help="compare two baselines; exits 1 on drift")
    diff.add_argument("old")
    diff.add_argument("new")
    diff.add_argument("--json", action="store_true", help="print findings as JSON")
    args = parser.parse_args(argv)

    try:
        if args.command == "show":
            return _show(baseline.read(args.file))
        findings = baseline.diff(baseline.read(args.old), baseline.read(args.new))
    except (OSError, ValueError) as err:
        print(f"axisguard: {err}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps([asdict(f) for f in findings], indent=2))
    else:
        for finding in findings:
            print(finding)
        print(f"{len(findings)} drift(s)")
    return 1 if findings else 0


def _show(sites: dict[str, baseline.Site]) -> int:
    for name, site in sites.items():
        print(f"{name}  ({site.calls} calls)")
        for key, f in site.fields.items():
            seen = ", ".join(str(v) for v in f.seen)
            print(f"  {key:<8} {f.expect if f.stable else f'varies: {seen}'}")
        for key, e in site.errors.items():
            print(f"  {key:<16} at most {e.worst:.2g}")
    return 0
