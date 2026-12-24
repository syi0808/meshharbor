#!/usr/bin/env python3
"""Run unittest discovery and fail if a test was skipped for a reason not listed here.

A missing package or device makes a whole suite skip, which unittest reports as
success. CI uses this runner so that every skip is either listed or an error.
"""

from __future__ import annotations

import argparse
import os
import sys
import unittest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--start-directory", required=True)
    parser.add_argument("-p", "--pattern", default="test_*.py")
    parser.add_argument("--allow-skip", action="append", default=[], metavar="REASON",
                        help="exact skip reason to accept; repeat for more than one")
    args = parser.parse_args(argv)

    # python -m unittest also resolves imports from the working directory.
    sys.path.insert(0, os.getcwd())
    suite = unittest.defaultTestLoader.discover(args.start_directory, pattern=args.pattern)
    result = unittest.TextTestRunner().run(suite)
    if not result.testsRun:
        print(f"no tests matched {args.pattern} in {args.start_directory}", file=sys.stderr)
        return 1
    unexpected = [(test, reason) for test, reason in result.skipped if reason not in args.allow_skip]
    for test, reason in unexpected:
        print(f"unexpected skip: {test}: {reason}", file=sys.stderr)
    return 0 if result.wasSuccessful() and not unexpected else 1


if __name__ == "__main__":
    sys.exit(main())
