"""Operator-owned local console: register one unchanged existing research draft."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--source-sha256", required=True)
    args = parser.parse_args(argv)
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("BLOCKED: interactive_operator_required")
        return 2

    from backend.services.studio_existing_draft_review import AdoptionError, adopt_from_local_console

    try:
        result = adopt_from_local_console(args.strategy, args.source_sha256)
    except AdoptionError as exc:
        print("BLOCKED:", exc)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
