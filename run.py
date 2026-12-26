#!/usr/bin/env python3
"""Root CLI entry point for Chart2data (c2d)."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
WORKFLOWER = ROOT / "workflower"
for p in (str(ROOT), str(WORKFLOWER)):
    if p not in sys.path:
        sys.path.insert(0, p)

from workflower.run import main


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Chart2data error: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
