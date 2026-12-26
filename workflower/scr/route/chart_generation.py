"""Run the database's vendored image generator in its own rendering process."""
import json
import os
from pathlib import Path
import subprocess
import sys


def generate_charts(args):
    if args.start < 0 or args.workers < 1 or args.shard_size < 1:
        raise ValueError("start must be nonnegative and workers and shard-size must be positive")
    output = args.out.resolve()
    start = args.start
    if args.indices is not None:
        path = args.indices.resolve()
        indices = [int(word) for word in path.read_text().split()]
        if not indices or min(indices) < 0 or len(set(indices)) != len(indices):
            raise ValueError("indices must contain unique nonnegative integers")
        start = indices[0]
        selection = ["--indices", str(path)]
    else:
        if args.count < 1:
            raise ValueError("count must be positive")
        selection = ["--count", str(args.count), "--start", str(start)]

    root = Path(__file__).resolve().parents[3] / "database/database-f2d-test/scr/chart_foundation"
    env = os.environ.copy()
    deps = Path.home() / ".local/share/f2d/chart-foundation-py311"
    if deps.is_dir():
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(deps), env.get("PYTHONPATH"))))
    renderers = args.renderers or env.get("CF_RENDERERS") or "matplotlib,seaborn"
    output.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, "-B", "-m", "synthesis.generate", "--out", str(output),
           "--split", args.split, "--workers", str(args.workers), "--shard-size", str(args.shard_size),
           "--renderers", renderers, *selection]
    result = subprocess.run(cmd, cwd=root, env=env)
    if result.returncode:
        return result.returncode
    stats = json.loads((output / f"stats-{args.split}-{start}.json").read_text())
    return 0 if stats["accepted"] else 2
