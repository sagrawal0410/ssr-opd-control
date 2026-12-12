"""Run the full Ruff configuration with per-file limits for historical sources."""

import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    # Old sources include hash-pinned experiments. The committed debt is from
    # 55a8376. A new file or a new rule in any file has an allowance of zero.
    limits = json.loads((ROOT / ".github/ruff-baseline.json").read_text())
    proc = subprocess.run(
        ["ruff", "check", ".", "--output-format=json"], cwd=ROOT, stdout=subprocess.PIPE
    )
    if proc.returncode not in (0, 1):
        return proc.returncode
    seen = defaultdict(Counter)
    failures = 0
    for finding in json.loads(proc.stdout):
        path = Path(finding["filename"]).relative_to(ROOT).as_posix()
        rule = finding["code"]
        seen[path][rule] += 1
        if seen[path][rule] > limits.get(path, {}).get(rule, 0):
            failures += 1
            print(f"{path}:{finding['location']['row']} {rule} {finding['message']}")
    total = sum(sum(items.values()) for items in seen.values())
    print(f"Ruff found {total} issues, {failures} above the per-file baseline.")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
