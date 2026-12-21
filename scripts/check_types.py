"""Run strict mypy and reject diagnostics beyond the checked-in baseline."""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

BASELINE = Path(__file__).with_name("mypy-baseline.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args()
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--output", "json"],
        capture_output=True,
        text=True,
    )
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    if result.returncode not in (0, 1):
        print(result.stdout, file=sys.stderr, end="")
        return 2

    current: dict[str, Counter[str]] = {}
    diagnostics = []
    for line in result.stdout.splitlines():
        diagnostic = json.loads(line)
        if diagnostic["severity"] != "error":
            continue
        file = diagnostic["file"]
        code = diagnostic["code"]
        message = diagnostic["message"]
        key = f"[{code}] {message}"
        current.setdefault(file, Counter())[key] += 1
        diagnostics.append((file, diagnostic["line"], diagnostic["column"], key))

    if args.update_baseline:
        BASELINE.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        return 0

    expected = {file: Counter(errors) for file, errors in json.loads(BASELINE.read_text()).items()}
    unexpected = 0
    for file, line, column, key in diagnostics:
        remaining = expected.get(file, Counter())
        if remaining[key]:
            remaining[key] -= 1
        else:
            print(f"{file}:{line}:{column}: {key}")
            unexpected += 1

    stale = sum(remaining.total() for remaining in expected.values())
    if stale:
        print(f"{stale} baseline entries are obsolete. Run pixi run type-check --update-baseline.")
    if unexpected or stale:
        return 1
    print(f"Strict mypy found no new errors ({len(diagnostics)} existing diagnostics).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
