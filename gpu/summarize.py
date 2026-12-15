"""Aggregate a complete gguf_check.py --all log. Reject partial or duplicate runs."""
import re
import statistics
import sys
from pathlib import Path


def summarize(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    layers = [int(i) for i in re.findall(r"^layer (\d+) experts", text, re.M)]
    pattern = r"^max_abs individual=(\S+) merged=(\S+) serial=(\S+)/(\S+) overlap=(\S+)/(\S+) worker=(\S+)/(\S+) us"
    rows = [tuple(map(float, row)) for row in re.findall(pattern, text, re.M)]
    if layers != list(range(40)) or len(rows) != 40:
        raise ValueError("expected a completed --all run with 40 ordered layers")
    print(Path(path).name, "max errors", max(r[0] for r in rows), max(r[1] for r in rows))
    for i, name in enumerate(("serial", "overlap", "worker")):
        j = 2 + 2*i
        print(name, "median across layer p50 / p95",
              *(round(statistics.median(r[k] for r in rows), 2) for k in (j, j+1)),
              "p50 wins vs serial", sum(r[j] < r[2] for r in rows))
    print("paired median p50 reduction (%)",
          round(statistics.median(100*(1-r[6]/r[2]) for r in rows), 2))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        summarize(arg)
