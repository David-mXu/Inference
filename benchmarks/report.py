"""
Build the HTML report from accumulated sweep results.

    uv run benchmarks/report.py                  # every run in the CSV
    uv run benchmarks/report.py --run-id <id>    # just one sweep
"""
import argparse
import os

from interference.report import write_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default="results/runs.csv")
    p.add_argument("--run-id", default=None, help="limit to a single sweep")
    p.add_argument("--out", default="results/report.html")
    args = p.parse_args()

    path, n = write_report(args.csv, args.out, args.run_id)
    print(f"Wrote {path} ({n} cells, {os.path.getsize(path) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
