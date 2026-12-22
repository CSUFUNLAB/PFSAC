"""Launch an original simulation in its own working directory."""
import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent


def main():
    with (BASE / "experiments.csv").open(encoding="utf-8-sig", newline="") as f:
        jobs = {row["experiment"]: row for row in csv.DictReader(f)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", nargs="?", default="comparison/pfsac")
    parser.add_argument("--list", action="store_true", help="List the original experiment entries")
    parser.add_argument("--output", type=Path, default=BASE / "results")
    parser.add_argument("--check", action="store_true", help="Load the selected entry without training")
    args = parser.parse_args()
    if args.list:
        for job, row in jobs.items():
            print(f"{job:34s}  N={row['pairs']}  K={row['jammers']}  C={row['channels']}  "
                  f"h_i={row['h_i']}  a={row['a']}  runs={row['simulations']}")
        return
    if args.experiment not in jobs:
        parser.error("Unknown experiment. Use --list to see the available entries.")
    row = jobs[args.experiment]
    root = BASE / "experiments" / args.experiment
    entry = root / "examples" / row["entry"]
    if not entry.is_file():
        raise FileNotFoundError(entry)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONPATH"] = str(root)
    print(f"Original entry: {entry}", flush=True)
    if args.check:
        import runpy
        sys.path[:0] = [str(entry.parent), str(root)]
        runpy.run_path(str(entry), run_name="import_check")
        print("Import check passed.")
        return
    out = args.output.resolve() / args.experiment / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    work = out / "examples"
    work.mkdir(parents=True, exist_ok=False)
    # Original scripts write to cwd or ../data/<name>. FD3PG writes under PFSAC.
    method = row["algorithm"]
    if method != "ISAC":
        data_name = {"FD3PG": "PFSAC", "RANDOM": "Random"}.get(method, method)
        (out / "data" / data_name).mkdir(parents=True)
    print(f"Run directory: {out}", flush=True)
    os.chdir(work)
    os.execv(sys.executable, [sys.executable, "-B", str(entry)])


if __name__ == "__main__":
    main()
