"""Run one PFSAC communication experiment from experiments.csv."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent


def experiments():
    jobs = {}
    with (BASE / "experiments.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row["experiment"]
            if name in jobs or any(s in ("", ".", "..") for s in name.split("/")):
                raise ValueError(f"Invalid or duplicate experiment: {name}")
            for key in ("pairs", "jammers", "channels", "simulations", "simu_times"):
                row[key] = int(row[key])
            row["a"] = None if row["a"] == "-" else float(row["a"])
            row["h_i"] = float(row["h_i"])
            jobs[name] = row
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", nargs="?", default="comparison/pfsac")
    parser.add_argument("--list", action="store_true", help="List available configurations")
    parser.add_argument("--check", action="store_true", help="Check dependencies and configuration")
    parser.add_argument("--output", type=Path, default=BASE / "results")
    parser.add_argument("--runs", type=int, help="Override the number of simulations")
    parser.add_argument("--slots", type=int, help="Override the time slots per simulation")
    parser.add_argument("--seed", type=int, help="Seed Python, NumPy and TensorFlow")
    args = parser.parse_args()
    jobs = experiments()
    if args.list:
        for name, x in jobs.items():
            print(f"{name:34s}  N={x['pairs']}  K={x['jammers']}  C={x['channels']}  "
                  f"h_i={x['h_i']}  a={x['a'] if x['a'] is not None else '-'}  runs={x['simulations']}")
        return
    if args.experiment not in jobs:
        parser.error("Unknown experiment. Use --list to see available names.")
    job = jobs[args.experiment]
    if args.runs is not None:
        job["simulations"] = args.runs
    if args.slots is not None:
        job["simu_times"] = args.slots
    if job["simulations"] < 1 or job["simu_times"] < 4:
        parser.error("Use at least one run and four time slots.")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("Use an unsigned 32-bit seed.")

    import agents
    import simulation

    if job["algorithm"] not in agents.METHODS or job["pairs"] not in simulation.LAYOUTS:
        parser.error("Unsupported method or node layout.")
    if job["algorithm"] == "PFSAC" and job["a"] is None:
        parser.error("Missing personalization weight.")
    if args.check:
        print("Import and configuration check passed.", job)
        return
    if args.seed is not None:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(args.seed)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out = args.output.resolve() / args.experiment / stamp
    out.mkdir(parents=True)
    config = dict(job, seed=args.seed)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("Run directory:", out, flush=True)
    simulation.run(job, out)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
