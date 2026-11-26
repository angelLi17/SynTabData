"""Split MaiCuBeDa tablets into train/dev/test by tablet, keeping each period's share similar. Usage: python analysis/make_split.py ../maicubeda_data/translitmetadata.csv"""
from __future__ import annotations

import argparse
import os
import random
from collections import defaultdict


def read_tablets(path):
    """Return {tablet_id: time_period} from translitmetadata.csv."""
    periods = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        next(f)
        for line in f:
            parts = line.rstrip("\n").split(";")
            if len(parts) < 6 or not parts[0]:
                continue
            periods.setdefault(parts[0], parts[5] or "unknown")
    return periods


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("metadata")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.75, 0.15, 0.10], metavar=("TRAIN", "DEV", "TEST"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", help="text file of tablet ids; split only these (e.g. the wedge-annotated tablets)")
    ap.add_argument("-o", "--output", default="data/splits")
    args = ap.parse_args()

    total = sum(args.ratios)
    ratios = [r / total for r in args.ratios]
    periods = read_tablets(args.metadata)
    if args.only:
        with open(args.only) as f:
            keep = {line.strip() for line in f if line.strip()}
        periods = {t: p for t, p in periods.items() if t in keep}
    by_period = defaultdict(list)
    for tablet, period in periods.items():
        by_period[period].append(tablet)

    rng = random.Random(args.seed)
    splits = {"train": [], "dev": [], "test": []}
    for period in sorted(by_period):
        tablets = sorted(by_period[period])
        rng.shuffle(tablets)
        n = len(tablets)
        n_test = round(n * ratios[2])
        n_dev = round(n * ratios[1])
        splits["test"] += tablets[:n_test]
        splits["dev"] += tablets[n_test:n_test + n_dev]
        splits["train"] += tablets[n_test + n_dev:]

    os.makedirs(args.output, exist_ok=True)
    for name, tablets in splits.items():
        with open(os.path.join(args.output, name + ".txt"), "w") as f:
            f.write("\n".join(sorted(tablets)) + "\n")
    n_all = sum(len(t) for t in splits.values())
    for name, tablets in splits.items():
        print(f"{name:<6}{len(tablets):>6} tablets ({len(tablets) / n_all:.0%})")


if __name__ == "__main__":
    main()
