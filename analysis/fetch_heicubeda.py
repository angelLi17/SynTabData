"""Download only the wedge tablets from the HeiCuBeDa zips, without downloading whole archives.
Usage: python analysis/fetch_heicubeda.py --list          (show matching files in every part)
       python analysis/fetch_heicubeda.py                 (download them into data/heicubeda/)
Needs: pip install remotezip"""
from __future__ import annotations

import argparse
import os
import re

from remotezip import RemoteZip

BASE = "https://heidata.uni-heidelberg.de/api/access/datafile/:persistentId?persistentId=doi:10.11588/DATA/IE8CCN/"
ARCHIVES = {
    "C_part01": "PUQYUW",
    "C_part02": "KSM6EW",
    "C_part03": "XYU0ED",
    "C_part04": "5QZ6EG",
    "A1_MSII_images": "X6APKT",
}


def tablet_numbers(path):
    with open(path) as f:
        return {int(re.search(r"(\d+)", line).group(1)) for line in f if line.strip()}


def matches(name, numbers):
    """True when the file name holds HS_<number>, with or without leading zeros."""
    m = re.search(r"HS[_ ]?0*(\d+)(?!\d)", os.path.basename(name))
    return bool(m) and int(m.group(1)) in numbers


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tablets", default="data/splits/wedge_tablets.txt")
    ap.add_argument("--archives", nargs="+", default=[k for k in ARCHIVES if k.startswith("C_")], choices=list(ARCHIVES))
    ap.add_argument("--list", action="store_true", help="only list matching files")
    ap.add_argument("-o", "--output", default="data/heicubeda")
    args = ap.parse_args()

    numbers = tablet_numbers(args.tablets)
    found = set()
    for key in args.archives:
        with RemoteZip(BASE + ARCHIVES[key]) as z:
            names = z.namelist()
            hits = [n for n in names if not n.endswith("/") and matches(n, numbers)]
            print(f"{key}: {len(names)} files, {len(hits)} match")
            if names and not hits:
                print(f"  example names: {names[:3]}")
            for n in hits:
                size = z.getinfo(n).file_size
                print(f"  {n}  ({size / 1e6:.1f} MB)")
                found.add(int(re.search(r"HS[_ ]?0*(\d+)", os.path.basename(n)).group(1)))
                if not args.list:
                    z.extract(n, os.path.join(args.output, key))
    missing = sorted(numbers - found)
    print(f"tablets found: {len(found)} of {len(numbers)}; missing: {missing}")


if __name__ == "__main__":
    main()
