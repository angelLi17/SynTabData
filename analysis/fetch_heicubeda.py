"""Download only the wedge tablets from the HeiCuBeDa zips, without downloading whole archives.
Finds every archive in the dataset itself, so all mesh parts (01-20) are searched.
Usage: python analysis/fetch_heicubeda.py --list          (show what would be downloaded)
       python analysis/fetch_heicubeda.py                 (download meshes into data/heicubeda/)
       python analysis/fetch_heicubeda.py --images        (also the MSII side-view images)
Needs: pip install remotezip"""
from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request

from remotezip import RemoteZip

SITE = "https://heidata.uni-heidelberg.de"
DOI = "doi:10.11588/data/IE8CCN"


def dataset_files():
    """Return [(filename, file_id)] for every file in the latest dataset version."""
    url = f"{SITE}/api/datasets/:persistentId/versions/:latest/files?persistentId={DOI}"
    with urllib.request.urlopen(url, timeout=60) as r:
        data = json.load(r)["data"]
    return [(f["dataFile"]["filename"], f["dataFile"]["id"]) for f in data]


def tablet_numbers(path):
    with open(path) as f:
        return {int(re.search(r"(\d+)", line).group(1)) for line in f if line.strip()}


def number_in(name):
    m = re.search(r"HS[_ ]?0*(\d+)(?!\d)", os.path.basename(name))
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tablets", default="data/splits/wedge_tablets.txt")
    ap.add_argument("--images", action="store_true", help="also fetch the MSII side-view images")
    ap.add_argument("--list", action="store_true", help="only list matching files")
    ap.add_argument("-o", "--output", default="data/heicubeda")
    args = ap.parse_args()

    wanted = tablet_numbers(args.tablets)
    files = dataset_files()
    meshes = sorted((n, i) for n, i in files if "3DData" in n and n.endswith(".zip"))
    images = [(n, i) for n, i in files if "MSII" in n and "Images" in n and n.endswith(".zip")]
    print(f"{len(meshes)} mesh archives found: {[n for n, _ in meshes]}")

    found_meshes = set()
    for archive, file_id in meshes + (images if args.images else []):
        is_mesh = (archive, file_id) in meshes
        if is_mesh and wanted <= found_meshes:
            continue
        key = os.path.splitext(archive)[0]
        with RemoteZip(f"{SITE}/api/access/datafile/{file_id}") as z:
            hits = [n for n in z.namelist() if not n.endswith("/") and number_in(n) in wanted]
            print(f"{archive}: {len(hits)} matching files")
            for n in hits:
                target = os.path.join(args.output, key, n)
                size = z.getinfo(n).file_size
                print(f"  {os.path.basename(n)}  ({size / 1e6:.1f} MB)")
                if is_mesh:
                    found_meshes.add(number_in(n))
                if args.list or (os.path.exists(target) and os.path.getsize(target) == size):
                    continue
                z.extract(n, os.path.join(args.output, key))

    missing = sorted(wanted - found_meshes)
    print(f"meshes found: {len(found_meshes)} of {len(wanted)}; missing: {missing}")


if __name__ == "__main__":
    main()
