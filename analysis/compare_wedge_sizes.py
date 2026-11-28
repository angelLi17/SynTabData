"""Compare synthetic wedge sizes with real MaiCuBeDa wedge polygons, in mm.
Usage: python analysis/compare_wedge_sizes.py out_edge_w3dge"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import zipfile
from collections import defaultdict

import numpy as np
from scipy.spatial import ConvexHull

from common import find_tablets, load_annotations, load_labels, load_mesh

MEASURES = ("length", "width", "area")


def footprint(points):
    """Length and width along the principal axes, and convex-hull area in that plane."""
    centered = points - points.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    flat = centered @ vt[:2].T
    ext = flat.max(axis=0) - flat.min(axis=0)
    try:
        area = ConvexHull(flat).volume
    except Exception:
        area = 0.0
    return float(ext[0]), float(ext[1]), float(area)


def synthetic_wedges(out_dir, base_label, min_area):
    rows = []
    for t in find_tablets(out_dir):
        if not t["labels"]:
            continue
        verts, _ = load_mesh(t["mesh"])
        labels = load_labels(t["labels"])
        types = {}
        if t["annotations"]:
            wedges, _ = load_annotations(t["annotations"])
            types = {w["wedge_id"]: w["wedge_type"] for w in wedges if w["wedge_id"] is not None}
        order = np.argsort(labels, kind="stable")
        ids, starts = np.unique(labels[order], return_index=True)
        ends = np.append(starts[1:], len(labels))
        for lid, s, e in zip(ids.tolist(), starts.tolist(), ends.tolist()):
            if lid == base_label or e - s < 10:
                continue
            length, width, area = footprint(verts[order[s:e]])
            if area < min_area:
                continue
            rows.append(("synthetic", t["name"], types.get(lid - 1, ""), length, width, area))
    return rows


def real_wedges(annotation_zip, alignment_csv, min_area):
    scale = {}
    with open(alignment_csv) as f:
        for r in csv.DictReader(f):
            scale[(r["tablet"], r["view"])] = 0.5 * (float(r["px_per_mm_u"]) + float(r["px_per_mm_v"]))
    rows = []
    with zipfile.ZipFile(annotation_zip) as z:
        for name in z.namelist():
            m = re.search(r"charannotations/(HS_\d+)_\d\d_([a-z]+)\.png\.json$", name)
            if not m or (m.group(1), m.group(2)) not in scale:
                continue
            px = scale[(m.group(1), m.group(2))]
            data = json.loads(z.read(name))
            for a in data if isinstance(data, list) else data.values():
                body = a.get("body", [])
                if "Wedge" not in json.dumps(body):
                    continue
                wtype = next((b.get("value", "") for b in body if b.get("purpose") == "Wedgetype"), "")
                pts = np.array(re.findall(r"(-?[\d.]+),(-?[\d.]+)", a["target"]["selector"]["value"]), float)
                if len(pts) < 3:
                    continue
                length, width, area = footprint(pts / px)
                if area < min_area:
                    continue
                rows.append(("real", f"{m.group(1)}_{m.group(2)}", wtype, length, width, area))
    return rows


def describe(rows, label):
    arr = np.array([r[3:] for r in rows])
    line = f"{label:<22}{len(rows):>6}"
    for i in range(3):
        q = np.percentile(arr[:, i], [25, 50, 75])
        line += f"   {q[1]:5.2f} ({q[0]:.2f}-{q[2]:.2f})"
    return line


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", help="SynTab output folder")
    ap.add_argument("--annotations", default="data/MaiCuBeDa_Annotations_Mixed.zip")
    ap.add_argument("--alignment", default="data/alignment/alignment.csv")
    ap.add_argument("--base-label", type=int, default=1)
    ap.add_argument("--min-area", type=float, default=0.5, help="skip wedges smaller than this (mm^2)")
    ap.add_argument("-o", "--output", default="data/wedge_sizes.csv")
    ap.add_argument("--plot", default="data/wedge_sizes.png")
    args = ap.parse_args()

    syn = synthetic_wedges(args.out_dir, args.base_label, args.min_area)
    real = real_wedges(args.annotations, args.alignment, args.min_area)
    with open(args.output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "tablet", "wedge_type", "length_mm", "width_mm", "area_mm2"])
        w.writerows(syn + real)

    print(f"{'median (25-75%)':<22}{'n':>6}   {'length mm':<20}{'width mm':<20}{'area mm2':<20}")
    print(describe(real, "real, all"))
    print(describe(syn, "synthetic, all"))
    by_type = defaultdict(lambda: {"real": [], "synthetic": []})
    for r in real + syn:
        by_type[r[2]][r[0]].append(r)
    common_types = sorted((t for t in by_type if by_type[t]["real"] and by_type[t]["synthetic"]),
                          key=lambda t: -len(by_type[t]["real"]))
    for t in common_types[:5]:
        print(describe(by_type[t]["real"], f"real, type {t}"))
        print(describe(by_type[t]["synthetic"], f"synthetic, type {t}"))
    ratio = [np.median([r[3 + i] for r in syn]) / np.median([r[3 + i] for r in real]) for i in range(3)]
    print("synthetic / real medians: " + ", ".join(f"{m} {x:.2f}" for m, x in zip(MEASURES, ratio)))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for i, (ax, m) in enumerate(zip(axes, ("length (mm)", "width (mm)", "area (mm²)"))):
        a, b = np.array([r[3 + i] for r in real]), np.array([r[3 + i] for r in syn])
        bins = np.linspace(0, np.percentile(np.concatenate([a, b]), 99), 40)
        ax.hist(a, bins=bins, density=True, alpha=0.55, label="real (MaiCuBeDa)")
        ax.hist(b, bins=bins, density=True, alpha=0.55, label="synthetic (SynTab)")
        ax.set_xlabel(m)
    axes[0].set_ylabel("share of wedges")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.plot, dpi=140)
    print(f"saved {args.plot}")


if __name__ == "__main__":
    main()
