"""Project HeiCuBeDa meshes into their MSII renderings and check the alignment.
Usage: python analysis/align_mesh.py                       (all wedge-annotated faces)
       python analysis/align_mesh.py --tablets HS_1001 --overlays 2"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re

import numpy as np
from PIL import Image, ImageDraw

# Renderings are cropped to the tablet's bounding box. For each view: image u axis, image v axis,
# depth axis, whether u and v run against the mesh axis, and whether the camera sits at +depth.
# Measured on 8 faces: the renderings sit about 1 px right and 0.5 px down of the bounding-box mapping.
OFFSET_PX = (1.0, 0.5)

VIEWS = {
    "front": (0, 1, 2, False, True, +1),
    "back": (0, 1, 2, False, False, -1),
}


def load_heicubeda(path):
    """Return (xyz [N,3], msii [N]) from a GigaMesh PLY with a per-vertex feature_vector list."""
    with open(path, "rb") as f:
        props, n_vertex = [], 0
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            if line.startswith("element vertex"):
                n_vertex, in_vertex = int(line.split()[2]), True
            elif line.startswith("element"):
                in_vertex = False
            elif line.startswith("property") and in_vertex:
                props.append(line.split()[1:])
            elif line == "end_header":
                break
        start = f.tell()
        types = {"float": "<f4", "double": "<f8", "int": "<i4", "uint": "<u4", "int32": "<i4",
                 "uint32": "<u4", "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
                 "short": "<i2", "ushort": "<u2", "int16": "<i2", "uint16": "<u2"}
        fields, offset, list_count = [], 0, 0
        for p in props:
            if p[0] == "list":
                f.seek(start + offset)
                list_count = int(np.frombuffer(f.read(np.dtype(types[p[1]]).itemsize), dtype=types[p[1]])[0])
                fields += [("_n", types[p[1]]), (p[3], types[p[2]], (list_count,))]
            else:
                fields.append((p[1], types[p[0]]))
                offset += np.dtype(types[p[0]]).itemsize
        dt = np.dtype(fields)
        f.seek(start)
        v = np.frombuffer(f.read(dt.itemsize * n_vertex), dtype=dt)
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    msii = v["feature_vector"].mean(axis=1) if "feature_vector" in v.dtype.names else np.zeros(n_vertex)
    return xyz, msii


def project(xyz, view, width, height, bounds=None, cell_mm=0.3, tolerance_mm=1.0):
    """Pixel coordinates (u, v) of every vertex, the indices of vertices visible from the camera,
    and each vertex's pixel index. A vertex is visible when it lies within tolerance_mm of the
    nearest surface in its cell_mm grid cell, so points on the far side of the tablet are dropped."""
    a, b, d, flip_u, flip_v, near = VIEWS[view]
    lo, hi = bounds if bounds is not None else (xyz.min(axis=0), xyz.max(axis=0))
    u = (xyz[:, a] - lo[a]) * width / (hi[a] - lo[a])
    v = (xyz[:, b] - lo[b]) * height / (hi[b] - lo[b])
    if flip_u:
        u = width - u
    if flip_v:
        v = height - v
    u, v = u + OFFSET_PX[0], v + OFFSET_PX[1]
    depth = near * xyz[:, d]
    ca = ((xyz[:, a] - lo[a]) / cell_mm).astype(int)
    cb = ((xyz[:, b] - lo[b]) / cell_mm).astype(int)
    cell = ca * (cb.max() + 1) + cb
    top = np.full(cell.max() + 1, -np.inf)
    np.maximum.at(top, cell, depth)
    visible = np.flatnonzero(depth >= top[cell] - tolerance_mm)
    ui = np.clip(u.astype(int), 0, width - 1)
    vi = np.clip(v.astype(int), 0, height - 1)
    return u, v, visible, vi * width + ui


def alignment_score(msii, visible, pix, gray, alpha):
    """Correlation between MSII values of visible vertices and the rendering (wedges are dark)."""
    p = pix[visible]
    ok = alpha.ravel()[p]
    return float(-np.corrcoef(msii[visible][ok], gray.ravel()[p][ok])[0, 1])


def shift_check(xyz, msii, view, gray, alpha, radius=2):
    """Best whole-pixel shift of the projection; (0, 0) means the alignment needs no correction."""
    h, w = gray.shape
    best = (-2.0, 0, 0)
    for du in range(-radius, radius + 1):
        for dv in range(-radius, radius + 1):
            shifted = xyz.copy()
            a, b = VIEWS[view][:2]
            lo, hi = xyz.min(axis=0), xyz.max(axis=0)
            shifted[:, a] += du * (hi[a] - lo[a]) / w * (-1 if VIEWS[view][3] else 1)
            shifted[:, b] += dv * (hi[b] - lo[b]) / h * (-1 if VIEWS[view][4] else 1)
            _, _, vis, pix = project(shifted, view, w, h, bounds=(lo, hi))
            best = max(best, (alignment_score(msii, vis, pix, gray, alpha), du, dv))
    return best


def find_files(data, tablet):
    num = int(re.search(r"(\d+)", tablet).group(1))
    meshes = [p for p in glob.glob(os.path.join(data, "heicubeda", "*3DData*", "**", "*.ply"), recursive=True)
              if re.search(rf"HS_0*{num}_", os.path.basename(p))]
    images = {}
    for p in glob.glob(os.path.join(data, "heicubeda", "*Images*", "**", "*.png"), recursive=True):
        m = re.search(rf"HS_0*{num}_.*_\d\d_([a-z]+)\.png$", os.path.basename(p))
        if m:
            images[m.group(1)] = p
    return (meshes[0] if meshes else None), images


def wedge_polygons(annotation_zip, tablet, face_code, view):
    import json
    import zipfile
    name = f"charannotations/{tablet}_{face_code}_{view}.png.json"
    with zipfile.ZipFile(annotation_zip) as z:
        if name not in z.namelist():
            return []
        data = json.loads(z.read(name))
    items = data if isinstance(data, list) else list(data.values())
    polys = []
    for a in items:
        if "Wedge" not in str(a.get("body", "")):
            continue
        pts = re.findall(r"(-?[\d.]+),(-?[\d.]+)", a["target"]["selector"]["value"])
        polys.append([(float(x), float(y)) for x, y in pts])
    return polys


def overlay(path_out, image, u, v, visible, msii, polygons):
    """Left: the rendering with wedge polygons. Right: mesh MSII values projected into the same frame (concave = dark)."""
    h, w = image.shape[:2]
    proj = np.full((h, w), 255, np.uint8)
    vals = msii[visible]
    lo, hi = np.percentile(vals, [2, 98])
    shade = (1 - np.clip((vals - lo) / (hi - lo + 1e-12), 0, 1)) * 255
    vi, ui = v[visible].astype(int), u[visible].astype(int)
    for dv in (0, 1):
        for du in (0, 1):
            proj[np.clip(vi + dv, 0, h - 1), np.clip(ui + du, 0, w - 1)] = shade.astype(np.uint8)
    left = Image.fromarray(image[..., :3]).convert("RGB")
    right = Image.fromarray(proj).convert("RGB")
    for im in (left, right):
        draw = ImageDraw.Draw(im)
        for poly in polygons:
            if len(poly) > 1:
                draw.polygon(poly, outline=(230, 40, 40))
    both = Image.new("RGB", (2 * w + 10, h), "white")
    both.paste(left, (0, 0))
    both.paste(right, (w + 10, 0))
    both.save(path_out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data")
    ap.add_argument("--tablets", nargs="*", help="default: data/splits/wedge_tablets.txt")
    ap.add_argument("--views", nargs="+", default=list(VIEWS))
    ap.add_argument("--overlays", type=int, default=5, help="save overlay images for this many faces")
    ap.add_argument("--no-shift-check", action="store_true")
    ap.add_argument("-o", "--output", default="data/alignment")
    args = ap.parse_args()

    tablets = args.tablets or open(os.path.join(args.data, "splits", "wedge_tablets.txt")).read().split()
    annotations = os.path.join(args.data, "MaiCuBeDa_Annotations_Mixed.zip")
    os.makedirs(args.output, exist_ok=True)
    rows, n_overlays = [], 0
    for tablet in tablets:
        mesh_path, images = find_files(args.data, tablet)
        if mesh_path is None:
            print(f"{tablet}: no mesh found")
            continue
        xyz, msii = load_heicubeda(mesh_path)
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        for view in args.views:
            if view not in images:
                continue
            img = np.array(Image.open(images[view]).convert("RGBA"))
            h, w = img.shape[:2]
            gray, alpha = img[..., :3].mean(axis=2), img[..., 3] > 0
            a, b = VIEWS[view][:2]
            px_per_mm = (w / (hi[a] - lo[a]), h / (hi[b] - lo[b]))
            u, v, visible, pix = project(xyz, view, w, h)
            score = alignment_score(msii, visible, pix, gray, alpha)
            best = (score, 0, 0) if args.no_shift_check else shift_check(xyz, msii, view, gray, alpha)
            code = re.search(r"_(\d\d)_[a-z]+\.png$", images[view]).group(1)
            rows.append([tablet, view, w, h, round(px_per_mm[0], 3), round(px_per_mm[1], 3),
                         round(score, 3), best[1], best[2], round(best[0], 3)])
            print(f"{tablet} {view}: {px_per_mm[0]:.2f} x {px_per_mm[1]:.2f} px/mm, "
                  f"alignment {score:.3f}, best shift ({best[1]}, {best[2]}) px")
            if n_overlays < args.overlays:
                polys = wedge_polygons(annotations, tablet, code, view) if os.path.exists(annotations) else []
                overlay(os.path.join(args.output, f"{tablet}_{view}.png"), img, u, v, visible, msii, polys)
                n_overlays += 1
    with open(os.path.join(args.output, "alignment.csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["tablet", "view", "width_px", "height_px", "px_per_mm_u", "px_per_mm_v",
                      "score", "best_shift_u", "best_shift_v", "best_score"])
        out.writerows(rows)
    print(f"wrote {len(rows)} faces to {args.output}/alignment.csv")


if __name__ == "__main__":
    main()
