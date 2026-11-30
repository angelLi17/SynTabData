"""Synthetic cuneiform tablet dataset generator.

Entry point:

    python generate_tablets.py

Or from code:

    from generate_tablets import generate_dataset
    from config import TabletConfig, SdfConfig

    generate_dataset(
        cfg=TabletConfig(sdf=SdfConfig(max_grid=400)),
        paleocodes_path="paleocodes.json",
        output_dirs={"mesh": "./out/plys/", "labels": "./out/labels/",
                     "annotations": "./out/annos/", "configs": "./out/configs/"},
        num_tablets=5,
    )
"""
from __future__ import annotations

import multiprocessing
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Iterable, List, Optional

import numpy as np

from annotation_export import export_labels, export_webannotation_3d
from config import TabletConfig
from directions import DIRECTION
from imprint import build_wedge_meshes, map_placed_wedges3d_to_surface
from layout3d import layout_signs_on_superquadric
from paleocodage import parse_signs
from postprocess import postprocess_mesh
from signs import drop_signs_without_wedges, load_sign_reference_metadata, resolve_sign_codes
from sdf_boolean import compute_pitch, sdf_difference_with_labels


def _generate_single_tablet(
    tablet_index: int,
    seed: int,
    cfg: TabletConfig,
    mesh_path: str,
    labels_path: str,
    annotations_path: Optional[str],
    config_path: Optional[str],
    sign_source: str,
    sign_list: Optional[List[str]],
    paleocodes_path: str,
    faces: List[DIRECTION],
    sign_reference: Dict[str, Dict[str, str]],
) -> None:
    def _log(msg: str) -> None:
        print(msg, flush=True)

    tag = f"[tablet {tablet_index}]"

    if os.path.exists(mesh_path) and os.path.exists(labels_path):
        _log(f"{tag} already exists, skipping")
        return

    rng = np.random.default_rng(seed)
    tablet_t0 = time.perf_counter()
    _log(f"{tag} start")

    imprinted_mesh_raw = None
    labels_raw = None
    wedges_3d = None
    height = width = depth = epsilon = eta = scale = None

    max_attempts = cfg.generation.max_attempts
    for attempt in range(1, max_attempts + 1):
        atag = f"{tag}[attempt {attempt}/{max_attempts}]"
        t_attempt = time.perf_counter()
        try:
            height  = float(rng.uniform(*cfg.geometry.height_range))
            width   = float(rng.uniform(*cfg.geometry.width_range))
            depth   = float(rng.uniform(*cfg.geometry.depth_range))
            epsilon = float(rng.uniform(*cfg.geometry.epsilon_range))
            eta     = float(rng.uniform(*cfg.geometry.eta_range))
            scale   = float(rng.uniform(*cfg.geometry.scale_range))
            _log(
                f"{atag} h={height:.4f} w={width:.4f} d={depth:.4f} "
                f"eps={epsilon:.4f} eta={eta:.4f} scale={scale:.2f}"
            )

            ts = time.perf_counter()
            sign_codes = resolve_sign_codes(
                sign_source, sign_list, paleocodes_path, rng, cfg.generation
            )
            parsed_raw = parse_signs(sign_codes, config=cfg.paleocodage)
            parsed_signs, n_dropped = drop_signs_without_wedges(parsed_raw)
            _log(
                f"{atag} [parse] signs={len(parsed_signs)} dropped={n_dropped} "
                f"dt={time.perf_counter()-ts:.3f}s"
            )
            if not parsed_signs:
                raise ValueError("No valid signs with wedge strokes after filtering")

            ts = time.perf_counter()
            placed = layout_signs_on_superquadric(
                parsed_signs,
                a=height, b=width, c=depth,
                epsilon=epsilon, eta=eta,
                config=cfg.layout,
                rng=rng,
                allowed_faces=set(faces),
            )
            _log(f"{atag} [layout] wedges={len(placed)} dt={time.perf_counter()-ts:.3f}s")

            ts = time.perf_counter()
            wedges_3d = map_placed_wedges3d_to_surface(
                placed,
                config=cfg.carving,
                flip_tail_direction_x=cfg.generation.flip_tail_direction_x,
                rng=rng,
            )
            if not wedges_3d:
                raise ValueError("No wedge placements mapped to surface")
            _log(f"{atag} [imprint] wedges_3d={len(wedges_3d)} dt={time.perf_counter()-ts:.3f}s")

            ts = time.perf_counter()
            wedge_meshes = build_wedge_meshes(wedges_3d, config=cfg.carving)
            _log(f"{atag} [build_meshes] count={len(wedge_meshes)} dt={time.perf_counter()-ts:.3f}s")

            pitch = compute_pitch(height, width, depth, cfg.sdf)
            _log(f"{atag} [sdf] pitch={pitch:.7f}")
            ts = time.perf_counter()
            imprinted_mesh_raw, labels_raw = sdf_difference_with_labels(
                wedge_meshes,
                config=cfg.sdf,
                pitch=pitch,
                base_implicit={
                    "a": height, "b": width, "c": depth,
                    "epsilon": epsilon, "eta": eta,
                },
                debug=cfg.generation.debug,
            )
            _log(
                f"{atag} [sdf] done verts={len(imprinted_mesh_raw.vertices)} "
                f"dt={time.perf_counter()-ts:.3f}s  "
                f"attempt_total={time.perf_counter()-t_attempt:.3f}s"
            )
            break

        except Exception as e:
            _log(
                f"{atag} ERROR {type(e).__name__}: {e} "
                + ("Retrying..." if attempt < max_attempts else "Giving up.")
            )
            traceback.print_exc()
    else:
        _log(f"{tag} failed after {max_attempts} attempts, skipping")
        return

    target_vertices = int(rng.integers(*cfg.postprocess.target_vertices_range))
    _log(f"{tag} [postprocess] start target_vertices={target_vertices}")
    ts = time.perf_counter()

    mesh, labels = postprocess_mesh(
        imprinted_mesh_raw,
        labels_raw,
        target_vertices=target_vertices,
        config=cfg.postprocess,
        rng=rng,
        scale=scale,
    )
    _log(f"{tag} [postprocess] done verts={len(mesh.vertices):,} dt={time.perf_counter()-ts:.3f}s")

    ts = time.perf_counter()
    mesh.export(mesh_path)
    export_labels(labels, labels_path)
    _log(f"{tag} [export] dt={time.perf_counter()-ts:.3f}s")

    if annotations_path:
        export_webannotation_3d(
            wedges_3d,
            annotations_path,
            scale=scale,
            source=mesh_path,
            config=cfg.sdf,
            label_mesh=mesh,
            vertex_labels=labels,
            sign_reference=sign_reference,
        )

    if config_path:
        cfg.to_json(config_path)

    _log(f"{tag} done total_dt={time.perf_counter() - tablet_t0:.2f}s")


def generate_dataset(
    cfg: Optional[TabletConfig] = None,
    *,
    paleocodes_path: str = "./paleocodes.json",
    output_dirs: Optional[Dict[str, str]] = None,
    filename_prefix: str = "tablet",
    num_tablets: Optional[int] = None,
    sign_source: str = "paleocode",
    sign_list: Optional[List[str]] = None,
    faces: Iterable[DIRECTION] = tuple(DIRECTION),
    exclude_faces: Optional[Iterable[DIRECTION]] = None,
) -> None:
    """Generate a dataset of synthetic cuneiform tablets.

    Args:
        cfg: Master config (defaults to TabletConfig() if None).
        paleocodes_path: Path to paleocodes JSON database.
        output_dirs: Dict with keys "mesh", "labels", and optionally
            "annotations" and "configs".
        filename_prefix: Prefix for output filenames.
        num_tablets: Number of tablets to generate.
        sign_source: "paleocode" or "transliteration".
        sign_list: Fixed sign list; if None, samples randomly from database.
        faces: Faces on which signs may be placed.
        exclude_faces: Faces to exclude (e.g. TOP, BOTTOM).
    """
    cfg = cfg or TabletConfig()
    n = num_tablets if num_tablets is not None else 10

    dirs = output_dirs or {}
    mesh_dir = dirs.get("mesh",  "./out/plys/")
    label_dir = dirs.get("labels", "./out/labels/")
    anno_dir  = dirs.get("annotations")
    cfg_dir   = dirs.get("configs")

    for d in filter(None, [mesh_dir, label_dir, anno_dir, cfg_dir]):
        os.makedirs(d, exist_ok=True)

    excluded = set(exclude_faces) if exclude_faces else set()
    active_faces = [f for f in faces if f not in excluded]
    if not active_faces:
        raise ValueError("No faces remain for sign placement after applying exclude_faces")

    sign_reference = load_sign_reference_metadata(paleocodes_path)

    rng = np.random.default_rng(cfg.generation.base_seed)
    seeds = rng.integers(0, 2**31, size=n).tolist()

    def _build_args(i: int) -> dict:
        return dict(
            tablet_index=i,
            seed=int(seeds[i]),
            cfg=cfg,
            mesh_path=os.path.join(mesh_dir, f"{filename_prefix}{i}.ply"),
            labels_path=os.path.join(label_dir, f"{filename_prefix}{i}.txt"),
            annotations_path=os.path.join(anno_dir, f"{filename_prefix}{i}.json") if anno_dir else None,
            config_path=os.path.join(cfg_dir, f"{filename_prefix}{i}_config.json") if cfg_dir else None,
            sign_source=sign_source,
            sign_list=sign_list,
            paleocodes_path=paleocodes_path,
            faces=active_faces,
            sign_reference=sign_reference,
        )

    workers = cfg.generation.workers
    if workers == 1:
        for i in range(n):
            _generate_single_tablet(**_build_args(i))
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
            futures = {pool.submit(_generate_single_tablet, **_build_args(i)): i for i in range(n)}
            for future in as_completed(futures):
                future.result()

# ----run 1----
#if __name__ == "__main__":
#    from config import GenerationConfig
#    generate_dataset(
#        cfg=TabletConfig(generation=GenerationConfig(debug=True, base_seed=42)),
#        paleocodes_path="./paleocodes.json",
#        output_dirs={
#            "mesh":        "./out/plys/",
#            "labels":      "./out/labels/",
#            "annotations": "./out/annotations/",
#            "configs":     "./out/configs/",
#        },
#        filename_prefix="tablet",
#        num_tablets=10,
#        sign_source="paleocode",
#        exclude_faces=[DIRECTION.BOTTOM, DIRECTION.TOP],
#    )

# ----run 2----
#if __name__ == "__main__":
#    from config import CURVED_RUN_CONFIG, BASELINE_RUN_CONFIG, W3DGE_MATCH_CONFIG
#
#    for name, cfg in (("curved", CURVED_RUN_CONFIG), ("baseline", BASELINE_RUN_CONFIG)):
#        generate_dataset(
#            cfg=cfg,
#            paleocodes_path="./paleocodes.json",
#            output_dirs={
#                "mesh": f"./out_{name}/plys/",
#                "labels": f"./out_{name}/labels/",
#                "annotations": f"./out_{name}/annotations/",
#                "configs": f"./out_{name}/configs/",
#            },
#            filename_prefix=name,
#            num_tablets=50,
#            exclude_faces=None,
#        )

#----run 3----
#if __name__ == "__main__":
#    from config import W3DGE_CURVED_CONFIG

#    generate_dataset(
#        cfg=W3DGE_CURVED_CONFIG,
#        paleocodes_path="./paleocodes.json",
#        output_dirs={
#            "mesh": "./out_curved_w3dge/plys/",
#            "labels": "./out_curved_w3dge/labels/",
#            "annotations": "./out_curved_w3dge/annotations/",
#            "configs": "./out_curved_w3dge/configs/",
#        },
#        filename_prefix="curved_w3dge",
#        num_tablets=3,
#        sign_source="paleocode",
#        exclude_faces=None,      # all six faces allowed
#    )

#----run 4----
#if __name__ == "__main__":
#    from config import W3DGE_EDGE_CONFIG

#    generate_dataset(
#        cfg=W3DGE_EDGE_CONFIG,
#        paleocodes_path="./paleocodes.json",
#        output_dirs={
#            "mesh": "./out_edge_w3dge/plys/",
#            "labels": "./out_edge_w3dge/labels/",
#            "annotations": "./out_edge_w3dge/annotations/",
#            "configs": "./out_edge_w3dge/configs/",
#        },
#        filename_prefix="edge_w3dge",
#        num_tablets=3,
#        sign_source="paleocode",
#        exclude_faces=None,
#    )

#----run 5 and later: command line----
# python generate_tablets.py --config W3DGE_SHALLOW_CONFIG --num 500 --out /path/to/out_train
# With no options it repeats run 5 (3 tablets into ./out_shallow).
def _parse_args():
    import argparse

    ap = argparse.ArgumentParser(description="Generate synthetic tablets.")
    ap.add_argument("--config", default="W3DGE_SHALLOW_CONFIG", help="name of a TabletConfig preset in config.py")
    ap.add_argument("--num", type=int, default=3, help="number of tablets")
    ap.add_argument("--out", default="./out_shallow", help="output folder")
    ap.add_argument("--prefix", default="shallow", help="file name prefix")
    ap.add_argument("--workers", type=int, default=None, help="parallel workers (default: from the preset)")
    ap.add_argument("--seed", type=int, default=None, help="base seed (default: from the preset)")
    ap.add_argument("--paleocodes", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "paleocodes.json"))
    return ap.parse_args()


if __name__ == "__main__":
    import dataclasses

    import config as config_module

    args = _parse_args()
    cfg = getattr(config_module, args.config)
    generation = cfg.generation
    if args.workers is not None:
        generation = dataclasses.replace(generation, workers=args.workers)
    if args.seed is not None:
        generation = dataclasses.replace(generation, base_seed=args.seed)
    cfg = dataclasses.replace(cfg, generation=generation)

    out = os.path.abspath(args.out)
    print(f"{args.num} tablets, preset {args.config}, {cfg.generation.workers} workers, "
          f"seed {cfg.generation.base_seed}, into {out}", flush=True)

    generate_dataset(
        cfg=cfg,
        paleocodes_path=args.paleocodes,
        output_dirs={
            "mesh": os.path.join(out, "plys"),
            "labels": os.path.join(out, "labels"),
            "annotations": os.path.join(out, "annotations"),
            "configs": os.path.join(out, "configs"),
        },
        filename_prefix=args.prefix,
        num_tablets=args.num,
        sign_source="paleocode",
        exclude_faces=None,
    )
