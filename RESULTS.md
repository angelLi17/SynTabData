# Results log

Findings so far, newest section last. Numbers come from the scripts in `analysis/`.

**Question:** can a 3D model trained only on synthetic SynTab tablets find wedges on real tablets (HeiCuBeDa scans) as well as 2D models trained on real labels, scored against MaiCuBeDa's wedge annotations?

## 2026-11-17: First synthetic tablets (`out_curved_w3dge`, 3 tablets)

Checked with `check_tablets.py`, `count_overlaps.py`, `wedge_shapes.py`.

| Check | Result |
| --- | --- |
| Size | 20 x 39 x 57-62 mm, as configured |
| Point spacing | 0.081 mm mean |
| Labeled wedges | 402-413 per tablet; 43-65 wedge ids per tablet have no labeled region |
| Surface labeled as wedge | 64-68% of vertices |
| Wedges per face | front 38%, back 37%, bottom 12%, top 11%, right 2%, left 0% |
| Overlapping wedge pairs | about 800 per tablet; about 80% within one sign |
| Wedge size | median 4.5 mm long, 2.2 mm wide; stamping depth 1.0-3.1 mm |

- The "skipped wedges" warning is mostly overlap: a later wedge takes the shared region, so a fully covered earlier wedge loses all its labels. About 90% of missing ids are inside signs that are otherwise present.
- SynTab subtracts all wedges in one step, so the final surface does not depend on stamping order. Synthetic tablets cannot teach impression order.
- Synthetic tablets look dense: two thirds of the surface is wedge.

## 2026-11-17: Sign layout against real tablets

MaiCuBeDa sign boxes (752 tablet sides) against the 3 synthetic tablets:

| Measure | Real | SynTab |
| --- | --- | --- |
| Sign height / line spacing | 0.91 | 0.90 |
| Gap between neighboring signs / sign width | 0.01 | -0.15 (overlap) |
| Sign width / height | 1.23 | 1.66 |

Layout density matches real tablets. The high wedge coverage comes from large, deep wedges inside signs, not from the layout.

## 2026-11-19: Writing on edges (`layout_preview.py`, 30 simulated tablets per setting)

| Setting | Front + back | Long edges | Ends | Wedges in signs bending > 20 degrees |
| --- | --- | --- | --- | --- |
| `W3DGE_CURVED_CONFIG` (egg-shaped) | 77% | 20% | 3% | 8% |
| Boxy, epsilon/eta 0.4-0.7 | 59% | 31% | 10% | 16% |
| Mixed, epsilon/eta 0.4-1.0 | 68% | 26% | 5% | 12% |

Rounder tablets do not give more strongly curved writing: boxy tablets concentrate curvature in the edges, and smaller margins let writing reach them. `W3DGE_EDGE_CONFIG` now uses the mixed setting.

## 2026-11-20: Label rule for synthetic tablets

- Fully covered wedges have no labels and are not counted (about 10% of stamped wedges).
- Wedges under 0.5 mm^2 of visible surface (about 6% of labeled wedges) are marked "ignore" in training and scoring. Results will be rechecked at 0.25 and 1.0 mm^2.

## 2026-11-26: Run 4 (`out_edge_w3dge`, 2 tablets, boxy preset)

| | Tablet 0 | Tablet 1 |
| --- | --- | --- |
| Size (mm) | 20.5 x 40.1 x 50.5 | 19.2 x 41.0 x 68.6 |
| Point spacing | 0.086 mm | 0.082 mm |
| Wedges on ends | 13% | 3% |
| Wedges on long edges | 29% | 36% |
| Surface labeled as wedge | 75% | 64% |

Edge writing improved from 2% to about 8% on the ends. Wedge density is still high.

## 2026-11-26: Real data and splits

- MaiCuBeDa wedge annotations: 6,218 wedges on 31 Hilprecht tablets (49 faces), with polygon and PaleoCodage type. A further 246 wedges are on a non-Hilprecht tablet and are excluded.
- Polygons are rough four-sided shapes around each wedge, not traced outlines.

![MaiCuBeDa wedge polygons (red) and sign boxes (blue) on the HS_1001 front rendering, zoomed](figures/maicubeda_polygons_HS_1001_front.png)

*HS_1001 front, zoomed: MaiCuBeDa wedge polygons (red) and sign boxes (blue) on the HeiCuBeDa MSII rendering.*
- `annotations.ttl` holds sign annotations only (28,241); wedge annotations are in the mixed-rendering zip.
- Splits by tablet (front and back always together), in `data/splits/`:
  - Wedge tablets: 17 / 7 / 7 (train / dev / test), matching the 2D paper's 2:1:1 ratio.
  - All 593 tablets: 440 / 90 / 63, stratified by period, each wedge tablet in the same set.

## 2026-11-26: Mesh-to-rendering alignment (`align_mesh.py`, all 62 faces)

- Renderings are cropped to the tablet's bounding box at 23.57-23.61 px/mm (about 600 DPI).
- Front view: camera at +z, image flipped vertically. Back view: camera at -z, no flip (tablet turned over its bottom edge).
- Alignment score (correlation of mesh curvature with rendering brightness): median 0.89, lowest 0.63 (backs of HS_760 and HS_906, likely uninscribed surfaces). Wrong orientations score below 0.1.
- Remaining offset is under one pixel (about 0.02-0.04 mm), well below the roughness of the hand-drawn polygons.
- Any mesh point can be placed on its rendering to within about one pixel, which is what scoring 3D predictions in 2D needs.

![HS_907 front: rendering with wedge polygons, and the mesh projected into the same frame](figures/alignment_HS_907_front.png)

*HS_907 front. Left: the rendering the annotators used, with their wedge polygons. Right: the 3D mesh projected into the same frame, shaded by its own curvature, with the same polygons.*

## 2026-11-27: Sliver rule and wedge sizes, synthetic vs real

**Sliver rule** (`make_patches.py --min-area 0.5`): on the 3 run 4 tablets, 37-49 of about 450 wedges per tablet (about 9%) have less than 0.5 mm^2 of visible surface and are labeled "ignore". They are only 0.2-0.6% of patch points.

**Wedge sizes** (`compare_wedge_sizes.py`, slivers excluded on both sides). Real sizes come from MaiCuBeDa polygons converted with the alignment scale; synthetic from run 4.

| Median (middle half) | Real, 5,837 wedges | Synthetic, 1,255 wedges | Synthetic / real |
| --- | --- | --- | --- |
| Length | 3.15 mm (2.2-4.3) | 4.32 mm (3.0-6.0) | 1.37 |
| Width | 1.24 mm (0.9-1.7) | 2.12 mm (1.4-3.0) | 1.70 |
| Area | 2.9 mm^2 (1.6-4.8) | 5.4 mm^2 (2.6-10.0) | 1.85 |

- Synthetic wedges are too big for every wedge type; worst is the Winkelhaken (`w`): about 2.1 mm real vs 5.1 mm synthetic.
- Real signs on these tablets are about 5.9 mm tall, the same as synthetic signs, so the sign layout is right and only the wedges inside signs are too large.
- Real polygons are drawn loosely around each wedge, so true real sizes are slightly smaller than measured.

![Histograms of wedge length, width and area for real and synthetic wedges](figures/wedge_sizes_run4_vs_real.png)

*Wedge length, width and area: real MaiCuBeDa wedges (blue, 5,837) and synthetic run 4 wedges (orange, 1,255), slivers excluded.*

- Testing the cutter geometry without carving: visible wedge size is set by pressing depth; `base_wedge_size` has no effect, and the angle changes it only slightly. Visible size shrinks roughly in proportion to depth.
- Next: `W3DGE_SHALLOW_CONFIG` scales all depth ranges by about 0.65 (normal wedges 0.8-1.8 mm instead of 1.25-2.75 mm). The geometry test predicts synthetic length about 2.9 mm and width about 1.4 mm. To be checked on 3 generated tablets.

## 2026-11-29: Run 5 (`out_shallow`, 3 tablets, `W3DGE_SHALLOW_CONFIG`)

Same seed and tablet shapes as run 4, with wedges pressed about 0.65x as deep.

| Median (middle half) | Real, 5,837 wedges | Run 4 | Run 5, 1,241 wedges | Run 5 / real |
| --- | --- | --- | --- | --- |
| Length | 3.15 mm (2.2-4.3) | 4.32 mm | 3.13 mm (2.2-4.3) | 1.00 |
| Width | 1.24 mm (0.9-1.7) | 2.12 mm | 1.47 mm (1.1-2.0) | 1.18 |
| Area | 2.9 mm^2 (1.6-4.8) | 5.4 mm^2 | 2.8 mm^2 (1.4-4.9) | 0.93 |

![Histograms of wedge length, width and area for real and run 5 synthetic wedges](figures/wedge_sizes_run5_vs_real.png)

*Wedge length, width and area: real MaiCuBeDa wedges (blue) and run 5 synthetic wedges (orange), slivers excluded.*

- Length and area now match real wedges; width is still about 18% wide. Real polygons are drawn loosely, so the true width gap may be a little larger.
- The Winkelhaken (`w`) is still too long: 3.7 mm synthetic vs 2.1 mm real. Other types are within about 15%.
- Surface labeled as wedge fell from 64-75% to 45-59% of vertices.
- Wedge ids with no labeled region fell from 43-65 to 26-38 per tablet, since shallower wedges overlap less.
- Writing on edges and ends is unchanged: ends 10%, long edges 33% of wedges.
- Size 20 x 40 x 50-69 mm and point spacing 0.085-0.092 mm, as configured.
- Slivers under 0.5 mm^2: 50-68 of about 470 wedges per tablet.
