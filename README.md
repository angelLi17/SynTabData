# Synthetic-to-real 3D wedge detection on cuneiform tablets

Can a 3D model trained only on synthetic tablets find wedges on real ancient tablets as well as 2D models trained on real labels? No published work has measured this.

This repository is a fork of [SynTab](https://github.com/JanPhilipp-Bullenkamp/SynTab), a generator of labeled synthetic 3D tablets, extended with the data preparation and evaluation for this experiment. The generator itself is described in [SYNTAB.md](SYNTAB.md); findings so far are logged in [RESULTS.md](RESULTS.md).

## Plan

1. **Train** a 3D PointNet++ model on SynTab synthetic tablets only.
2. **Run** it on the HeiCuBeDa 3D scans of the MaiCuBeDa wedge-annotated tablets (7 test tablets).
3. **Project** its predicted wedges onto the HeiCuBeDa renderings, turning each 3D wedge into a 2D polygon.
4. **Score** those polygons against MaiCuBeDa's wedge annotations with the 2D papers' rule (overlap of 0.4 or more), reporting recall and precision.
5. **Compare** with 2D models on the same answer key: the published results (Stötzner et al. 2023) or a 2D model retrained on our split.

## Datasets

| Dataset | What it is | Role |
| --- | --- | --- |
| [SynTab](SYNTAB.md) | Synthetic 3D tablets with per-vertex wedge labels | Training data |
| [HeiCuBeDa](https://doi.org/10.11588/data/IE8CCN) | Real 3D scans of the Hilprecht tablets, plus their renderings | What the model runs on; images for scoring |
| [MaiCuBeDa](https://doi.org/10.11588/data/QSNIQ2) | Wedge polygons and types drawn on those renderings | The answer key |

Downloaded data lives in `data/` and is not committed; only the split lists in `data/splits/` are tracked.

## Rules that keep it fair

- **Split by tablet:** the 31 wedge-annotated tablets are split 17 / 7 / 7 (train / dev / test), with front and back always together. Tune on dev tablets only and score the test tablets once.
- **Synthetic labels:** wedges fully covered by later wedges have no labels and are not counted. Wedges under 0.5 mm² of visible surface are ignored in training and scoring; results are rechecked at 0.25 and 1.0 mm².
- **Missing annotations:** score only inside annotated sign boxes, and lead with recall.

## Setup

Python 3.10 or later:

```bash
pip install numpy scipy trimesh pymeshlab pillow matplotlib remotezip
```

## Workflow

Run everything from the repository root.

**1. Generate synthetic tablets.** Presets live in `config.py`; `W3DGE_SHALLOW_CONFIG` matches real wedge sizes (see [RESULTS.md](RESULTS.md)). A small test run:

```bash
python generate_tablets.py --config W3DGE_SHALLOW_CONFIG --num 3 --out out_shallow
python analysis/check_tablets.py out_shallow
python analysis/compare_wedge_sizes.py out_shallow
```

The full training set (500 tablets, about 20-25 GB) runs on Savio, see below. Existing tablets in the output folder are skipped, so an interrupted run can be restarted.

**2. Get the real data.** Put the MaiCuBeDa mixed-rendering zip (`MaiCuBeDa_Annotations_Mixed.zip`) and metadata in `data/`, then fetch the HeiCuBeDa meshes and renderings for the wedge tablets only:

```bash
python analysis/make_split.py data/maicubeda_data/translitmetadata.csv \
    --only data/splits/wedge_tablets.txt --ratios 0.5 0.25 0.25 -o data/splits/wedges
python analysis/make_split.py data/maicubeda_data/translitmetadata.csv --keep data/splits/wedges
python analysis/fetch_heicubeda.py --images
```

**3. Align each mesh with its renderings:**

```bash
python analysis/align_mesh.py
```

**4. Make training patches:**

```bash
python analysis/make_patches.py out_edge_w3dge -o patches
```

Training, prediction and scoring code is still to come.

## Running on Savio

Code comes from GitHub; data stays in Savio scratch and is never committed.

1. Clone the repository on Savio and create a conda environment named `tokenworks` with the packages from Setup.
2. Fill in `YOUR_ACCOUNT` and `YOUR_USERNAME` in `scripts/savio_generate.sh`, then submit it from the repository root:

```bash
sbatch scripts/savio_generate.sh
```

It generates the tablets into `/global/scratch/users/YOUR_USERNAME/tokenworks/out_train`, checks them, and writes training patches to `.../patches_train`. Training jobs read the patches from there.

3. Copy the real data (`data/` with the MaiCuBeDa zip and the HeiCuBeDa meshes) to the same scratch folder for evaluation, or fetch it again on Savio with `fetch_heicubeda.py`.

## Analysis scripts

| Script | What it does |
| --- | --- |
| `check_tablets.py` | Size, point spacing, wedges per face, and wedge ids with no labeled region |
| `count_overlaps.py` | Pairs of wedges whose impressions touch |
| `wedge_shapes.py` | Length, width and depth of every wedge; compares two datasets |
| `layout_preview.py` | Where a config puts the writing, without carving |
| `make_patches.py` | Cuts tablets into fixed-size training patches |
| `make_split.py` | Train / dev / test split by tablet |
| `fetch_heicubeda.py` | Downloads only the needed tablets from the HeiCuBeDa zips |
| `align_mesh.py` | Projects meshes into their renderings and checks the alignment |

## Future work

- Fine-tune on real labels, to separate the effect of 3D from synthetic-only training.
- Compare 3D and 2D on synthetic tablets by how much the writing bends with the surface.
- Snap hand-drawn polygons to the mesh geometry.
- Impression order of overlapping wedges, using W3Dge step-by-step scans.
- Unlabeled tablets from other collections, such as the Sulaymaniyah Museum scans.

## License

GNU GPL v3, as the original SynTab; see [LICENSE](LICENSE). The datasets carry their own licenses.
