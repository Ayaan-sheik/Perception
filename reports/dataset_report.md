# Dataset Report — `auv_props_v1`

## Classes and terminology

RoboSub's current (2025 Team Handbook) competition props are: the **Gate**, colored
**Buoys**/glyphs (the "Collecting Data" and buoy-hit tasks), the **Bins** (marker drop
task), and a **Torpedo Board** with two firing openings. The task brief's original class
list used "flares" for the buoy-style prop; the actual RoboSub/AUV terminology (per the
official Team Handbook and every public prop dataset found) is **buoy**, not flare, so the
dataset uses `buoy` — a deliberate correction to match real competition terminology.

**Final classes (v1):** `gate`, `buoy`, `bins`, `torpedo_board`.

Source: [RoboSub 2025 Team Handbook — Task Descriptions](https://robonation.gitbook.io/robosub-resources/section-3-autonomy-challenge/3.2-task-descriptions),
[5.4 Competition Specifications](https://robonation.gitbook.io/robosub-resources/section-5-rules-and-requirements/5.4-competition-specifications).

## Data sources (all real — no synthetic images in the base merge)

| Source | Type | License | Images | Relevant classes present |
|---|---|---|---|---|
| [beaverauv/robosub_transdec_dataset](https://github.com/beaverauv/robosub_transdec_dataset) | Real, RoboSub TRANSDEC pool footage | MIT | 1,713 | gate, buoy, **bins**, **torpedo_board** |
| [Roboflow: duke-robotics-club-2023/robosub-2023](https://universe.roboflow.com/duke-robotics-club-2023/robosub-2023) (v1 "Interim" export) | Real pool-test video frames | CC BY 4.0 | 8,060 | gate, buoy |
| [Roboflow: robocats-mcupa/robosub-2024](https://universe.roboflow.com/robocats-mcupa/robosub-2024) | Real | Public Domain | 1,370 | gate, buoy |
| [Roboflow: robosub-2022/robosub-2022-dataset](https://universe.roboflow.com/robosub-2022/robosub-2022-dataset) | Real | CC BY 4.0 | 106 | gate |

`auv-project/underwater-gate-sample` was identified but its Roboflow API version lookup
failed (`Version number 1 is not found`); not pursued further since gate is already the
best-covered class.

Acquired via `scripts/download_data.py` (GitHub clone for beaverauv; Roboflow API for the
rest, using a user-supplied Roboflow API key stored in `.env`, gitignored).

## Assembly and split methodology (`scripts/prepare_dataset.py`)

All four sources were merged and their class taxonomies remapped onto the 4 target classes
(e.g. `buoy_red`/`green_bouy`/`buoy_abydos_taurus` → `buoy`; `torpedo_hole`/
`torpedo_target`/`torpedo_cover` → `torpedo_board`; non-target classes like `channel`,
`object_pickup/dropoff` were dropped). Full mapping: `scripts/prepare_dataset.py::CLASS_MAP`.

**Split is by scene/source group, not by frame**, to avoid adjacent-frame/near-duplicate
leakage across splits:

- Duke filenames encode the source video (`<video-id>_mov_frame_NNNNN`) → grouped by video.
- RoboSub-2022 filenames encode a source prefix (`2020-frameNNN`, `2021-11-13-gate_...`) →
  grouped by that prefix.
- beaverauv and Robocats filenames are bare sequential numeric IDs with no recorded video
  grouping metadata — binned into blocks of 100 consecutive IDs as a **documented
  approximation** (nearby IDs are very likely temporally adjacent frames from one capture
  session), not verified ground truth.

**Two-level stratification** (`assign_splits`):
1. Groups containing any `bins`/`torpedo_board` instance (rare — one source only) are
   split separately, round-robined one-per-split, so those classes get *some*
   representation in every split.
2. All remaining groups are stratified **per source dataset** (duke2023, robocats2024,
   robosub2022, beaverauv), each ratio-split independently, then merged.

**Why (2) was added — a real failure found and fixed, not a hypothetical concern:** the
first version of this dataset split all non-rare groups with one global shuffle. That
passed the leakage validator (no group crossed a split) but still produced a **domain
mismatch**: Duke's gate images (glyph-style gates: Abydos/Earth symbols) landed almost
entirely in `test` (975/1,776 test gate boxes) while `train` ended up almost entirely
PVC-pipe-style gates from the other three sources (only 3 Duke images in train). Since
`gate` merges visually distinct real gate designs under one label, the model trained on
one design and was evaluated almost exclusively on another — gate mAP50 came out at
**0.003** on that split (see `reports/failure_analysis.md` for the full diagnosis). Adding
per-source stratification fixed the imbalance (test gate boxes: 1,776 → 228, now
proportionate to train) without touching the leakage guarantee.

`scripts/validate_dataset.py` confirms **zero source groups appear in more than one split**
and zero exact-duplicate images cross a split boundary.

## Resulting dataset (after the stratification fix)

| Split | Images | gate boxes | buoy boxes | bins boxes | torpedo_board boxes |
|---|---|---|---|---|---|
| train | 8,436 | 2,673 | 19,719 | 0 | 28 |
| val | 1,259 | 34 | 2,971 | 8 | 101 |
| test | 1,554 | 228 | 4,640 | 14 | 30 |

Plus synthetic (see below), merged into **train only**.

## Synthetic data (`scripts/augment_underwater.py`) — compositing, not placeholders

`bins` has **zero** real train instances and only 22 instances total across the entire real
corpus; `torpedo_board` has only 159, all from one source. Real data alone cannot teach
these classes.

Per the project's rule against training on arbitrary/invented shapes: the synthetic
generator crops the **real, human-annotated** bins/torpedo_board bounding boxes out of the
beaverauv source photos (genuine prop photography) and composites them — randomized
position/scale/±12° rotation/soft-feathered edges — onto real underwater background frames
pulled from *other* sources/videos that contain no annotated prop. Mild, realistic-range
underwater degradation (red-channel attenuation, contrast reduction, brightness jitter,
occasional blur/noise/haze veil) is applied afterward. This is still synthetic — the
object *placement* and *background pairing* never occurred in reality — but the object
pixels are real prop photography, not hand-built geometry. Manifest:
`datasets/synthetic/bins_torpedo_v1/manifest.json`.

400 synthetic images generated, merged into **`train` only** (never `val`/`test` — keeping
evaluation honest against real-only data). See `reports/failure_analysis.md` for whether
this measurably helped.

## Known limitations (stated honestly)

1. **`bins` has zero real training instances** — entirely dependent on the 400 synthetic
   composites for train-time signal; real `bins` supervision exists only in val/test (22
   real instances total). A confident `bins` mAP claim is not supportable from this
   dataset alone.
2. **`torpedo_board`** real data is thin (159 instances, one source) and collapses three
   visually distinct sub-parts (hole/target/cover) into one label.
3. **Scene-grouping for beaverauv/Robocats is a heuristic** (block-of-100 numeric IDs), not
   verified per-video ground truth.
4. **`gate` merges visually distinct real gate designs** (Duke's glyph gates vs. PVC-pipe
   gates from other sources) under one label — real diversity, but not one consistent
   object; see the stratification note above for how this bit us once already.
5. This is a **real, small-to-medium, imbalanced dataset** — not large enough to support a
   confident mAP50 ≥ 0.80 claim across all 4 classes, particularly `bins`. See
   `reports/evaluation_report.md` for actual measured numbers.
6. No real ZED 2i / actual-AUV footage anywhere in v1 — all real data is third-party
   RoboSub teams' pool-test footage. `prepare_dataset.py`'s source-merge structure supports
   adding a `real_zed2i` source the same way once available.

Sample annotated images per split are in `reports/dataset_samples/{train,val,test}/`
(`scripts/visualize_dataset.py`) — spot-checked manually, box alignment and class
remapping look correct.

Note: the table in "Resulting dataset" above is real-data-only (pre-synthetic-merge); the
Validation section below reflects the final dataset actually used for training, i.e. real
data + the 400 synthetic bins/torpedo_board composites merged into `train`.

## Validation (scripts/validate_dataset.py)

- Image counts: {'train': 8836, 'val': 1259, 'test': 1554}
- Corrupt images: 0
- Missing labels: 0
- Invalid annotation lines: 0
- Cross-split exact-duplicate images: 0
- Source groups leaking across splits: 0
- Class counts per split: {'train': {'gate': 2673, 'buoy': 19719, 'bins': 270, 'torpedo_board': 262}, 'val': {'gate': 34, 'buoy': 2971, 'bins': 8, 'torpedo_board': 101}, 'test': {'gate': 228, 'buoy': 4640, 'bins': 14, 'torpedo_board': 30}}
- Result: PASS
