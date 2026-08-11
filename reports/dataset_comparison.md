# Dataset Leakage Fix & Bins Detector Rebuild — Final Report

## 1. Dataset before

- `datasets/auv_props_v1/`: 11,649 real images (train 8,436 / val 1,259 / test 1,554) + 400
  synthetic composites merged into train (total train 8,836).
- Classes: gate, buoy, bins, torpedo_board.
- Real `bins`: 22 instances total (8 val, 14 test, **0 train**), all from one beaverauv video
  segment. Real `torpedo_board`: 159 instances (28 train, 101 val, 30 test).
- Synthetic (`bins_torpedo_v1`): 270 bins + 262 torpedo_board instances in train, generated
  by compositing real crops onto real backgrounds.
- **Known leakage (confirmed, not assumed)**: `scripts/augment_underwater.py` v1 pulled
  compositing crops from beaverauv XML annotations regardless of split, and pooled
  background frames from train **and val and test**. Since these composites were merged
  into train only, train images were built from val/test pixel content.

## 2. Leakage found — exact mechanism

- `collect_real_crops()` (v1) read every beaverauv bins/torpedo_board bounding box
  regardless of the box's source image's split.
- `collect_background_pool()` (v1) pooled prop-free background frames `for split in
  ("train","val","test")`.
- Concretely: all 13 real bins-containing source images are in val (8) or test (5) — **zero
  in train** — yet v1's synthetic crops were drawn from all 13. Manifest data showed
  synthetic-train backgrounds sourced from train=282, test=81 (69 unique), val=37 (31
  unique) images.
- `validate_dataset.py` (v1) could not catch this: its exact-hash check doesn't match
  pixel-modified composites, and its group-leakage check treats every synthetic image as
  one opaque group, never tracing back to original source images.

## 3. New data sources evaluated

Per user direction, no new bins video/imagery was sourced this round. One candidate was
evaluated:

| Source | License | Images | Bins-relevant? | Verdict |
|---|---|---|---|---|
| COU (Common Objects Underwater), arXiv 2502.20651, UMN | Open-source (per paper) | ~10K, 24 classes | **No** — classes are marine debris/dive-gear (scissors, plastic cup, bottle, goggles, flipper, ROV, dive weight, etc.), no bin/crate/container prop | Not usable for `bins`. Real, general-purpose underwater dataset, but wrong domain — not force-fit. |

No other public dataset with an annotated RoboSub `bins` class beyond the one already in
this repo (beaverauv_transdec) was found via search.

## 4. Label quality audit

All 22 real `bins` instances visualized and inspected (`reports/bins_label_qc/`,
`reports/bins_failure_diagnosis.md`). **Labels are correctly tight and consistently
placed** — annotation quality is not the problem. Visual inspection confirms the real
failure mode: `bins` is a low-contrast object nearly camouflaged against the sandy pool
floor, in the same scenes as a bright high-contrast `torpedo_board` panel the model
confuses it for (matches `reports/failure_analysis.md`'s false-positive pattern).

## 5. The fix

- `scripts/augment_underwater.py` v2: `collect_real_crops()` and `collect_background_pool()`
  now take `allowed_split="train"` and are restricted accordingly. Every generated image
  records `crop_source_stems`/`crop_source_split`/`background_source_split` in
  `manifest.json` for mechanical verification.
- `scripts/prepare_dataset.py`: added the previously-missing `--include-synthetic` merge
  step (v1's on-disk synthetic merge had no corresponding code — a real reproducibility
  gap, now fixed). `merge_synthetic()` refuses to merge a synthetic set whose manifest
  doesn't declare train-only provenance.
- `scripts/validate_dataset.py`: added near-duplicate detection (perceptual hash,
  threshold 6) and synthetic-provenance verification (checks every train synthetic image's
  manifest declares `crop_source_split=="train"` and `background_source_split=="train"`).

**Consequence discovered during the fix, not assumed beforehand**: with train-only
sourcing, **zero real bins crops are available** for compositing (all 22 real bins
instances are in val/test). `torpedo_board` still had 28 real train crops available, so
`bins_torpedo_v2` (400 images) ended up torpedo_board-only — bins gets **no synthetic
signal either**, real or fabricated, this round.

## 6. Dataset after

```text
datasets/auv_props_v2/           (real train/val/test identical to v1 — already leak-free
                                   at that layer, confirmed by re-running the split logic)
  train: 8,436 real + 400 synthetic (torpedo_board only) = 8,836
  val:   1,259 (unchanged)
  test:  1,554 (unchanged)

datasets/auv_props_v2_realonly/  same real split, zero synthetic (Experiment A dataset)

Bins instances: train=0 (real) + 0 (synthetic) = 0 | val=8 | test=14
Torpedo_board:  train=28 (real) + 400 (synthetic, train-only sourced) = 428 | val=101 | test=30
```

## 7. Leakage validation

| Check | v1 (before) | v2 (after) |
|---|---|---|
| Exact duplicates (cross-split) | PASS (0) | PASS (0) |
| Near duplicates (phash≤6, cross-split) | **FAIL (890 pairs)** | **FAIL (716 pairs)** |
| Cross-video/source-group leakage | PASS (0) | PASS (0) |
| Synthetic provenance leakage | **FAIL (1 violation: bins_torpedo_v1 not train-only)** | **PASS (0 violations)** |

**The specific leak this task targeted (synthetic provenance) is fixed and verified.**

**Separate, pre-existing issue found by the new near-dup check, out of this task's scope**:
716–890 near-duplicate image pairs cross train/val/test, from two mechanisms unrelated to
synthetic data: (a) the beaverauv/robocats numeric-ID "block of 100" pseudo-scene grouping
breaks at block boundaries (e.g. frame 299 in one block, frame 300 in the next, assigned to
different splits despite being visually near-identical), and (b) Duke's dataset has
multiple video files that are actually the same physical rig/session (e.g.
`pool-test-mar-25-buoy-custom-1-1` vs `-1-2`), which the video-id grouping heuristic treats
as independent. **Verified this does NOT touch bins or torpedo_board** (0 near-dup pairs
among rare-class images specifically) — it's confined to gate/buoy background frames, and
it predates this session (present equally in v1 and v2, since the real split logic is
unchanged). Flagged as a follow-up: fixing it requires a union-find merge pass over near-dup
pairs before split assignment, which risks further shrinking the already-tiny val/test rare-
class counts and wasn't undertaken here to avoid uncontrolled scope expansion on a single-
session task.

## 8. Model results — old (leaked) vs new (clean)

Three checkpoints, same held-out test split (1,554 images, untouched by any of this):

| Class | Old (v1, leaked) AP50 | A: real-only AP50 | B: real+clean-synthetic AP50 |
|---|---:|---:|---:|
| gate | 0.836 | 0.835 | 0.778 |
| buoy | 0.993 | 0.990 | 0.988 |
| bins | 0.019 | **0.000** | **0.000** |
| torpedo_board | 0.801 | **0.821** | 0.661 |
| **mAP50 (all)** | 0.662 | 0.662 | 0.607 |

Full precision/recall/mAP50-95 in `reports/evaluation_report_v2_real_only.md` and
`reports/evaluation_report_v2_clean_synthetic.md`; old baseline preserved unmodified in
`reports/evaluation_report.md`.

**gate/buoy**: essentially unchanged from the old baseline in Experiment A (both trained on
identical real gate/buoy data) — confirms the leakage fix didn't regress the classes it
wasn't supposed to touch. Experiment B shows gate dropping to 0.778 despite gate/buoy train
data being identical to Experiment A — most plausibly training-run variance (different
early-stopping epoch: B stopped at epoch 34/best-19, A ran the full 40; single-seed runs,
not averaged) amplified by class-imbalance effects from adding 400 synthetic torpedo_board
images, rather than a genuine causal effect of clean synthetic data on gate features. Not
fully isolated in this task (would need repeated seeds to separate signal from noise) —
noted honestly rather than explained away.

**torpedo_board — a genuine, notable finding**: Experiment A (real-only, 28 real train
instances, zero synthetic) scores *higher* (0.821) than the leaked v1 baseline (0.801,
which had 262 synthetic instances built partly from leaked val/test content) and clearly
higher than Experiment B (0.661, 428 instances, but train-only sourced leak-free synthetic
this time). **Adding leak-free synthetic torpedo_board data did not help, and in this
single run, measurably hurt.** This directly supports `reports/failure_analysis.md`'s
existing hypothesis that torpedo_board's strong AP50 across all three runs is driven by the
prop's high intrinsic visual distinctiveness, not by synthetic data volume — and is a
concrete instance of "more synthetic data ≠ better," consistent with the standing project
rule to verify rather than assume ML interventions help.

**bins**: exactly 0.000 AP50 in both new experiments — the honest number once leakage is
removed. The old 0.019 was not a conservative estimate of a hard-but-real signal; it was
the product of the model partially memorizing leaked val/test content, and even that
produced an unusable detector. Zero train signal (real or synthetic) now exists for this
class in this dataset.

## 9. Bins failure diagnosis (see `reports/bins_failure_diagnosis.md` for full detail)

```text
Primary failure:   Near-total lack of real visual diversity — all 22 real instances from one
                    video segment, and (after fixing leakage) zero of them usable as train
                    signal at all.
Secondary failure: Low intrinsic visual salience — a low-contrast object against a
                    similarly-colored background, in scenes containing a high-contrast
                    torpedo board the model preferentially detects instead.
Evidence:           Direct visual inspection of all real bins instances (labels correctly
                    tight — rules out annotation quality); 0/0/0 bins metrics in both clean
                    retrains; consistent false-positive pattern against torpedo_board
                    documented previously and unchanged here.
Recommended
intervention:       Source new, independently-recorded real bins imagery. No labeling,
                    hyperparameter, or synthetic-compositing intervention available within
                    this dataset can fix a near-total absence of real train examples.
```

## 10. Recommendation

> **Bins is still not reliable enough — it is currently undetectable (0.000 AP50), and no
> intervention available in this dataset (relabeling, re-tuning, or synthetic compositing)
> can fix that. The next step must be sourcing new, independently-recorded real bins
> footage** (different videos/teams/pools, per the standing project memory) — there is no
> shortcut around a near-total absence of real training examples.

For the other three classes: **`training/v2_real_only/weights/best.pt` (Experiment A) is
the recommended new baseline** — it matches or exceeds the old leaked baseline on gate/buoy/
torpedo_board, is trained on a verifiably leak-free dataset (`auv_props_v2_realonly`), and
is simpler (no synthetic data pipeline dependency) than Experiment B, which underperformed
it in this run. `models/best.pt` (the old v1 baseline) was **not overwritten** — both are
preserved for comparison; promoting `v2_real_only` to `models/` is a follow-up decision, not
done automatically here.

## 11. Reproducibility

```text
Raw sources (datasets/raw/*, 4 sources, licenses in original dataset_report.md)
    → scripts/prepare_dataset.py --out auv_props_v2
        (scene/video-grouped, per-source-stratified split; real train/val/test)
    → scripts/augment_underwater.py --n-images 400
        (train-only crop+background sourcing; writes datasets/synthetic/bins_torpedo_v2/
         + manifest.json with provenance)
    → scripts/prepare_dataset.py --out auv_props_v2 --include-synthetic \
        datasets/synthetic/bins_torpedo_v2
        (merges synthetic into TRAIN only; refuses if manifest isn't train-only)
    → scripts/validate_dataset.py --dataset auv_props_v2
        (gate: must show 0 synthetic-provenance violations before training)
    → scripts/train.py --data datasets/auv_props_v2/data.yaml --workers 1 --batch 8 \
        --run-name <name>
    → scripts/evaluate.py --weights training/<name>/weights/best.pt \
        --data datasets/auv_props_v2/data.yaml --split test
```

Every step above is now a real, runnable script — no manual/undocumented steps remain (the
v1 synthetic-merge gap is fixed). `models/`, `training/v1_stratified/`, and the original
`reports/evaluation_report.md`/`reports/evaluation_plots/` were preserved unmodified
throughout (one accidental overwrite during evaluation mid-task was caught and restored
from this session's own record of the original values — flagging that `scripts/
evaluate.py` writes to a hardcoded `reports/evaluation_report.md` path and should take a
`--report-name` argument as a small follow-up to prevent recurrence).
