# Failure Analysis — `v1_stratified`

Test-split results (`reports/evaluation_report.md`):

| class | AP50 | AP50-95 | precision | recall | test instances |
|---|---|---|---|---|---|
| gate | 0.836 | 0.499 | 0.814 | 0.769 | 228 |
| buoy | 0.993 | 0.734 | 0.988 | 0.958 | 4,640 |
| bins | **0.019** | 0.004 | 0.196 | 0.071 | 14 |
| torpedo_board | 0.801 | 0.560 | 0.872 | 0.683 | 30 |

## 1. `gate`: fixed by a real diagnosis, not tuning

**Symptom (first training run):** gate mAP50 = 0.003 despite gate having the *most* real
training instances of any class besides buoy.

**Root cause:** the dataset's first scene-based split (grouped correctly to prevent frame
leakage) still let one global shuffle put 975/1,776 test-split gate boxes from Duke's
dataset (glyph-style gates — Abydos/Earth symbols) while train ended up with only 3 Duke
images and was otherwise ~all PVC-pipe-style gates from beaverauv/Robocats/RoboSub-2022.
`gate` merges visually distinct real designs under one label; the split accidentally made
train and test almost disjoint *by design*, not just by scene.

**Fix:** `scripts/prepare_dataset.py::assign_splits` now stratifies the non-rare groups
**per source dataset** in addition to the existing scene-grouping, so every source
contributes proportionally to train/val/test. Test gate boxes went from 1,776 (nearly all
Duke) to 228 (proportionate across sources). Gate mAP50 went from 0.003 to 0.836 on the
retrained model — same architecture, same hyperparameters, only the split changed. This is
the single highest-leverage fix made during this project.

**Residual limitation:** `gate` still spans two genuinely different physical designs under
one label. 0.836 AP50 is good but the model may still generalize unevenly between the two
designs — not decomposed further here since RoboSub's actual current gate design is a
separate matter from either (see `reports/dataset_report.md` limitations).

## 2. `buoy`: strong (AP50 0.993)

By far the best-represented class (19,719 train boxes across all 4 sources, in both visual
styles/colors). Performance here is a reasonable proxy for what this pipeline can do given
adequate real data — not a ceiling on the architecture.

## 3. `bins`: still fails — synthetic compositing was not enough

**Symptom:** AP50 = 0.019, essentially non-functional. Visual inspection
(`reports/failure_cases/bins_*.jpg`) shows the model at low confidence (~0.13) predicting a
bins box that is roughly in the right image region but with poor localization (spanning
most of the frame rather than tightly bounding the object), and in the same scene throwing
multiple confident **false positive `torpedo_board`** detections on background pool-tile
texture that isn't a torpedo board at all.

**Why the synthetic data didn't fix it:** 400 synthetic composites (real bins/torpedo crops
pasted onto real backgrounds) were added to train, bringing `bins` from 0 to 270 synthetic
train instances. That was evidently not enough:
- All 22 real `bins` instances (and thus all real crops used as compositing source
  material) come from a *single* short video segment (beaverauv block 5) — so even the
  400 synthetic composites are visual variations on very few underlying real bins photos.
  There is close to zero true visual diversity for this class in this dataset, real or
  synthetic.
- 270 synthetic instances is still small next to buoy's ~19.7k, and unlike buoy, bins has
  *zero* real train instances to anchor the synthetic ones against.

**This is a data problem, not (as far as this analysis can tell) a fixable
hyperparameter/architecture problem.** More synthetic images from the *same* handful of
source crops would very likely plateau, not keep improving — real recommendation is more
real bins photography (see `reports/dataset_report.md` / final report "what's next").

## 4. `torpedo_board`: unexpectedly solid (AP50 0.801) despite thin real data

Only 159 real instances, one source, plus 262 synthetic composites in train — yet AP50 is
good. Likely explanation: the torpedo board/hole/target/cover sub-parts are visually
distinctive (geometric, high-contrast against open water) compared to bins (a low-contrast
object photographed against a similarly-colored pool floor in the one available video),
making it an easier detection target even with less data. This is consistent with the
false-positive pattern above — the model appears to have learned "high-contrast rectangular
shape in this general area" as much as it learned the specific torpedo board appearance.

## What was tried and what's next

- **Tried and confirmed effective:** per-source split stratification (fixed gate).
- **Tried, only partially effective:** compositing synthetic data for bins/torpedo_board
  (torpedo_board came out fine, but that's more likely due to its higher intrinsic
  visual distinctiveness than the synthetic data specifically; bins did not improve to a
  usable level).
- **Not tried in this pass** (documented as next steps, not silently skipped): sourcing
  additional real bins imagery from another dataset/team, since the underlying constraint
  is a near-total lack of real bins visual diversity — no amount of further compositing
  from the same ~9 real bins photos is likely to resolve that. See the final report's
  "What should be done next" section.
