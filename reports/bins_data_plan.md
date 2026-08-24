# Bins Real-Data Collection Plan

## Verified current state (re-derived, not copied)

Directly counted from `datasets/auv_props_v2_realonly/labels/{train,val,test}` against
`scripts/validate_dataset.py::CLASSES` (`bins` = class index 2):

- **Real bins instances: 22 total.** 0 in train, 8 in val, 14 in test.
- All 22 come from a single beaverauv video segment (`block5`/`block7`) — one physical
  scene, one lighting condition, one camera angle range, one pool.
- Clean-checkpoint AP50 on `bins`: **0.000** on both `v2_real_only` and `v2_clean_synthetic`
  (`reports/model_registry.md`), confirming `reports/bins_failure_diagnosis.md`'s finding.
- Label quality for these 22 instances was manually audited and found correctly tight — the
  failure is not an annotation problem (`reports/bins_label_qc/`).

## Why this is a data problem, not a model problem (per standing project direction)

The visual diagnosis in `reports/bins_failure_diagnosis.md` is architecture-agnostic: bins
is a low-contrast object nearly camouflaged against a sandy pool floor, and with a **single
source scene** there is no way for any detector — regardless of architecture, hyperparameters,
or synthetic augmentation — to learn what "bins in general" looks like versus "the one bins
photographed in this one clip." No YOLO variant, hyperparameter sweep, or larger model is
recommended here; none of those change the amount of real visual diversity available.

## Collection targets (planning targets, not hard requirements)

**Recommended range: 150–300+ diverse real bins instances**, prioritizing diversity over
raw count. A larger count of near-duplicate frames from one more clip would barely move the
needle — this repeats the exact failure already diagnosed.

Diversity axes to cover, each ideally represented across **multiple separate recording
sessions** (different day/pool-fill/lighting setup, not just different clips from one
session):

- **Multiple physical bins** — different color/condition/wear if more than one unit exists,
  not just one bin reused as the sole visual instance.
- **Viewing angles**: top-down (as during a marker-drop approach), diagonal, near-side,
  far-side.
- **Approach distances**: near (large in frame, for confirm/lock behavior later),
  mid-range, far (small in frame, for early candidate detection).
- **Partial occlusion**: bins partially obscured by AUV shadow, sediment, other props, or
  frame edge cropping.
- **Lighting variation**: pool lights on/off, sunlit-surface glare, shaded areas.
- **Turbidity variation**: clear water vs. post-disturbance silty water (directly relevant —
  RoboSub pools get stirred up during runs).
- **Empty vs. occupied bins** — if the competition task distinguishes bin contents, both
  states should be represented; if not directly relevant to the `bins` class itself, note it
  as an open question for the mission/task team rather than assumed.
- **Motion blur**: frames from the AUV in active motion, not only static/hovering captures.

## Collection method

1. **Pool footage is the only real fix.** No public dataset with an annotated RoboSub
   `bins`-equivalent class was found in this session's earlier search
   (`reports/dataset_comparison.md` §3 — COU dataset checked and rejected, wrong domain).
   This should be periodically re-checked (new public underwater datasets do appear) but
   should not be treated as a near-term solution.
2. Record with the actual perception camera stack where possible (ZED 2i once integrated —
   Phase 5) so the collected imagery matches deployment-time image characteristics
   (lens distortion, color response) rather than a generic phone/GoPro capture.
3. Label with the same tight-box convention already validated as correct for the existing
   22 instances (see `reports/bins_label_qc/` for the reference standard).
4. Run new footage through `scripts/prepare_dataset.py`'s existing scene/video grouping
   logic — for a **new, single team's own recording sessions**, assign true session IDs
   (not the numeric-ID-block heuristic used for third-party beaverauv/Robocats data) so this
   new data doesn't inherit the near-duplicate leakage issue documented in
   `reports/dataset_integrity_status.md`.
5. Re-run `scripts/validate_dataset.py` and `reports/model_registry.md`'s re-evaluation
   procedure after merging — do not assume the new data fixes bins without re-measuring.

## Role of synthetic data here

Synthetic compositing (`scripts/augment_underwater.py`) may supplement real data once real
train-split bins crops exist, but **must remain train-only** (per the already-implemented
and validated provenance check) and should not be treated as a substitute for real
diversity — the existing `bins_torpedo_v1` experiment (270 synthetic bins instances, all
from the same 22 real source instances) demonstrably did not fix bins (AP50 0.019, itself
leakage-inflated, then 0.000 once leakage was removed) precisely because compositing cannot
manufacture visual diversity that doesn't exist in the source crops.

## Non-recommendations (explicitly out of scope for fixing bins)

- YOLO architecture changes (e.g. larger model variant)
- Hyperparameter sweeps
- Aggressive synthetic-only retraining without new real data
- Re-splitting real/val/test to move existing bins instances into train (would make the
  already-tiny val/test bins evaluation set statistically meaningless — noted as considered
  and rejected in `reports/dataset_comparison.md` §9)
