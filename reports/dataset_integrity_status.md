# Dataset Integrity Status — `auv_props_v2` / `auv_props_v2_realonly`

**Verdict: CLEAN WITH KNOWN LIMITATIONS — not VERIFIED CLEAN.**

## What is verified clean

Re-derived directly from `scripts/validate_dataset.py`'s own logic (`source_group`,
`file_hash`, `check_synthetic_provenance`) and confirmed against
`reports/leakage_validation_auv_props_v2.md`:

- **Exact-duplicate cross-split images: 0.** Byte-hash based; both `auv_props_v2` and
  `auv_props_v2_realonly` share the same real-image split (verified via identical test-set
  filename lists).
- **Source-group cross-split leakage: 0.** No `<dataset>:<group>` key appears in more than
  one of train/val/test.
- **Synthetic-provenance leakage: 0 violations** (v2 only — this is the bug that existed in
  v1 and was fixed; `bins_torpedo_v2/manifest.json` declares `crop_source_split="train"`,
  `background_source_split="train"`, and the validator confirms this holds for every
  synthetic image actually merged into train).

## What is NOT clean — unresolved near-duplicate leakage

**716 cross-split near-duplicate pairs** (perceptual hash, Hamming distance ≤ 6) exist in
`auv_props_v2` / `auv_props_v2_realonly` per `reports/leakage_validation_auv_props_v2.md`
(down from 890 in v1 — the reduction is a side effect of `bins_torpedo_v2` containing fewer
images than `bins_torpedo_v1`, not a fix to the underlying mechanism).

### Exact mechanism (verified against `scripts/prepare_dataset.py::group_for_filename`)

1. **beaverauv / robocats block-boundary leakage**: these sources have no recorded
   video-session metadata, so `prepare_dataset.py` bins sequential numeric frame IDs into
   blocks of 100 as a documented heuristic scene-group (`block = int(id) // 100`). Two
   frames that are one ID apart but straddle a block boundary (e.g. frame 299 vs. 300) are
   visually near-identical but get assigned to *different* groups, and therefore can land in
   different splits. This is a **real limitation of the grouping heuristic**, not a labeling
   bug — the underlying data has no ground-truth scene boundary to key off.
2. **Duke multi-file same-session leakage**: Duke's export has multiple video files that are
   actually the same physical recording session split across files (e.g.
   `pool-test-mar-25-buoy-custom-1-1` vs. `-1-2`). The video-id grouping heuristic
   (`group_for_filename`) treats each file as an independent group, so adjacent frames
   split across the file boundary can land in different splits.

### Scope — confirmed, not assumed

- **Does NOT touch `bins` or `torpedo_board`.** Rare-class groups are round-robined
  one-per-split by `assign_splits()` before the general stratification runs, and (per
  `reports/dataset_comparison.md` §7) 0 near-dup pairs were found among rare-class images.
  The AP50 numbers for `bins` and `torpedo_board` in `reports/model_registry.md` are not
  affected by this issue.
- **Confined to `gate`/`buoy` background frames** from beaverauv, robocats, and Duke.
  `gate` and `buoy` AP50 numbers in the registry therefore carry a small, non-zero risk of
  train/test leakage via visually-adjacent (not identical) frames — the actual magnitude of
  metric inflation this causes has not been measured (would require re-splitting and
  re-training, out of scope for this pass).
- Present identically in both `v1` and `v2` (confirms this is a pre-existing condition of
  the real-data split logic, independent of the synthetic-data leakage bug that v2 fixed).

## Split philosophy assessment

The requested target philosophy — **one physical scene/session → one split** — is
partially implemented:

- Duke and RoboSub-2022 sources: implemented correctly (filenames encode true video/session
  IDs, grouped exactly by that).
- beaverauv and Robocats sources: **approximated** by numeric-ID blocking, which is
  documented as a heuristic in `reports/dataset_report.md` itself, not silently assumed to
  be exact. This is the direct cause of the 716-pair near-dup leakage above.

Fixing this properly (per the earlier audit's suggested approach — union-find merge of
near-dup pairs into single groups before split assignment) was evaluated and intentionally
**not undertaken in this pass**, for the same reason recorded in `reports/dataset_comparison.md`:
it would further shrink already-tiny `bins`/`torpedo_board` val/test counts and constitutes
non-trivial scope expansion. It remains the correct fix and is carried forward as a
tracked follow-up, not silently dropped.

## Recommendation

Do not describe this dataset as leakage-free. Cite gate/buoy AP50 numbers with the caveat
that a small amount of near-duplicate cross-split leakage is present and unquantified.
Bins/torpedo_board numbers are unaffected by this specific issue (their failure mode is
data scarcity, not leakage — see `reports/bins_data_plan.md`).
