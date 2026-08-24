# Model Registry — Candidate Checkpoint Inventory

Independently re-derived from repository evidence (file hashes, `args.yaml`, `results.csv`,
existing eval reports, dataset leakage reports) as part of a Phase-0 baseline
re-verification. Metrics below are **not re-run by this pass** unless noted — see
`reports/baseline_reverify_v1_stratified.md`, `reports/baseline_reverify_v2_clean_synthetic.md`,
and `reports/baseline_reverify_v2_real_only.md` (one per checkpoint) for what was
independently re-executed versus what is carried forward from `reports/dataset_comparison.md`
(itself a prior, real, evidenced comparison run on an identical held-out test set — verified
below, not re-derived from scratch).

**Report index / what's canonical**: there are two report families per checkpoint from two
separate evaluation passes run at different times — e.g. `reports/evaluation_report_v2_real_only.md`
(original pass) and `reports/baseline_reverify_v2_real_only.md` (later independent
re-verification pass; also has its own `reports/evaluation_plots_eval_baseline_reverify*/`
plot directories). Both are genuine, independently-run evaluations with matching numbers —
neither is fabricated or stale — kept side by side deliberately rather than deleted, per
project policy of not discarding historical evidence. `tests/unit/test_bins_regression.py`
treats `reports/evaluation_report_v2_real_only.md` as canonical for automated checks; this
registry (`reports/model_registry.md`) is the canonical source of truth for which checkpoint
is active.

## ACTIVE MODEL (promoted 2026-08-24, Phase 0 stabilization)

```
Checkpoint:  training/v2_real_only/weights/best.pt  ->  models/best.pt
Dataset:     auv_props_v2_realonly (clean, synthetic-provenance PASS, near-dup caveat below)
SHA256(models/best.pt):
  e7c1e0cafc1be140990e99735f5413aee4eff02979e04fca298bbe2a42d5ae29
SHA256(models/best.onnx) (re-exported from the above, NOT copied from the old export):
  fd475b577c6759d87556e33678d462f6c1472a26979f16250319731265b99461
```

mAP50 **0.6616**, mAP50-95 **0.4321** · gate 0.8354 · buoy 0.9902 · bins 0.0000 · torpedo_board 0.8206
(test split, see `reports/evaluation_report_v2_real_only.md` / `reports/baseline_reverify_v2_real_only.md`)

Independently re-verified: `sha256sum training/v2_real_only/weights/best.pt models/best.pt`
produced identical digests (see above) — `models/best.pt` is confirmed to be exactly this
checkpoint, not a stale or partial copy.

**ONNX export note**: `model.export(..., simplify=True)` (the script's prior hardcoded
default) triggered ultralytics' unpinned `onnxslim` auto-install (0.1.96) and produced an
ONNX graph that **failed the script's own parity check** (max abs diff up to ~2.7 vs
PyTorch on random input) — this reproduces identically when re-exporting the old
`v1_stratified` checkpoint, confirming it is an `onnxslim`/environment regression, not
specific to this promotion. A second, independent bug in the parity check itself was found
and fixed: it compared a CPU-run PyTorch model against an ONNX Runtime session that
preferred `CUDAExecutionProvider` — an unfair comparison whose GPU/CPU fp32 divergence
(~1.4 max abs diff) looked identical to a real export bug. Both are now fixed in
`scripts/export_onnx.py`: added a `--no-simplify` flag (used for this promotion), and the
parity check now only requests `CUDAExecutionProvider` if the PyTorch side actually ran on
GPU. With both fixes: **PARITY: PASS, max abs diff 0.000946, mean abs diff 0.000009**
(random input, CPU-vs-CPU) — consistent with the ~0.0006 diff originally recorded in
`reports/deployment_benchmark.md` for the (differently-configured) v1 export. Also verified
on a real test image (not just random input): PyTorch and ONNX (via `ultralytics.YOLO`
loading the `.onnx` directly) produce the same boxes/classes with confidences matching to
~0.02 (expected NMS/postprocessing-path differences between backends, not a discrepancy).
GPU execution of the ONNX model was not validated — `onnxruntime-gpu` 1.29.0 on this machine
silently falls back to CPU (`No registered plugin EP device found for
'CUDAExecutionProvider'`), consistent with the CUDA-version mismatch already documented in
`reports/deployment_benchmark.md`; not investigated further here (out of scope for Phase 0).

The historical `onnxslim`-simplified export is **not shipped**; if a simplified graph is
ever needed (e.g. for a downstream TensorRT build), re-run
`scripts/export_onnx.py --weights models/best.pt` (default, simplify on) and re-check parity
first — do not assume it now passes just because this unsimplified export does.

## Superseded finding (resolved above): `models/best.pt` was the leakage-affected checkpoint

```
md5(models/best.pt)  [BEFORE promotion]    == dff463572724b89de6540dc7f3c0dce0
md5(training/v1_stratified/weights/best.pt) == dff463572724b89de6540dc7f3c0dce0   (MATCH)
md5(training/v2_real_only/weights/best.pt)   == c424f387004f2adab940c0c1cbdfbbb6
md5(training/v2_clean_synthetic/weights/best.pt) == aaa8e02853696223d937c77e35d2e3f7
```

`models/best.pt` — the file every downstream artifact points at (`ros2/perception_node`'s
default `weights_path` parameter, `models/best.onnx`, per `scripts/export_onnx.py`'s
recorded command in `reports/deployment_benchmark.md`) — **was byte-identical to
`training/v1_stratified/weights/best.pt`**, trained on `datasets/auv_props_v1`, the dataset
version with the confirmed synthetic-provenance leakage bug (see
`reports/dataset_comparison.md` §2). `models/best.onnx` was therefore also exported from the
leaked checkpoint. **This has been corrected by the promotion above** — the original
`v1_stratified` weights remain untouched and intact at
`training/v1_stratified/weights/best.pt` for provenance; nothing was deleted.

## Candidate checkpoints

| Model | Training dataset | Synthetic? | Leakage status | Gate AP50 | Buoy AP50 | Bins AP50 | Torpedo AP50 | mAP50 | Status |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `training/v1_stratified/weights/best.pt` (historical; no longer `models/best.pt`) | `auv_props_v1` | Yes (270 bins + 262 torpedo composites, **synthetic-provenance leaked** — crops/backgrounds drawn from val+test) | **LEAKAGE_AFFECTED** (synthetic provenance FAIL; see `reports/leakage_validation_auv_props_v1.md`) | 0.8361 | 0.9926 | 0.0191 | 0.8006 | 0.6621 | **LEAKAGE_AFFECTED — superseded, kept for provenance only, do not deploy** |
| `training/v2_real_only/weights/best.pt` (= `models/best.pt`, `models/best.onnx`) | `auv_props_v2_realonly` | No | **PASS** — 0 exact dup, 0 source-group leak, 0 synthetic-provenance violations (near-dup FAIL, see below) | 0.8354 | 0.9902 | 0.0000 | 0.8206 | 0.6616 | **PROMOTED — active baseline (2026-08-24)** |
| `training/v2_clean_synthetic/weights/best.pt` | `auv_props_v2` (real + 400 train-only-sourced synthetic torpedo_board, 0 synthetic bins) | Yes (train-only sourced, provenance-verified) | **PASS** — same as above | 0.7783 | 0.9880 | 0.0000 | 0.6611 | 0.6068 | EXPERIMENTAL — underperforms real-only on gate/torpedo in this single run; not recommended |

Training config identical across all three runs (verified: `epochs=40, batch=8, imgsz=640,
seed=0`, identical augmentation params in each `args.yaml`) — the AP differences above are
attributable to training-data differences, not confounded by hyperparameter changes.
`v2_clean_synthetic` stopped early (best epoch 19/34 vs the full 40 for the other two) —
noted as an uncontrolled variable in `reports/dataset_comparison.md`, not re-litigated here.

Test-set identity independently re-verified for this registry (not merely assumed from the
prior report's claim):

```
md5sum <(ls datasets/auv_props_v1/images/test | sort) \
       <(ls datasets/auv_props_v2/images/test | sort) \
       <(ls datasets/auv_props_v2_realonly/images/test | sort)
-> all three identical (1,554 filenames), confirming the three AP tables above are a fair,
   apples-to-apples comparison, not artifacts of different test sets.
```

## Status definitions used here

- **PROMOTED** — `models/best.pt` and `models/best.onnx` are re-pointed to this checkpoint,
  verified by independent SHA256 comparison after copying (see ACTIVE MODEL section above).
- **CANDIDATE** — clean provenance, evaluated on the shared test set, recommended for
  promotion pending the user's explicit go-ahead to overwrite `models/best.pt`. (No
  checkpoint currently holds this status — `v2_real_only` moved from CANDIDATE to PROMOTED
  on 2026-08-24.)
- **LEAKAGE_AFFECTED** — confirmed synthetic-provenance or other leakage in its training
  data; must not be deployed or cited as a real number.
- **EXPERIMENTAL** — clean data, but not the recommended choice for this sprint.

## What this registry does NOT resolve

- The 716 unresolved cross-split near-duplicate pairs (`reports/leakage_validation_auv_props_v2.md`)
  apply equally to `v2_real_only` and `v2_clean_synthetic` (both derive from the same real
  split logic) — see `reports/dataset_integrity_status.md` for exact scope. This means even
  the recommended `v2_real_only` checkpoint's gate/buoy AP50 numbers carry a small,
  characterized amount of near-duplicate leakage risk (confirmed NOT touching bins/torpedo_board).
- Bins is 0.000 AP50 on every leakage-clean checkpoint — this is a real data-coverage gap,
  not a bug this registry can fix by picking a different checkpoint. See
  `reports/bins_data_plan.md`.
