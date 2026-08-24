"""Bins truthfulness regression test.

Per project rule: this must NOT assert that bins AP50 stays at exactly 0.000 (that would
lock bad performance in as a target). Instead it guards against evaluation/reporting
silently dropping bins from the record — the actual failure mode this project has hit
before was a leaked, inflated bins number (0.019) being reported as if it meant something,
not bins being absent from the table.

See reports/model_registry.md and reports/bins_data_plan.md for the underlying data-
scarcity issue (22 real instances, 0 in train) this test does not attempt to fix.
"""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

CANONICAL_EVAL_REPORT = ROOT / "reports" / "evaluation_report_v2_real_only.md"
DATASET = "auv_props_v2_realonly"


def test_canonical_eval_report_includes_bins():
    assert CANONICAL_EVAL_REPORT.exists(), (
        f"{CANONICAL_EVAL_REPORT} missing — bins-inclusive eval report must exist and be "
        "committed, not regenerated silently without bins in the per-class table"
    )
    text = CANONICAL_EVAL_REPORT.read_text()
    match = re.search(r"\|\s*bins\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", text)
    assert match, "bins row missing from per-class AP table — evaluation must not omit it"
    ap50 = float(match.group(1))
    assert 0.0 <= ap50 <= 1.0, f"bins AP50 out of range: {ap50}"


def test_dataset_manifest_reports_real_bins_train_count():
    validate_dataset = pytest.importorskip("validate_dataset")
    DS = ROOT / "datasets" / DATASET
    lbl_dir = DS / "labels" / "train"
    assert lbl_dir.exists(), f"{lbl_dir} missing"

    bins_class_idx = validate_dataset.CLASSES.index("bins")
    bins_train_instances = 0
    for lbl_path in lbl_dir.glob("*.txt"):
        for line in lbl_path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5 and int(parts[0]) == bins_class_idx:
                bins_train_instances += 1

    # Known, documented current state (reports/dataset_comparison.md): 0 real bins
    # instances in train. This assertion exists to make that number visible and
    # machine-checked, not to declare it acceptable — a future real-data collection pass
    # (reports/bins_data_plan.md) is expected to change it, and this test should be
    # updated to reflect the new true count when that happens, not left silently stale.
    assert bins_train_instances == 0, (
        f"bins train instance count changed to {bins_train_instances} — update this test's "
        "expected value to match the new verified count, do not just delete the assertion"
    )
