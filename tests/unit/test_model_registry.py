"""Registry/deployment-drift guard.

The actual regression this project hit: `models/best.pt` silently pointed at a
leakage-affected checkpoint while `reports/model_registry.md` recommended a different one
(see the "Superseded finding" section there). This test makes that drift impossible to miss
again — it independently hashes `models/best.pt` and asserts it matches the SHA256 the
registry documents as the active model, rather than trusting either file on its own.
"""

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
REGISTRY = ROOT / "reports" / "model_registry.md"
ACTIVE_MODEL = ROOT / "models" / "best.pt"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _registry_active_sha256() -> str:
    text = REGISTRY.read_text()
    section = text.split("## ACTIVE MODEL", 1)[1].split("## Superseded", 1)[0]
    match = re.search(r"SHA256\(models/best\.pt\):\s*\n\s*([0-9a-f]{64})", section)
    assert match, "could not find models/best.pt SHA256 in the ACTIVE MODEL section of model_registry.md"
    return match.group(1)


def test_registry_documents_an_active_model_hash():
    assert REGISTRY.exists(), f"{REGISTRY} missing"
    assert _registry_active_sha256()


def test_deployed_checkpoint_matches_registry():
    assert ACTIVE_MODEL.exists(), f"{ACTIVE_MODEL} missing"
    actual = _sha256(ACTIVE_MODEL)
    expected = _registry_active_sha256()
    assert actual == expected, (
        f"models/best.pt (sha256 {actual}) does not match the checkpoint "
        f"reports/model_registry.md documents as ACTIVE (sha256 {expected}) — this is "
        "exactly the deployed-checkpoint-mismatch bug this test exists to catch. Either "
        "models/best.pt was replaced without updating the registry, or vice versa."
    )
