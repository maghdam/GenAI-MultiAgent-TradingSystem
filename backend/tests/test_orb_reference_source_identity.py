"""Pin the tracked ORB reference's exact bytes across Git checkouts."""
import hashlib
from pathlib import Path

import pytest

from backend.services import studio_cached_research as research
from backend.services.strategy_lifecycle import source_hash

NAME = "us500_ny_orb_m15_v1"
EXPECTED = "77f6b978e19754e92c0ece72576f04a0ff38e1b5a7db7c1b0dffcf5afb70b633"
SOURCE = Path(__file__).resolve().parents[1] / "strategies_generated" / (NAME + ".py")


def test_tracked_reference_has_canonical_checkout_bytes(monkeypatch):
    raw = SOURCE.read_bytes()
    assert len(raw) == 2320
    assert b"\r" not in raw
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert hashlib.sha256(raw).hexdigest() == EXPECTED
    assert source_hash(raw.decode("utf-8")) == EXPECTED
    monkeypatch.setattr(research, "STRATEGY_DIR", SOURCE.parent)
    assert research._read_saved_source(NAME, EXPECTED).encode("utf-8") == raw


@pytest.mark.parametrize("representation", ["crlf", "bom", "tamper"])
def test_authentication_does_not_silently_normalize_changed_bytes(
    tmp_path, monkeypatch, representation
):
    raw = SOURCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED
    changed = {
        "crlf": raw.replace(b"\n", b"\r\n"),
        "bom": b"\xef\xbb\xbf" + raw,
        "tamper": raw.replace(b"position = 1.0", b"position = 2.0", 1),
    }[representation]
    assert changed != raw
    (tmp_path / (NAME + ".py")).write_bytes(changed)
    monkeypatch.setattr(research, "STRATEGY_DIR", tmp_path)
    with pytest.raises(research.ResearchBlocked, match="saved_source_hash_mismatch"):
        research._read_saved_source(NAME, EXPECTED)
    assert (tmp_path / (NAME + ".py")).read_bytes() == changed
