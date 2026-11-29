"""Isolated desktop inbox and unchanged proposal-only tool surface."""
from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from backend import chatgpt_draft_proposal_mcp as gateway
from backend.services import studio_draft_approval as approvals
from backend.services import studio_draft_create as drafts
from backend.storage.db import get_db
from scripts.studio_proposal_review_gui import ReviewInbox


SOURCE = "import pandas as pd\n\ndef signals(df):\n    return pd.Series(0, index=df.index)\n"


@pytest.fixture
def inbox(tmp_path, monkeypatch):
    generated = tmp_path / "generated"
    generated.mkdir()
    monkeypatch.setattr(drafts, "STRATEGY_DIR", generated)
    return ReviewInbox()


def test_proposal_only_until_independent_callback(inbox, tmp_path):
    receipt = inbox.submit("new_draft", SOURCE)
    assert receipt["status"] == "pending"
    assert "source" not in receipt
    assert not list((tmp_path / "generated").iterdir())
    item = inbox.current()
    assert item.candidate.canonical_bytes == SOURCE.encode()
    assert item.candidate.source_sha256 == receipt["source_sha256"]
    with get_db() as db:
        assert db.execute("SELECT COUNT(*) FROM strategy_lifecycles").fetchone()[0] == 0
    result = inbox.save_reviewed(item)  # simulate independent local callback
    assert result["saved"] is True
    assert result["stage"] == "draft"
    assert (tmp_path / "generated" / "new_draft.py").read_bytes() == SOURCE.encode()
    assert inbox.current() is None
    with pytest.raises(approvals.DraftApprovalError, match="review_no_longer_pending"):
        inbox.save_reviewed(item)


def test_busy_and_wrong_snapshot_cannot_replace_or_save(inbox, tmp_path):
    inbox.submit("first", SOURCE)
    item = inbox.current()
    with pytest.raises(ValueError, match="review_window_busy"):
        inbox.submit("second", SOURCE)
    with pytest.raises(approvals.DraftApprovalError, match="review_no_longer_pending"):
        inbox.save_reviewed(replace(item))
    assert inbox.current() is item
    assert not list((tmp_path / "generated").iterdir())


@pytest.mark.parametrize("action", ["discard", "expire", "close"])
def test_discard_expiry_close_block_stale_review(inbox, tmp_path, monkeypatch, action):
    inbox.submit("first", SOURCE)
    item = inbox.current()
    if action == "discard":
        inbox.discard(item)
    elif action == "expire":
        monkeypatch.setattr(approvals, "_now", lambda: item.expires_at_epoch)
    else:
        inbox.close()
        with pytest.raises(ValueError, match="review_window_closed"):
            inbox.submit("second", SOURCE)
    assert inbox.current() is None
    with pytest.raises(approvals.DraftApprovalError, match="review_no_longer_pending"):
        inbox.save_reviewed(item)
    assert not list((tmp_path / "generated").iterdir())


def test_create_only_preserves_existing_file(inbox, tmp_path):
    existing = tmp_path / "generated" / "first.py"
    existing.write_bytes(b"existing")
    inbox.submit("first", SOURCE)
    with pytest.raises(drafts.DraftCreateError, match="strategy_name_already_exists"):
        inbox.save_reviewed(inbox.current())
    assert existing.read_bytes() == b"existing"
    assert inbox.current() is None


def test_source_with_hidden_controls_rejected(inbox):
    with pytest.raises(ValueError, match="source_display_controls"):
        inbox.submit("first", SOURCE + "# hidden \u202e\n")
    assert inbox.current() is None


def test_gui_mcp_inventory_still_proposal_only(inbox):
    server = gateway.create_server(inbox.submit)
    tools = asyncio.run(server.list_tools())
    assert {tool.name for tool in tools} == {"propose_studio_draft_for_review"}
    assert set(tools[0].input_schema["properties"]) == {"strategy", "source"}
    assert isinstance(gateway.create_app("a" * 64, proposal_handler=inbox.submit), gateway._TokenGate)
