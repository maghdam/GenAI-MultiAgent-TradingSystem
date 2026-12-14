"""Existing-source adoption uses isolated test DBs and synthetic source only."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from backend.services import studio_cached_research as research
from backend.services import studio_draft_approval as approvals
from backend.services import studio_draft_create as drafts
from backend.services import studio_existing_draft_review as review
from backend.storage import db as storage
from scripts import review_existing_studio_draft as cli

NAME = "existing_reference"
SOURCE = b"import pandas as pd\n\ndef signals(df):\n    return pd.Series(0, index=df.index)\n"
HASH = hashlib.sha256(SOURCE).hexdigest()


@pytest.fixture
def saved(tmp_path, monkeypatch):
    directory = tmp_path / "generated"
    directory.mkdir()
    path = directory / (NAME + ".py")
    path.write_bytes(SOURCE)
    monkeypatch.setattr(drafts, "STRATEGY_DIR", directory)
    monkeypatch.setattr(research, "STRATEGY_DIR", directory)
    monkeypatch.setattr(research, "SETTINGS", storage.SETTINGS)
    monkeypatch.setattr(research, "run_strategy_frame_backtest",
                        lambda **kw: pytest.fail("no execution permitted"))
    return path


def tty(monkeypatch, answer=None, *, interactive=True):
    io = SimpleNamespace(
        stdin=SimpleNamespace(isatty=lambda: interactive),
        stdout=SimpleNamespace(isatty=lambda: interactive),
    )
    monkeypatch.setattr(review, "sys", io)
    monkeypatch.setattr(cli, "sys", io)
    monkeypatch.setattr("builtins.input", lambda _: answer)


def rows():
    with storage.get_db() as db:
        return tuple([dict(row) for row in db.execute(f"SELECT * FROM {table}")]
                     for table in ("strategy_lifecycles", "studio_draft_approval_requests",
                                   "studio_chat_draft_saves", "strategy_lifecycle_evidence"))


def test_adoption_preserves_file_and_unlocks_exact_source_review(saved, monkeypatch, capsys):
    tty(monkeypatch, f"ADOPT {NAME} {HASH}")
    before = saved.stat()
    with pytest.raises(research.ResearchBlocked, match="matching_draft_lifecycle_required"):
        research.get_studio_research_source(NAME, HASH)
    assert cli.main(["--strategy", NAME, "--source-sha256", HASH]) == 0
    out = capsys.readouterr().out
    assert SOURCE.decode() in out and HASH in out and "ADOPT" in out
    life, approval, chat, evidence = rows()
    assert len(life) == len(approval) == 1
    assert not chat and not evidence
    assert life[0]["stage"] == "draft" and life[0]["version"] == 1
    assert life[0]["version_hash"] == HASH
    assert approval[0]["state"] == "consumed"
    assert approval[0]["approval_purpose"] == "adopt_existing"
    assert approval[0]["source_sha256"] == HASH
    assert approval[0]["approved_at_epoch"] <= approval[0]["consumed_at_epoch"]
    assert saved.read_bytes() == SOURCE and saved.stat().st_mtime_ns == before.st_mtime_ns
    result = research.get_studio_research_source(NAME, HASH)
    assert result["source"].encode() == SOURCE
    assert result["independent_human_review_attested"] is True
    with storage.get_db() as db:
        assert research._draft_provenance(db, NAME, HASH) == (1, "independent_local_review")
    with pytest.raises(approvals.DraftApprovalError, match="approval_not_available"):
        approvals.consume_approved_once(approval[0]["request_id"], NAME, SOURCE.decode())
    with pytest.raises(review.AdoptionError, match="strategy_governance_already_exists"):
        review.adopt_from_local_console(NAME, HASH)
    assert rows() == (life, approval, chat, evidence)
    saved.write_bytes(SOURCE.replace(b"Series(0", b"Series(1"))
    with pytest.raises(research.ResearchBlocked, match="saved_source_hash_mismatch"):
        research.get_studio_research_source(NAME, HASH)


@pytest.mark.parametrize("answer,interactive,reason", [
    ("anything", False, "interactive_operator_required"),
    ("yes", True, "operator_approval_denied"),
    (f"{NAME} {HASH}", True, "operator_approval_denied"),
    (f"ADOPT {NAME} {'0'*64}", True, "operator_approval_denied"),
])
def test_denied_review_creates_no_governance(saved, monkeypatch, answer, interactive, reason):
    tty(monkeypatch, answer, interactive=interactive)
    with pytest.raises(review.AdoptionError, match=reason):
        review.adopt_from_local_console(NAME, HASH)
    assert rows() == ([], [], [], [])
    assert saved.read_bytes() == SOURCE


def test_noninteractive_cli_rejected(saved, monkeypatch, capsys):
    tty(monkeypatch, interactive=False)
    assert cli.main(["--strategy", NAME, "--source-sha256", HASH]) == 2
    assert "interactive_operator_required" in capsys.readouterr().out
    assert rows() == ([], [], [], [])


@pytest.mark.parametrize("name,digest", [
    ("../escape", HASH), ("name.py", HASH), ("UPPER", HASH),
    (NAME, "0"*64), (NAME, HASH.upper()), ("missing", HASH),
])
def test_invalid_request_never_prompts_or_writes(saved, monkeypatch, name, digest):
    tty(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("must not prompt"))
    with pytest.raises(review.AdoptionError):
        review.adopt_from_local_console(name, digest)
    assert rows() == ([], [], [], [])


@pytest.mark.parametrize("raw", [
    SOURCE.replace(b"\n", b"\r\n"), b"\xef\xbb\xbf"+SOURCE, SOURCE+b"\n",
    SOURCE+b"# hidden \xe2\x80\xae\n", b"import os\ndef signals(df):\n    return 0\n",
    b"#"+b"x"*drafts.MAX_SOURCE_BYTES, b"\xff", b"",
])
def test_exact_hash_not_enough_for_invalid_source(saved, monkeypatch, raw):
    saved.write_bytes(raw)
    tty(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("must not prompt"))
    with pytest.raises(review.AdoptionError):
        review.adopt_from_local_console(NAME, hashlib.sha256(raw).hexdigest())
    assert rows() == ([], [], [], []) and saved.read_bytes() == raw


def test_linked_source_rejected(saved, monkeypatch):
    tty(monkeypatch)
    monkeypatch.setattr(review, "_linked", lambda path: path == saved)
    with pytest.raises(review.AdoptionError, match="saved_source_unavailable"):
        review.adopt_from_local_console(NAME, HASH)
    assert rows() == ([], [], [], [])


def test_source_change_during_review_denies(saved, monkeypatch):
    tty(monkeypatch)
    def answer(_):
        saved.write_bytes(SOURCE+b"# changed\n")
        return f"ADOPT {NAME} {HASH}"
    monkeypatch.setattr("builtins.input", answer)
    with pytest.raises(review.AdoptionError, match="source_fingerprint_mismatch"):
        review.adopt_from_local_console(NAME, HASH)
    assert rows() == ([], [], [], [])


def test_expired_prompt_denies(saved, monkeypatch):
    tty(monkeypatch, f"ADOPT {NAME} {HASH}")
    monkeypatch.setattr(review, "time", SimpleNamespace(monotonic=iter([0, 120]).__next__))
    with pytest.raises(review.AdoptionError, match="operator_approval_expired"):
        review.adopt_from_local_console(NAME, HASH)
    assert rows() == ([], [], [], [])


def test_conflicting_legacy_approval_is_not_reused(saved, monkeypatch):
    tty(monkeypatch)
    approvals.request_draft_approval(NAME, SOURCE.decode())
    before = rows()
    assert before[1][0]["approval_purpose"] == "create_new"
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("must not prompt"))
    with pytest.raises(review.AdoptionError, match="strategy_governance_already_exists"):
        review.adopt_from_local_console(NAME, HASH)
    assert rows() == before


def test_lifecycle_created_during_review_is_not_modified(saved, monkeypatch):
    tty(monkeypatch)
    def answer(_):
        with storage.get_db() as db:
            db.execute("""INSERT INTO strategy_lifecycles(
                strategy, version, version_hash, stage, hypothesis, gates_json, created_at, updated_at
                ) VALUES (?, 1, ?, 'draft', '', '{}', '2026-01-01', '2026-01-01')""", (NAME, HASH))
            db.commit()
        return f"ADOPT {NAME} {HASH}"
    monkeypatch.setattr("builtins.input", answer)
    with pytest.raises(review.AdoptionError, match="strategy_governance_already_exists"):
        review.adopt_from_local_console(NAME, HASH)
    life, approval, chat, evidence = rows()
    assert len(life) == 1 and not approval and not chat and not evidence


def test_approval_insert_failure_rolls_back_lifecycle(saved, monkeypatch):
    tty(monkeypatch, f"ADOPT {NAME} {HASH}")
    with storage.get_db() as db:
        db.execute("""CREATE TRIGGER reject_adoption BEFORE INSERT ON studio_draft_approval_requests
                      BEGIN SELECT RAISE(ABORT, 'injected failure'); END""")
        db.commit()
    with pytest.raises(review.AdoptionError, match="adoption_failed"):
        review.adopt_from_local_console(NAME, HASH)
    assert rows() == ([], [], [], [])
    assert saved.read_bytes() == SOURCE


def test_late_source_change_rolls_back_both_rows(saved, monkeypatch):
    tty(monkeypatch, f"ADOPT {NAME} {HASH}")
    original = review._read_candidate
    calls = []
    def read(*args):
        calls.append(1)
        if len(calls) == 3:
            saved.write_bytes(SOURCE+b"# changed late\n")
        return original(*args)
    monkeypatch.setattr(review, "_read_candidate", read)
    with pytest.raises(review.AdoptionError, match="source_fingerprint_mismatch"):
        review.adopt_from_local_console(NAME, HASH)
    assert rows() == ([], [], [], [])


def test_legacy_ledger_migration_preserves_existing_row():
    with storage.get_db() as db:
        db.execute("DROP TABLE studio_draft_approval_requests")
        db.execute("""CREATE TABLE studio_draft_approval_requests(
            request_id TEXT PRIMARY KEY, strategy TEXT NOT NULL, source_sha256 TEXT NOT NULL,
            created_at_epoch INTEGER NOT NULL, expires_at_epoch INTEGER NOT NULL,
            state TEXT NOT NULL, approved_at_epoch INTEGER, consumed_at_epoch INTEGER)""")
        db.execute("INSERT INTO studio_draft_approval_requests VALUES (?, ?, ?, 1, 2, 'consumed', 1, 1)",
                   ("a"*32, NAME, HASH))
        db.commit()
    storage.init_db()
    storage.init_db()
    row = rows()[1][0]
    assert row["approval_purpose"] == "create_new"
    assert row["state"] == "consumed" and row["source_sha256"] == HASH


def test_create_new_consumer_rejects_adoption_purpose_even_if_approved(saved):
    # Such a row is never emitted by the adoption workflow; test separation
    # independently from the consumed-state guard.
    req = approvals.request_draft_approval(NAME, SOURCE.decode())
    with storage.get_db() as db:
        db.execute("""UPDATE studio_draft_approval_requests
                      SET state='approved', approval_purpose='adopt_existing'
                      WHERE request_id=?""", (req["request_id"],))
        db.commit()
    before = rows()
    with pytest.raises(approvals.DraftApprovalError, match="approval_not_available"):
        approvals.consume_approved_once(req["request_id"], NAME, SOURCE.decode())
    assert rows() == before


def test_reference_is_eligible_for_canonical_review(monkeypatch):
    from pathlib import Path

    directory = Path(__file__).resolve().parents[1] / "strategies_generated"
    monkeypatch.setattr(drafts, "STRATEGY_DIR", directory)
    candidate = review._read_candidate(
        "us500_ny_orb_m15_v1",
        "77f6b978e19754e92c0ece72576f04a0ff38e1b5a7db7c1b0dffcf5afb70b633",
    )
    assert len(candidate.canonical_bytes) == 2320
    assert rows() == ([], [], [], [])
