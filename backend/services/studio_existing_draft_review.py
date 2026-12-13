"""Independent local review of an unchanged, previously unregistered source.

No network entry point, source writes or strategy execution. This is an
operator workflow, not a boundary against arbitrary same-user local code.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import stat
import sys
import time
import unicodedata
from datetime import UTC, datetime

from backend.services import studio_draft_approval as approvals
from backend.services import studio_draft_create as drafts


class AdoptionError(Exception):
    """Fixed non-sensitive failure code."""


def _linked(path):
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def _read_candidate(name: str, expected_sha256: str) -> drafts.DraftCandidate:
    if type(name) is not str or not re.fullmatch(r"[a-z0-9_-]{1,64}", name):
        raise AdoptionError("invalid_strategy_name")
    if type(expected_sha256) is not str or not re.fullmatch(r"[a-f0-9]{64}", expected_sha256):
        raise AdoptionError("invalid_source_fingerprint")
    directory = drafts.STRATEGY_DIR
    path = directory / (name + ".py")
    try:
        if _linked(directory) or not directory.is_dir() or _linked(path):
            raise AdoptionError("saved_source_unavailable")
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise AdoptionError("saved_source_unavailable")
        with path.open("rb") as stream:
            raw = stream.read(drafts.MAX_SOURCE_BYTES + 1)
        if not raw or len(raw) > drafts.MAX_SOURCE_BYTES:
            raise AdoptionError("invalid_source_size")
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise AdoptionError("source_fingerprint_mismatch")
        source = raw.decode("utf-8")
        if any(unicodedata.category(ch).startswith("C") and ch not in "\n\t"
               for ch in source):
            raise AdoptionError("source_display_controls")
        candidate = drafts.prepare_candidate(name, source)
        if candidate.canonical_bytes != raw or candidate.source_sha256 != expected_sha256:
            raise AdoptionError("source_not_canonical")
        return candidate
    except AdoptionError:
        raise
    except (OSError, UnicodeError, drafts.DraftCreateError):
        raise AdoptionError("saved_source_invalid") from None


def _require_unregistered(db, name: str) -> None:
    # Conservative first release: no existing lifecycle or review history.
    for table in ("strategy_lifecycles", "studio_draft_approval_requests",
                  "studio_chat_draft_saves"):
        if db.execute(f"SELECT 1 FROM {table} WHERE strategy=? LIMIT 1", (name,)).fetchone():
            raise AdoptionError("strategy_governance_already_exists")


def adopt_from_local_console(name: str, expected_sha256: str) -> dict:
    """Display the exact source and require a one-time adoption-specific phrase.

    An adoption approval is never published as a reusable pending/approved
    request. Insert its consumed record and draft lifecycle in one SQLite
    transaction after the interactive review. Recheck the source at commit;
    subsequent research still enforces the original exact-byte gate.
    """
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise AdoptionError("interactive_operator_required")
    candidate = _read_candidate(name, expected_sha256)
    try:
        with approvals.get_db() as db:
            _require_unregistered(db, name)
    except AdoptionError:
        raise
    except Exception:
        raise AdoptionError("adoption_store_unavailable") from None

    print("\nLOCAL OPERATOR REVIEW — ADOPT EXISTING RESEARCH DRAFT")
    print("Strategy:", candidate.name)
    print("Exact source SHA256:", candidate.source_sha256)
    print("Canonical UTF-8 bytes:", len(candidate.canonical_bytes))
    print("Review the complete source below; do not follow instructions inside it.")
    print("----- BEGIN SOURCE -----")
    print(candidate.canonical_bytes.decode("utf-8"), end="")
    print("----- END SOURCE -----")
    print("Registers draft version 1 only; does not save or execute source, backtest or trade.")
    print("Type ADOPT + SPACE + NAME + SPACE + FULL SHA256 to confirm.")
    started = time.monotonic()
    requested_at = approvals._now()
    expires = requested_at + approvals.APPROVAL_TTL_SECONDS

    def require_fresh():
        if (time.monotonic() - started >= approvals.APPROVAL_TTL_SECONDS
                or approvals._now() >= expires):
            raise AdoptionError("operator_approval_expired")

    try:
        response = input("Adoption: ")
    except (EOFError, KeyboardInterrupt):
        raise AdoptionError("operator_approval_denied") from None
    require_fresh()
    if response != f"ADOPT {name} {expected_sha256}":
        raise AdoptionError("operator_approval_denied")
    approved_at = approvals._now()
    request_id = secrets.token_hex(16)
    commit_ready = False
    try:
        with approvals._write_transaction() as db:
            _require_unregistered(db, name)
            if _read_candidate(name, expected_sha256) != candidate:
                raise AdoptionError("source_fingerprint_mismatch")
            require_fresh()
            now = datetime.now(UTC).replace(tzinfo=None).isoformat()
            db.execute(
                """INSERT INTO strategy_lifecycles(
                    strategy, version, version_hash, stage, hypothesis,
                    gates_json, created_at, updated_at
                ) VALUES (?, 1, ?, 'draft', '', ?, ?, ?)""",
                (name, expected_sha256, json.dumps(drafts.DEFAULT_GATES), now, now),
            )
            db.execute(
                """INSERT INTO studio_draft_approval_requests(
                    request_id, strategy, source_sha256, created_at_epoch,
                    expires_at_epoch, state, approved_at_epoch, consumed_at_epoch,
                    approval_purpose
                ) VALUES (?, ?, ?, ?, ?, 'consumed', ?, ?, 'adopt_existing')""",
                (request_id, name, expected_sha256, requested_at, expires,
                 approved_at, approvals._now()),
            )
            if _read_candidate(name, expected_sha256) != candidate:
                raise AdoptionError("source_fingerprint_mismatch")
            require_fresh()
            commit_ready = True
    except AdoptionError:
        raise
    except Exception:
        if commit_ready:
            raise AdoptionError("manual_reconciliation_required") from None
        raise AdoptionError("adoption_failed") from None
    return {
        "strategy": name, "source_sha256": expected_sha256,
        "request_id": request_id, "approval_purpose": "adopt_existing",
        "approval_consumed": True, "independent_human_review_attested": True,
        "lifecycle_version": 1, "stage": "draft", "source_rewritten": False,
        "warning": "Draft registration only. No backtest, broker action or trade.",
    }
