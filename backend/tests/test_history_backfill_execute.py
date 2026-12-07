"""Synthetic batch tests; no real provider, credentials or runtime cache."""
import json
import sqlite3

import pytest

from scripts import research_history_backfill_execute as batch
from scripts import research_history_backfill_plan as planner
from scripts import research_provider_history_store as history
from scripts import research_ctrader_history_range as probe


def receipt(start, end, *, account=123, sid=456, empty=False):
    count = (history.utc(end)-history.utc(start))//history.STEP
    rows = [] if empty else [[start, 1.0, 2.0, 1.0, 2.0, 1]]
    return dict(schema=history.SCHEMA, provider="ctrader_open_api", account_type="demo",
                account_id=account, provider_symbol_id=sid, symbol="US30", timeframe="M5",
                broker_title=None, response_symbol_id_present=True,
                provider_has_more_supported=False, provider_has_more=None,
                requested_start_utc=start, requested_end_exclusive_utc=end,
                fetched_at_utc="2026-12-06T12:00:00+00:00",
                nominal_calendar_slots=count, observed_bars=len(rows),
                unobserved_nominal_slots=count-len(rows),
                first_bar_utc=start if rows else None, last_bar_utc=start if rows else None,
                data_sha256=history.digest(history.canonical(rows)), rows=rows,
                coverage_verified=False, session_calendar_verified=False)


@pytest.fixture
def env(tmp_path, monkeypatch):
    directory = tmp_path / "history"
    directory.mkdir()
    output = directory / "receipts"
    output.mkdir()
    anchor = directory / "anchor.json"
    store = directory / "history.sqlite3"
    data = receipt("2026-10-19T00:00:00+00:00", "2026-10-20T00:00:00+00:00")
    raw = history.canonical(data)
    anchor.write_bytes(raw)
    sha = history.digest(raw)
    history.import_receipt(store, data, raw)
    plan = planner.make_plan(anchor, sha, store)
    session = object()
    identity = (object(), 456, None)
    connections, calls = [], []

    def connect(account, symbol):
        connections.append((account, symbol))
        return session

    def request(ctd, account, symbol, start, end, *, expected_identity):
        assert ctd is session and expected_identity == identity
        assert (account, symbol) == (123, "US30")
        calls.append((start, end))
        return receipt(start.isoformat(), end.isoformat(), empty=len(calls) == 2)

    monkeypatch.setattr(probe, "_connect_demo", connect)
    monkeypatch.setattr(probe, "_demo_identity", lambda *args: identity)
    monkeypatch.setattr(probe, "_request_once", request)
    monkeypatch.setattr(batch.time, "sleep", lambda _: None)
    return dict(anchor=anchor, sha=sha, store=store, output=output, plan=plan,
                connections=connections, calls=calls, request=request)


def execute(env, *, max_windows=3, authorized=True, plan_sha=None):
    return batch.execute(env["anchor"], env["sha"], env["store"], env["output"],
                         plan_sha or env["plan"]["plan_sha256"], max_windows,
                         authorized=authorized)


def counts(env):
    with sqlite3.connect(env["store"]) as db:
        return tuple(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                     for table in ("scopes", "receipts", "bars", "receipt_bars"))


def test_batch_import_progress_and_empty(env, capsys):
    before = env["anchor"].read_bytes()
    result = execute(env)
    assert len(env["connections"]) == 1 and len(env["calls"]) == 3
    assert result["completed_windows"] == 3 and result["pending_windows"] == 11
    assert result["observed_bars"] == result["inserted_bars"] == 2
    assert result["empty_receipts"] == 1 and not result["coverage_verified"]
    assert counts(env) == (1, 4, 3, 3)
    assert len(list(env["output"].glob("*.json"))) == 3
    events = [json.loads(line)["event"] for line in capsys.readouterr().out.splitlines()]
    assert events == ["batch_started"] + ["receipt_published", "window_imported"]*3
    assert env["anchor"].read_bytes() == before
    assert not env["store"].with_name(env["store"].name + ".backfill.lock").exists()
    assert planner.make_plan(env["anchor"], env["sha"], env["store"])["plan_sha256"] == result["final_plan_sha256"]
    with pytest.raises(history.ImportDenied, match="stale_or_unapproved_plan"):
        execute(env)
    assert len(env["connections"]) == 1


def test_opt_in_limit_and_stale_plan_before_connection(env):
    for kwargs, code in [
        ({"authorized": False}, "explicit_demo"),
        ({"max_windows": 15}, "invalid_batch_window_limit"),
        ({"plan_sha": "0"*64}, "stale_or_unapproved_plan"),
    ]:
        with pytest.raises(history.ImportDenied, match=code):
            execute(env, **kwargs)
    assert env["connections"] == env["calls"] == []
    assert counts(env) == (1, 1, 1, 1)


def test_output_collision_preflight(env):
    sha = env["sha"][:16]
    path = env["output"] / f"backfill-{sha}-20261017T0000Z-20261018T0000Z.json"
    path.write_bytes(b"existing")
    with pytest.raises(probe.HistoryProbeError, match="receipt_path_already_exists"):
        execute(env)
    assert path.read_bytes() == b"existing"
    assert env["connections"] == []


def test_wrong_provider_instrument_before_request(env, monkeypatch):
    monkeypatch.setattr(probe, "_demo_identity", lambda *args: (object(), 999, None))
    with pytest.raises(history.ImportDenied, match="provider_instrument_changed"):
        execute(env)
    assert not env["calls"]
    assert counts(env) == (1, 1, 1, 1)


def test_stop_on_second_provider_failure(env, monkeypatch):
    original = env["request"]
    def fail_second(*args, **kwargs):
        if env["calls"]:
            raise probe.HistoryProbeError("provider_request_failed")
        return original(*args, **kwargs)
    monkeypatch.setattr(probe, "_request_once", fail_second)
    with pytest.raises(probe.HistoryProbeError, match="provider_request_failed"):
        execute(env)
    assert counts(env) == (1, 2, 2, 2)
    assert len(list(env["output"].glob("*.json"))) == 1


def test_preserve_valid_receipt_if_import_fails(env, monkeypatch):
    def fail(*args):
        raise history.ImportDenied("observation_conflict")
    monkeypatch.setattr(history, "import_receipt", fail)
    with pytest.raises(history.ImportDenied, match="observation_conflict"):
        execute(env)
    assert counts(env) == (1, 1, 1, 1)
    assert len(env["calls"]) == 1
    path, = env["output"].glob("*.json")
    history.load_receipt(path, history.digest(path.read_bytes()))
    with pytest.raises(probe.HistoryProbeError, match="receipt_path_already_exists"):
        execute(env)
    assert len(env["connections"]) == 1


def test_reject_wrong_response_scope(env, monkeypatch):
    original = env["request"]
    def wrong(*args, **kwargs):
        data = original(*args, **kwargs)
        data["account_id"] = 999
        return data
    monkeypatch.setattr(probe, "_request_once", wrong)
    with pytest.raises(history.ImportDenied, match="acquired_scope_mismatch"):
        execute(env)
    assert not list(env["output"].glob("*.json"))
    assert counts(env) == (1, 1, 1, 1)


def test_existing_lock_denies_connection(env):
    lock = env["store"].with_name(env["store"].name + ".backfill.lock")
    lock.write_text("existing")
    with pytest.raises(history.ImportDenied, match="backfill_lock_exists"):
        execute(env)
    assert lock.read_text() == "existing"
    assert not env["connections"]


def test_full_remaining_batch(env):
    result = execute(env, max_windows=14)
    assert result["completed_windows"] == 14
    assert result["pending_windows"] == 0
    assert len(env["connections"]) == 1 and len(env["calls"]) == 14
    assert counts(env) == (1, 15, 14, 14)
    assert not result["session_calendar_verified"]
