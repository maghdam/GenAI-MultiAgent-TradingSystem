"""Synthetic offline imports; never call a broker or modify the runtime cache."""
import json
import sqlite3

import pytest

from scripts import research_provider_history_store as store


@pytest.fixture
def paths(tmp_path):
    directory = tmp_path / "history"
    directory.mkdir()
    return directory / "receipt.json", directory / "history.sqlite3"


def receipt(**changes):
    data = dict(schema=store.SCHEMA, provider="ctrader_open_api", account_type="demo",
                account_id=123, provider_symbol_id=456, broker_title=None,
                symbol="US30", timeframe="M5", response_symbol_id_present=True,
                provider_has_more_supported=False, provider_has_more=None,
                coverage_verified=False, session_calendar_verified=False,
                requested_start_utc="2026-10-19T00:00:00+00:00",
                requested_end_exclusive_utc="2026-10-19T00:15:00+00:00",
                fetched_at_utc="2026-12-06T12:00:00+00:00",
                rows=[["2026-10-19T00:05:00+00:00", 40001.0, 40003.0, 40000.0, 40002.0, 10]])
    data.update(changes)
    rows = data["rows"]
    data.update(nominal_calendar_slots=3, observed_bars=len(rows),
                unobserved_nominal_slots=3-len(rows),
                first_bar_utc=rows[0][0] if rows else None,
                last_bar_utc=rows[-1][0] if rows else None,
                data_sha256=store.digest(store.canonical(rows)))
    return data


def write(path, data):
    raw = store.canonical(data)
    path.write_bytes(raw)
    return store.digest(raw)


def run(paths, data, capsys):
    path, db = paths
    sha = write(path, data)
    status = store.main(["--receipt", str(path), "--store", str(db),
                         "--expected-receipt-sha256", sha, "--import-receipt"])
    out = capsys.readouterr()
    return status, json.loads(out.out) if status == 0 else out.err


def counts(path):
    with sqlite3.connect(path) as db:
        return tuple(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                     for table in ("scopes", "receipts", "bars", "receipt_bars"))


def test_unknown_broker_and_exact_replay(paths, capsys):
    data = receipt()
    status, result = run(paths, data, capsys)
    assert status == 0 and result["inserted_bars"] == 1
    assert result["broker_identity_known"] is False
    assert result["coverage_verified"] is False
    raw = paths[0].read_bytes()
    status, result = run(paths, data, capsys)
    assert status == 0 and result["inserted_bars"] == 0
    assert result["receipt_already_present"] is True
    assert paths[0].read_bytes() == raw
    assert counts(paths[1]) == (1, 1, 1, 1)
    with sqlite3.connect(paths[1]) as db:
        assert db.execute("SELECT raw, broker_title FROM receipts").fetchone() == (raw, None)


def test_overlap_and_scope_isolation(paths, capsys):
    assert run(paths, receipt(), capsys)[0] == 0
    status, result = run(paths, receipt(fetched_at_utc="2026-12-06T13:00:00+00:00"), capsys)
    assert status == 0 and result["existing_bars"] == 1
    assert run(paths, receipt(account_id=124), capsys)[0] == 0
    assert run(paths, receipt(provider_symbol_id=457), capsys)[0] == 0
    assert counts(paths[1]) == (3, 4, 3, 4)


def test_conflicting_overlap_rolls_back_new_rows_and_receipt(paths, capsys):
    assert run(paths, receipt(), capsys)[0] == 0
    rows = [["2026-10-19T00:00:00+00:00", 1.0, 2.0, 1.0, 2.0, 1],
            ["2026-10-19T00:05:00+00:00", 1.0, 2.0, 1.0, 2.0, 1]]
    status, error = run(paths, receipt(rows=rows), capsys)
    assert status == 2 and "observation_conflict" in error
    assert counts(paths[1]) == (1, 1, 1, 1)


@pytest.mark.parametrize("changes,code", [
    ({"symbol": "OTHER"}, "scope_symbol_conflict"),
    ({"broker_title": "Other"}, "scope_broker_metadata_conflict"),
])
def test_scope_metadata_conflicts(paths, capsys, changes, code):
    assert run(paths, receipt(broker_title="Synthetic"), capsys)[0] == 0
    status, error = run(paths, receipt(**changes), capsys)
    assert status == 2 and code in error
    assert counts(paths[1]) == (1, 1, 1, 1)


@pytest.mark.parametrize("field,value", [
    ("account_type", "live"), ("account_id", True), ("provider_symbol_id", 0),
    ("data_sha256", "0"*64), ("coverage_verified", True),
    ("provider_has_more", True), ("observed_bars", 2),
    ("first_bar_utc", None), ("rows", [["2026-10-19T00:01:00+00:00", 1.0, 2.0, 1.0, 2.0, 1]]),
])
def test_invalid_receipt_no_store(paths, capsys, field, value):
    data = receipt()
    data[field] = value
    assert run(paths, data, capsys)[0] == 2
    assert not paths[1].exists()


def test_full_hash_pin_and_opt_in(paths, capsys):
    path, db = paths
    sha = write(path, receipt())
    args = ["--receipt", str(path), "--store", str(db), "--expected-receipt-sha256", sha]
    assert store.main(args) == 2
    assert not db.exists()
    write(path, receipt(account_id=124))  # valid rows, changed identity
    assert store.main(args + ["--import-receipt"]) == 2
    assert not db.exists()
    assert "receipt_hash_mismatch" in capsys.readouterr().err


def test_unrelated_database_untouched(paths, capsys):
    with sqlite3.connect(paths[1]) as db:
        db.execute("CREATE TABLE market_bars (id INTEGER)")
        db.execute("INSERT INTO market_bars VALUES (42)")
    raw = paths[1].read_bytes()
    status, error = run(paths, receipt(), capsys)
    assert status == 2 and "unrecognized_history_store" in error
    assert paths[1].read_bytes() == raw


def test_empty_receipt_preserves_observation_only(paths, capsys):
    status, result = run(paths, receipt(rows=[]), capsys)
    assert status == 0 and result["observed_bars"] == 0
    assert result["coverage_verified"] is False
    assert counts(paths[1]) == (1, 1, 0, 0)


def test_replay_does_not_repair_missing_link(paths, capsys):
    assert run(paths, receipt(), capsys)[0] == 0
    with sqlite3.connect(paths[1]) as db:
        db.execute("DELETE FROM receipt_bars")
    status, error = run(paths, receipt(), capsys)
    assert status == 2 and "stored_receipt_links_conflict" in error
    assert counts(paths[1]) == (1, 1, 1, 0)


def m15_receipt():
    data = receipt(timeframe="M15", rows=[
        ["2026-10-19T00:00:00+00:00", 40001.0, 40003.0, 40000.0, 40002.0, 10]
    ])
    data.update(nominal_calendar_slots=1, unobserved_nominal_slots=0)
    return data


def run_m15(paths, data, capsys, *, expected_timeframe="M15"):
    path, db = paths
    sha = write(path, data)
    args = ["--receipt", str(path), "--store", str(db),
            "--expected-receipt-sha256", sha, "--import-receipt"]
    if expected_timeframe is not None:
        args.extend(["--timeframe", expected_timeframe])
    status = store.main(args)
    out = capsys.readouterr()
    return status, json.loads(out.out) if status == 0 else out.err


def test_m15_scope_reopens_and_replays_without_touching_m5(paths, capsys):
    # Identical provider/account/instrument scope except timeframe.
    assert run(paths, receipt(), capsys)[0] == 0
    status, result = run_m15(paths, m15_receipt(), capsys)
    assert status == 0 and result["inserted_bars"] == 1
    status, result = run_m15(paths, m15_receipt(), capsys)
    assert status == 0 and result["receipt_already_present"] is True
    assert counts(paths[1]) == (2, 2, 2, 2)
    with sqlite3.connect(paths[1]) as db:
        assert db.execute("SELECT timeframe FROM scopes ORDER BY timeframe").fetchall() == [
            ("M15",), ("M5",)
        ]
        for timeframe, raw, sha in db.execute(
            "SELECT s.timeframe, r.raw, r.sha256 FROM receipts r JOIN scopes s ON r.scope_id=s.id"
        ):
            data, _ = store.validate_receipt_bytes(raw, sha, timeframe=timeframe)
            assert data["timeframe"] == timeframe


def test_m15_requires_explicit_selection_and_preserves_default_m5(paths, capsys):
    assert run_m15(paths, m15_receipt(), capsys, expected_timeframe=None)[0] == 2
    assert not paths[1].exists()
    assert run_m15(paths, receipt(), capsys)[0] == 2
    assert not paths[1].exists()
    raw = store.canonical(m15_receipt())
    with pytest.raises(store.ImportDenied, match="unsupported_receipt_identity"):
        store.validate_receipt_bytes(raw, store.digest(raw))
    assert run(paths, receipt(), capsys)[0] == 0


@pytest.mark.parametrize("field,value", [
    ("requested_start_utc", "2026-10-19T00:05:00+00:00"),
    ("requested_end_exclusive_utc", "2026-10-19T00:10:00+00:00"),
    ("fetched_at_utc", "2026-10-19T00:10:00+00:00"),
    ("nominal_calendar_slots", 3),
    ("timeframe", "M30"),
    ("provider_has_more", True),
])
def test_invalid_m15_receipt_rejected_before_store(paths, capsys, field, value):
    data = m15_receipt()
    data[field] = value
    assert run_m15(paths, data, capsys)[0] == 2
    assert not paths[1].exists()


@pytest.mark.parametrize("stamp", [
    "2026-10-19T00:05:00+00:00",
    "2026-10-19T00:15:00+00:00",
])
def test_m15_row_alignment_and_exclusive_end(paths, capsys, stamp):
    data = m15_receipt()
    data["rows"][0][0] = stamp
    data["first_bar_utc"] = data["last_bar_utc"] = stamp
    data["data_sha256"] = store.digest(store.canonical(data["rows"]))
    assert run_m15(paths, data, capsys)[0] == 2
    assert not paths[1].exists()


def test_m15_conflicting_overlap_preserves_store(paths, capsys):
    assert run_m15(paths, m15_receipt(), capsys)[0] == 0
    data = m15_receipt()
    data["rows"][0][-1] += 1
    data["data_sha256"] = store.digest(store.canonical(data["rows"]))
    status, error = run_m15(paths, data, capsys)
    assert status == 2 and "observation_conflict" in error
    assert counts(paths[1]) == (1, 1, 1, 1)
