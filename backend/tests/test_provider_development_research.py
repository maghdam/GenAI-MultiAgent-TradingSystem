"""Synthetic offline provider development benchmark; no real data or broker."""
from datetime import timedelta
import json
import sqlite3

import pytest

from scripts import research_provider_development as research
from scripts import research_history_backfill_plan as planner
from scripts import research_provider_history_store as history


def bars(start, count, base=100.0):
    return [[(start+i*history.STEP).isoformat(), base+i, base+i+2.0,
             base+i-1.0, base+i+1.0, 1] for i in range(count)]


def test_next_open_and_boundary_cost():
    rows = bars(planner.GAP_START, 3)
    result = research.simulate(rows, 1, 2)
    # First eligible signal at second close; enter at third open, exit third close.
    units = .1/102
    expected = (units*(103-102) - units*(102+103)*research.COST)*100
    assert result["return_pct"] == pytest.approx(expected)
    assert result["closed_trades"] == result["modeled_boundary_exits"] == 1


def test_gap_resets_no_cross_gap_signal():
    start = planner.GAP_START
    rows = bars(start, 2) + bars(start+timedelta(days=2), 2, 900.0)
    result = research.simulate(rows, 1, 2)
    assert result["closed_trades"] == 0 and result["return_pct"] == 0
    assert research.diagnose(rows)["contiguous_runs"] == 2


def test_gap_liquidation_compounds_independent_runs():
    start = planner.GAP_START
    a, b = bars(start, 10), bars(start+timedelta(days=2), 10, 1000.0)
    ra, rb = research.simulate(a, 1, 2), research.simulate(b, 1, 2)
    both = research.simulate(a+b, 1, 2)
    assert both["closed_trades"] == 2
    assert both["return_pct"] == pytest.approx(
        ((1+ra["return_pct"]/100)*(1+rb["return_pct"]/100)-1)*100)


def test_selection_never_uses_validation(monkeypatch):
    rows = bars(planner.GAP_START, 1000)
    calls = []
    def fake(data, fast, slow):
        calls.append((len(data), fast, slow))
        return {"return_pct": fast+slow, "max_drawdown_pct": -1, "closed_trades": 20}
    monkeypatch.setattr(research, "simulate", fake)
    result = research.research(rows, {"plan_sha256": "p", "nominal_slots": 3916})
    assert calls[:4] == [(700, *pair) for pair in research.GRID]
    assert calls[4:] == [(300, 21, 100)]
    assert result["decision"] == "NO TRADE"
    assert not result["legacy_holdout_used"] and not result["deployment_approved"]


def test_no_eligible_candidate():
    rows = bars(planner.GAP_START, 1000)
    result = research.research(rows, {"plan_sha256": "p", "nominal_slots": 3916})
    assert result["selected_training_candidate"] is None
    assert result["internal_validation_metrics"] is None


@pytest.fixture
def dataset(tmp_path):
    store = tmp_path/"history.sqlite3"
    anchor = tmp_path/"anchor.json"
    cursor = planner.GAP_START
    i = 0
    anchor_sha = None
    while cursor < planner.GAP_END:
        end = min(cursor.replace(hour=0, minute=0)+timedelta(days=1), planner.GAP_END)
        count = (end-cursor)//history.STEP
        rows = bars(cursor, count)
        data = dict(schema=history.SCHEMA, provider="ctrader_open_api", account_type="demo",
                    account_id=123, provider_symbol_id=456, symbol="US30", timeframe="M5",
                    broker_title=None, response_symbol_id_present=True,
                    provider_has_more_supported=False, provider_has_more=None,
                    requested_start_utc=cursor.isoformat(), requested_end_exclusive_utc=end.isoformat(),
                    fetched_at_utc="2026-12-07T12:00:00+00:00",
                    nominal_calendar_slots=count, observed_bars=count, unobserved_nominal_slots=0,
                    first_bar_utc=rows[0][0], last_bar_utc=rows[-1][0],
                    data_sha256=history.digest(history.canonical(rows)), rows=rows,
                    coverage_verified=False, session_calendar_verified=False)
        raw = history.canonical(data)
        sha = history.digest(raw)
        history.validate_receipt_bytes(raw, sha)
        history.import_receipt(store, data, raw)
        if i == 0:
            anchor.write_bytes(raw)
            anchor_sha = sha
        i += 1
        cursor = end
    plan = planner.make_plan(anchor, anchor_sha, store)
    return anchor, anchor_sha, store, plan["plan_sha256"]


def test_verified_full_dataset_read_only(dataset, capsys):
    anchor, sha, store, plan_sha = dataset
    before = anchor.read_bytes(), store.read_bytes()
    rows, plan = research.load_dataset(*dataset)
    assert len(rows) == 3916
    result = research.research(rows, plan)
    assert result == research.research(rows, plan)
    args = ["--anchor-receipt", str(anchor), "--expected-receipt-sha256", sha,
            "--store", str(store), "--expected-plan-sha256", plan_sha]
    assert research.main(args+["--run-development-benchmark"]) == 0
    assert json.loads(capsys.readouterr().out) == result
    assert (anchor.read_bytes(), store.read_bytes()) == before
    assert research.main(args) == 2


def test_wrong_plan_and_tampered_store(dataset):
    anchor, sha, store, _ = dataset
    with pytest.raises(history.ImportDenied, match="stale_or_unapproved_plan"):
        research.load_dataset(anchor, sha, store, "0"*64)
    with sqlite3.connect(store) as db:
        db.execute("UPDATE bars SET volume=2")
    with pytest.raises(history.ImportDenied, match="stored_observation_or_link_conflict"):
        research.load_dataset(*dataset)
