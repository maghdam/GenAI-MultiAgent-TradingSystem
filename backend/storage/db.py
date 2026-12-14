from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from threading import local
from typing import Iterator

from backend.config import DB_PATH, LEGACY_DB_PATH, SETTINGS


_LOCAL = local()
SQLITE_BUSY_TIMEOUT_MS = 1000


class SQLiteBusyError(RuntimeError):
    """Raised when durable SQLite persistence is temporarily unavailable."""

    retryable = True


def _is_sqlite_busy_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "database is locked" in text or "database is busy" in text or "database table is locked" in text


def _discard_connection(conn: sqlite3.Connection) -> None:
    if getattr(_LOCAL, "connection", None) is conn:
        _LOCAL.connection = None
    try:
        conn.close()
    except Exception:
        pass


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _migrate_legacy_db_if_needed(path: Path) -> None:
    if path != DB_PATH or path == LEGACY_DB_PATH or path.exists() or not LEGACY_DB_PATH.exists():
        return

    _ensure_parent(path)
    with sqlite3.connect(LEGACY_DB_PATH) as source, sqlite3.connect(path) as target:
        source.backup(target)


def _get_connection() -> sqlite3.Connection:
    conn = getattr(_LOCAL, "connection", None)
    if conn is None:
        _ensure_parent(SETTINGS.db_path)
        _migrate_legacy_db_if_needed(SETTINGS.db_path)
        timeout_sec = max(0.001, float(SQLITE_BUSY_TIMEOUT_MS) / 1000.0)
        conn = sqlite3.connect(
            SETTINGS.db_path,
            check_same_thread=False,
            timeout=timeout_sec,
        )
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {max(1, int(SQLITE_BUSY_TIMEOUT_MS))}")
        _LOCAL.connection = conn
    return conn


@contextmanager
def get_db() -> Iterator[sqlite3.Connection]:
    conn = _get_connection()
    try:
        yield conn
    except sqlite3.OperationalError as exc:
        try:
            conn.rollback()
        except Exception:
            pass
        if _is_sqlite_busy_error(exc):
            _discard_connection(conn)
            raise SQLiteBusyError(
                "SQLite persistence is busy/locked; durable state was not committed. "
                "Retry only the local persistence step after the current writer releases the database."
            ) from exc
        raise


def init_db() -> None:
    with get_db() as db:
        cur = db.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS alpaca_bracket_monitor_states (
                intent_id INTEGER PRIMARY KEY,
                classification TEXT NOT NULL,
                severity TEXT NOT NULL,
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS alpaca_bracket_monitor_watchdog_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                classification TEXT NOT NULL,
                severity TEXT NOT NULL,
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS alpaca_bracket_monitor_heartbeat (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                completed_at TEXT NOT NULL,
                status TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS alpaca_bracket_exit_sessions (
                intent_id INTEGER PRIMARY KEY,
                account_id TEXT NOT NULL,
                identity_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS alpaca_bracket_exit_actions (
                intent_id INTEGER NOT NULL,
                action_key TEXT NOT NULL,
                request_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (intent_id, action_key)
            )
        """)
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS config (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                level TEXT NOT NULL,
                code TEXT NOT NULL,
                message TEXT NOT NULL,
                details_json TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                strategy TEXT NOT NULL,
                signal TEXT NOT NULL,
                confidence REAL NOT NULL,
                entry_price REAL,
                stop_loss REAL,
                take_profit REAL,
                reasons_json TEXT NOT NULL,
                context_json TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                strategy TEXT NOT NULL,
                lifecycle_version_hash TEXT,
                direction TEXT NOT NULL,
                quantity REAL NOT NULL,
                status TEXT NOT NULL,
                entry_price REAL NOT NULL,
                current_price REAL,
                stop_loss REAL,
                take_profit REAL,
                opened_at TEXT NOT NULL,
                closed_at TEXT,
                exit_price REAL,
                realized_pnl REAL NOT NULL DEFAULT 0,
                unrealized_pnl REAL NOT NULL DEFAULT 0,
                close_reason TEXT,
                account_currency TEXT NOT NULL DEFAULT 'USD',
                cash_per_price_unit_per_lot REAL NOT NULL DEFAULT 1.0,
                instrument_spec_source TEXT NOT NULL DEFAULT 'legacy',
                broker_position_id INTEGER,
                realized_pnl_source TEXT NOT NULL DEFAULT 'paper_estimate'
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS broker_deals (
                deal_id INTEGER PRIMARY KEY,
                broker_position_id INTEGER NOT NULL,
                local_position_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                account_currency TEXT NOT NULL,
                execution_price REAL NOT NULL,
                execution_at TEXT NOT NULL,
                closed_volume_api REAL NOT NULL,
                closed_volume_lots REAL,
                gross_profit REAL NOT NULL,
                swap REAL NOT NULL,
                commission REAL NOT NULL,
                pnl_conversion_fee REAL NOT NULL,
                net_profit REAL NOT NULL,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'ctrader',
                FOREIGN KEY(local_position_id) REFERENCES paper_positions(id)
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_broker_deals_local_position
            ON broker_deals(local_position_id, execution_at, deal_id)
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_broker_deals_broker_position
            ON broker_deals(broker_position_id, execution_at, deal_id)
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                event_type TEXT NOT NULL,
                summary TEXT NOT NULL,
                details_json TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS order_intents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                strategy TEXT NOT NULL,
                direction TEXT NOT NULL,
                intent_type TEXT NOT NULL,
                status TEXT NOT NULL,
                confidence REAL NOT NULL,
                entry_price REAL,
                stop_loss REAL,
                take_profit REAL,
                quantity REAL,
                rationale TEXT NOT NULL,
                details_json TEXT NOT NULL,
                decision_id INTEGER
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS decision_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                correlation_id TEXT NOT NULL UNIQUE,
                decision_type TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                strategy TEXT NOT NULL,
                outcome TEXT NOT NULL,
                summary TEXT NOT NULL,
                evidence_json TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS order_intent_transitions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                intent_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                from_status TEXT,
                to_status TEXT NOT NULL,
                reason TEXT NOT NULL,
                details_json TEXT NOT NULL,
                FOREIGN KEY(intent_id) REFERENCES order_intents(id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS alpaca_bracket_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                intent_id INTEGER NOT NULL,
                observed_at TEXT NOT NULL,
                client_order_id TEXT NOT NULL,
                verified_at_observation INTEGER NOT NULL CHECK(verified_at_observation IN (0, 1)),
                reason TEXT NOT NULL,
                parent_order_id TEXT,
                stop_order_id TEXT,
                take_profit_order_id TEXT,
                broker_snapshot_json TEXT NOT NULL,
                FOREIGN KEY(intent_id) REFERENCES order_intents(id)
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_alpaca_bracket_observations_intent
            ON alpaca_bracket_observations(intent_id, id DESC)
            """
        )
        existing_intent_columns = {row[1] for row in cur.execute("PRAGMA table_info(order_intents)").fetchall()}
        if "decision_id" not in existing_intent_columns:
            cur.execute("ALTER TABLE order_intents ADD COLUMN decision_id INTEGER")
        existing_position_columns = {row[1] for row in cur.execute("PRAGMA table_info(paper_positions)").fetchall()}
        if "account_currency" not in existing_position_columns:
            cur.execute("ALTER TABLE paper_positions ADD COLUMN account_currency TEXT NOT NULL DEFAULT 'USD'")
        if "cash_per_price_unit_per_lot" not in existing_position_columns:
            cur.execute("ALTER TABLE paper_positions ADD COLUMN cash_per_price_unit_per_lot REAL NOT NULL DEFAULT 1.0")
        if "instrument_spec_source" not in existing_position_columns:
            cur.execute("ALTER TABLE paper_positions ADD COLUMN instrument_spec_source TEXT NOT NULL DEFAULT 'legacy'")
        if "broker_position_id" not in existing_position_columns:
            cur.execute("ALTER TABLE paper_positions ADD COLUMN broker_position_id INTEGER")
        if "realized_pnl_source" not in existing_position_columns:
            cur.execute("ALTER TABLE paper_positions ADD COLUMN realized_pnl_source TEXT NOT NULL DEFAULT 'paper_estimate'")
        if "lifecycle_version_hash" not in existing_position_columns:
            cur.execute("ALTER TABLE paper_positions ADD COLUMN lifecycle_version_hash TEXT")
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_paper_positions_lifecycle
            ON paper_positions(strategy, lifecycle_version_hash, status, id)
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_decision_records_symbol_created
            ON decision_records(symbol, created_at DESC)
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_intent_transitions_intent
            ON order_intent_transitions(intent_id, id)
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS market_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content_hash TEXT NOT NULL UNIQUE,
                source TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                url TEXT NOT NULL,
                published_at TEXT,
                ingested_at TEXT NOT NULL,
                symbols_json TEXT NOT NULL,
                event_type TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                sentiment_score REAL NOT NULL,
                impact TEXT NOT NULL,
                horizon TEXT NOT NULL,
                credibility_score REAL NOT NULL,
                classification_version TEXT NOT NULL,
                raw_json TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS event_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_key TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                symbol TEXT NOT NULL,
                severity TEXT NOT NULL,
                summary TEXT NOT NULL,
                details_json TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS event_source_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at TEXT NOT NULL,
                completed_at TEXT NOT NULL,
                source TEXT NOT NULL,
                fetched_items INTEGER NOT NULL,
                inserted_events INTEGER NOT NULL,
                error TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_market_events_published
            ON market_events(published_at DESC, id DESC)
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_event_alerts_created
            ON event_alerts(created_at DESC)
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS event_outcomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                market_symbol TEXT NOT NULL,
                horizon TEXT NOT NULL,
                status TEXT NOT NULL,
                reference_at TEXT,
                target_at TEXT,
                reference_price REAL,
                target_price REAL,
                forward_return_pct REAL,
                max_favorable_excursion_pct REAL,
                max_adverse_excursion_pct REAL,
                predicted_direction TEXT NOT NULL,
                realized_direction TEXT NOT NULL,
                direction_hit INTEGER,
                brier_score REAL,
                threshold_pct REAL NOT NULL,
                reason TEXT NOT NULL,
                computed_at TEXT NOT NULL,
                UNIQUE(event_id, symbol, horizon),
                FOREIGN KEY(event_id) REFERENCES market_events(id)
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_event_outcomes_status
            ON event_outcomes(status, event_id, symbol)
            """
        )
        existing_outcome_columns = {row[1] for row in cur.execute("PRAGMA table_info(event_outcomes)").fetchall()}
        if "market_symbol" not in existing_outcome_columns:
            cur.execute("ALTER TABLE event_outcomes ADD COLUMN market_symbol TEXT NOT NULL DEFAULT ''")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS confluence_shadow_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                analysis_created_at TEXT NOT NULL,
                mode TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                strategy TEXT NOT NULL,
                original_signal TEXT NOT NULL,
                original_confidence REAL NOT NULL,
                shadow_signal TEXT NOT NULL,
                shadow_confidence REAL NOT NULL,
                confidence_adjustment REAL NOT NULL,
                action TEXT NOT NULL,
                target_horizon TEXT NOT NULL,
                event_score REAL NOT NULL,
                eligible_event_count INTEGER NOT NULL,
                event_ids_json TEXT NOT NULL,
                original_would_pass INTEGER NOT NULL,
                shadow_would_pass INTEGER NOT NULL,
                rationale TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                execution_unchanged INTEGER NOT NULL DEFAULT 1
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_confluence_shadow_symbol_created
            ON confluence_shadow_records(symbol, created_at DESC)
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS trade_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                event_type TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                strategy TEXT NOT NULL,
                position_id INTEGER,
                intent_id INTEGER,
                summary TEXT NOT NULL,
                details_json TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS market_bars (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                bar_time TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                fetched_at TEXT NOT NULL,
                PRIMARY KEY(symbol, timeframe, bar_time)
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_market_bars_symbol_tf_time
            ON market_bars(symbol, timeframe, bar_time DESC)
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS strategy_lifecycles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                strategy TEXT NOT NULL,
                version INTEGER NOT NULL,
                version_hash TEXT NOT NULL,
                stage TEXT NOT NULL,
                hypothesis TEXT NOT NULL,
                gates_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(strategy, version_hash),
                UNIQUE(strategy, version)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS strategy_lifecycle_evidence (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lifecycle_id INTEGER NOT NULL,
                evidence_type TEXT NOT NULL,
                passed INTEGER NOT NULL,
                summary TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                context_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(lifecycle_id) REFERENCES strategy_lifecycles(id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS strategy_lifecycle_transitions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lifecycle_id INTEGER NOT NULL,
                from_stage TEXT NOT NULL,
                to_stage TEXT NOT NULL,
                operator TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(lifecycle_id) REFERENCES strategy_lifecycles(id)
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_strategy_lifecycle_latest
            ON strategy_lifecycles(strategy, version DESC)
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_strategy_lifecycle_evidence
            ON strategy_lifecycle_evidence(lifecycle_id, id DESC)
            """
        )
        # Local operator-approval metadata only: never persist strategy source,
        # bearer secrets or a model-provided 'approved' flag in this table.
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS studio_draft_approval_requests (
                request_id TEXT PRIMARY KEY,
                strategy TEXT NOT NULL,
                source_sha256 TEXT NOT NULL,
                created_at_epoch INTEGER NOT NULL,
                expires_at_epoch INTEGER NOT NULL,
                state TEXT NOT NULL CHECK(state IN ('pending', 'approved', 'consumed')),
                approved_at_epoch INTEGER,
                consumed_at_epoch INTEGER,
                approval_purpose TEXT NOT NULL DEFAULT 'create_new'
                    CHECK(approval_purpose IN ('create_new', 'adopt_existing'))
            )
            """
        )
        # Existing-source adoption is a distinct, atomic local review action.
        # Legacy proposal rows retain their original create-new meaning.
        approval_columns = {
            row[1] for row in cur.execute("PRAGMA table_info(studio_draft_approval_requests)")
        }
        if "approval_purpose" not in approval_columns:
            cur.execute(
                "ALTER TABLE studio_draft_approval_requests ADD COLUMN "
                "approval_purpose TEXT NOT NULL DEFAULT 'create_new' "
                "CHECK(approval_purpose IN ('create_new', 'adopt_existing'))"
            )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_studio_draft_approval_expires
            ON studio_draft_approval_requests(state, expires_at_epoch)
            """
        )
        # Delegated chat-session saves have distinct provenance. They never
        # manufacture an independently reviewed/consumed approval record.
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS studio_chat_draft_saves (
                strategy TEXT PRIMARY KEY,
                source_sha256 TEXT NOT NULL,
                version INTEGER NOT NULL CHECK(version = 1),
                created_at TEXT NOT NULL
            )
            """
        )
        db.commit()


init_db()
