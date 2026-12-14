"""
SQLite persistence layer for HelpWord.

Stores emergency events, detection summaries, notification delivery records,
and persistent system configuration without storing raw microphone conversations.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config.settings import PATHS


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


class HelpWordDatabase:
    """Thread-safe SQLite repository for HelpWord operational records."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else PATHS.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def initialize(self) -> None:
        """Create required tables and indices if they do not exist."""
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS emergency_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_uid TEXT NOT NULL UNIQUE,
                    timestamp TEXT NOT NULL,
                    device_id TEXT NOT NULL DEFAULT 'laptop',
                    predicted_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    decision_result TEXT NOT NULL,
                    response_status TEXT NOT NULL,
                    notification_status TEXT NOT NULL,
                    is_manual_test INTEGER NOT NULL DEFAULT 0,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    reset_timestamp TEXT,
                    metadata_json TEXT
                );

                CREATE TABLE IF NOT EXISTS detection_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    device_id TEXT NOT NULL DEFAULT 'laptop',
                    predicted_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    probabilities_json TEXT NOT NULL,
                    decision_result TEXT NOT NULL,
                    decision_reason TEXT NOT NULL,
                    rms_energy REAL NOT NULL,
                    source_mode TEXT NOT NULL DEFAULT 'live',
                    emergency_event_uid TEXT
                );

                CREATE TABLE IF NOT EXISTS notification_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_uid TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    recipient TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 1,
                    is_test_mode INTEGER NOT NULL DEFAULT 0,
                    detail TEXT,
                    FOREIGN KEY (event_uid) REFERENCES emergency_events(event_uid)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS system_configuration (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_emergency_timestamp
                    ON emergency_events(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_detection_timestamp
                    ON detection_history(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_notification_event
                    ON notification_history(event_uid);
                """
            )
            # Migrate existing databases safely if device_id column is missing
            for table in ("emergency_events", "detection_history"):
                cols = {
                    row["name"]
                    for row in conn.execute(f"PRAGMA table_info({table});").fetchall()
                }
                if "device_id" not in cols:
                    conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN device_id TEXT NOT NULL DEFAULT 'laptop';"
                    )

    def log_detection(
        self,
        predicted_class: str,
        confidence: float,
        probabilities: Dict[str, float],
        decision_result: str,
        decision_reason: str,
        rms_energy: float,
        source_mode: str = "live",
        device_id: str = "laptop",
        emergency_event_uid: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> int:
        """Insert a non-audio classification and decision summary row."""
        ts = timestamp or utc_now_iso()
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO detection_history (
                    timestamp, device_id, predicted_class, confidence, probabilities_json,
                    decision_result, decision_reason, rms_energy, source_mode,
                    emergency_event_uid
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    device_id,
                    predicted_class,
                    float(confidence),
                    json.dumps(probabilities),
                    decision_result,
                    decision_reason,
                    float(rms_energy),
                    source_mode,
                    emergency_event_uid,
                ),
            )
            return int(cursor.lastrowid)

    def log_emergency_event(
        self,
        event_uid: str,
        predicted_class: str,
        confidence: float,
        decision_result: str,
        response_status: str,
        notification_status: str = "NOT_REQUESTED",
        is_manual_test: bool = False,
        device_id: str = "laptop",
        metadata: Optional[Dict[str, Any]] = None,
        timestamp: Optional[str] = None,
    ) -> int:
        """Record a confirmed or manual emergency activation event."""
        ts = timestamp or utc_now_iso()
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO emergency_events (
                    event_uid, timestamp, device_id, predicted_class, confidence,
                    decision_result, response_status, notification_status,
                    is_manual_test, is_active, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    event_uid,
                    ts,
                    device_id,
                    predicted_class,
                    float(confidence),
                    decision_result,
                    response_status,
                    notification_status,
                    1 if is_manual_test else 0,
                    json.dumps(metadata or {}),
                ),
            )
            return int(cursor.lastrowid)

    def update_emergency_status(
        self,
        event_uid: str,
        response_status: Optional[str] = None,
        notification_status: Optional[str] = None,
        is_active: Optional[bool] = None,
        reset_timestamp: Optional[str] = None,
    ) -> None:
        """Update response, notification, or active state for an emergency event."""
        updates: List[str] = []
        params: List[Any] = []
        if response_status is not None:
            updates.append("response_status = ?")
            params.append(response_status)
        if notification_status is not None:
            updates.append("notification_status = ?")
            params.append(notification_status)
        if is_active is not None:
            updates.append("is_active = ?")
            params.append(1 if is_active else 0)
        if reset_timestamp is not None:
            updates.append("reset_timestamp = ?")
            params.append(reset_timestamp)
        if not updates:
            return
        params.append(event_uid)
        sql = f"UPDATE emergency_events SET {', '.join(updates)} WHERE event_uid = ?"
        with self._connection() as conn:
            conn.execute(sql, tuple(params))

    def mark_all_emergencies_reset(self, reset_timestamp: Optional[str] = None) -> int:
        """Mark any active emergency records as manually reset."""
        ts = reset_timestamp or utc_now_iso()
        with self._connection() as conn:
            cursor = conn.execute(
                """
                UPDATE emergency_events
                SET is_active = 0,
                    response_status = CASE
                        WHEN response_status = 'ALARM_ACTIVE' THEN 'MANUALLY_RESET'
                        ELSE response_status
                    END,
                    reset_timestamp = COALESCE(reset_timestamp, ?)
                WHERE is_active = 1
                """,
                (ts,),
            )
            return int(cursor.rowcount)

    def log_notification(
        self,
        event_uid: str,
        channel: str,
        recipient: str,
        status: str,
        attempts: int = 1,
        is_test_mode: bool = False,
        detail: str = "",
        timestamp: Optional[str] = None,
    ) -> int:
        """Record a remote notification attempt and its explicit delivery status."""
        ts = timestamp or utc_now_iso()
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO notification_history (
                    event_uid, timestamp, channel, recipient, status,
                    attempts, is_test_mode, detail
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_uid,
                    ts,
                    channel,
                    recipient,
                    status,
                    int(attempts),
                    1 if is_test_mode else 0,
                    detail,
                ),
            )
            return int(cursor.lastrowid)

    def get_emergency_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Query recent emergency events ordered newest first."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, event_uid, timestamp, device_id, predicted_class, confidence,
                       decision_result, response_status, notification_status,
                       is_manual_test, is_active, reset_timestamp, metadata_json
                FROM emergency_events
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        results: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["is_manual_test"] = bool(item["is_manual_test"])
            item["is_active"] = bool(item["is_active"])
            item["metadata"] = json.loads(item["metadata_json"] or "{}")
            results.append(item)
        return results

    def get_detection_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Query recent detection windows ordered newest first."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp, device_id, predicted_class, confidence, probabilities_json,
                       decision_result, decision_reason, rms_energy, source_mode,
                       emergency_event_uid
                FROM detection_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        results: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["probabilities"] = json.loads(item["probabilities_json"] or "{}")
            results.append(item)
        return results

    def get_notification_history(
        self, limit: int = 50, event_uid: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Query notification delivery logs, optionally filtered by event UID."""
        with self._connection() as conn:
            if event_uid:
                rows = conn.execute(
                    """
                    SELECT id, event_uid, timestamp, channel, recipient, status,
                           attempts, is_test_mode, detail
                    FROM notification_history
                    WHERE event_uid = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (event_uid, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, event_uid, timestamp, channel, recipient, status,
                           attempts, is_test_mode, detail
                    FROM notification_history
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
        results: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["is_test_mode"] = bool(item["is_test_mode"])
            results.append(item)
        return results

    def set_config(self, key: str, value: Any) -> None:
        """Persist a configuration key-value pair as JSON."""
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO system_configuration (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), utc_now_iso()),
            )

    def get_config(self, key: str, default: Any = None) -> Any:
        """Retrieve a persisted configuration value, returning default if absent."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT value FROM system_configuration WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return default
        return json.loads(row["value"])

    def get_all_config(self) -> Dict[str, Any]:
        """Return all persisted configuration entries."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT key, value, updated_at FROM system_configuration ORDER BY key"
            ).fetchall()
        return {row["key"]: json.loads(row["value"]) for row in rows}
