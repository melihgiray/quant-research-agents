"""Parameterized SQL and idempotent experiment writes, SQLite or PostgreSQL."""

import json
import re
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .integrity import validate_result


class ExperimentStore:
    def __init__(self, workspace: Path, database_url: str | None = None):
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        if database_url and not database_url.startswith(("postgresql://", "postgres://")):
            raise ValueError("DATABASE_URL must use postgresql:// or postgres://; omit for SQLite")
        self.database_url = database_url
        with self.connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                result_json TEXT NOT NULL
            )""")

    @contextmanager
    def connect(self):
        if self.database_url:
            import psycopg
            from psycopg.rows import dict_row

            conn = psycopg.connect(self.database_url, row_factory=dict_row, connect_timeout=5)
        else:
            conn = sqlite3.connect(self.workspace / "experiments.sqlite3", timeout=10)
            conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _sql(self, statement: str) -> str:
        return statement.replace("?", "%s") if self.database_url else statement

    def save(self, result: dict) -> None:
        self.save_many([result])

    def save_many(self, results: list[dict]) -> None:
        for result in results:
            validate_result(result)
        with self.connect() as conn:
            for result in results:
                self._save(conn, result)

    def snapshot(self) -> list[dict]:
        return list(self.iter_snapshot())

    def iter_snapshot(self):
        """Read a consistent ordered snapshot one validated experiment at a time."""
        with self.connect() as conn:
            with (
                conn.cursor(name="experiment_export")
                if self.database_url
                else closing(conn.cursor()) as cursor
            ):
                cursor.execute(
                    "SELECT experiment_id, result_json FROM experiments ORDER BY experiment_id LIMIT 1001"
                )
                for position, row in enumerate(cursor):
                    if position >= 1000:
                        raise ValueError("archive supports at most 1000 experiments")
                    result = json.loads(row["result_json"])
                    validate_result(result)
                    if result["experiment_id"] != row["experiment_id"]:
                        raise ValueError("SQL record key differs from its experiment identity")
                    yield result

    def _save(self, conn, result: dict) -> None:
        conn.execute(
            self._sql("""INSERT INTO experiments
                (experiment_id, created_at, result_json) VALUES (?, ?, ?)
                ON CONFLICT (experiment_id) DO NOTHING"""),
            (
                result["experiment_id"],
                datetime.now(timezone.utc).isoformat(),
                json.dumps(result, allow_nan=False),
            ),
        )

        row = conn.execute(
            self._sql("SELECT result_json FROM experiments WHERE experiment_id = ?"),
            (result["experiment_id"],),
        ).fetchone()
        if json.loads(row["result_json"]) != result:
            raise ValueError("experiment ID already exists with different content")

    def get(self, experiment_id: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute(
                self._sql("SELECT result_json FROM experiments WHERE experiment_id = ?"),
                (experiment_id,),
            ).fetchone()
        if row is None:
            return None
        result = json.loads(row["result_json"])
        validate_result(result)
        return result

    def recent(self, limit: int = 5, *, dataset_id: str | None = None) -> list[dict]:
        return self.page(limit, dataset_id=dataset_id)["experiments"]

    def page(
        self, limit: int = 5, before: str | None = None, *, dataset_id: str | None = None
    ) -> dict:
        """Stable keyset pagination, including tied creation timestamps."""
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("limit must be an integer between 1 and 20")
        conditions, values = [], []
        if dataset_id is not None:
            field = (
                "result_json::jsonb #>> '{manifest,dataset_id}'"
                if self.database_url
                else "json_extract(result_json, '$.manifest.dataset_id')"
            )
            conditions.append(f"{field} = ?")
            values.append(dataset_id)
        with self.connect() as conn:
            if before is not None:
                if not re.fullmatch(r"[a-f0-9]{20}", before):
                    raise ValueError("history cursor must be an experiment ID")
                row = conn.execute(
                    self._sql(
                        "SELECT created_at FROM experiments WHERE "
                        + " AND ".join([*conditions, "experiment_id = ?"])
                    ),
                    (*values, before),
                ).fetchone()
                if row is None:
                    raise ValueError("history cursor was not found")
                conditions.append("(created_at < ? OR (created_at = ? AND experiment_id < ?))")
                values.extend([row["created_at"], row["created_at"], before])
            clause = ("WHERE " + " AND ".join(conditions) + " ") if conditions else ""
            rows = conn.execute(
                self._sql(
                    "SELECT experiment_id, created_at, result_json FROM experiments "
                    + clause
                    + "ORDER BY created_at DESC, experiment_id DESC LIMIT ?"
                ),
                (*values, limit + 1),
            ).fetchall()
        records = []
        for row in rows[:limit]:
            result = json.loads(row["result_json"])
            validate_result(result)
            records.append(
                {
                    "experiment_id": row["experiment_id"],
                    "created_at": row["created_at"],
                    "manifest": result["manifest"],
                }
            )
        return {
            "experiments": records,
            "next_cursor": records[-1]["experiment_id"] if len(rows) > limit else None,
        }
