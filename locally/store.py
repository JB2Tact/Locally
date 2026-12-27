"""SQLite durable state, immutable skill revisions, safe publication, and crash recovery.

Uses WAL mode, synchronous=FULL, foreign_keys=ON, busy_timeout=5000, and explicit
BEGIN IMMEDIATE write transactions for Windows NTFS / multi-writer safety.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

from locally.errors import LocallyError

SCHEMA_VERSION = "phase2.v1"

RunOutcome = Literal[
    "completed",
    "needs_input",
    "needs_confirmation",
    "invalid_input",
    "runtime_unavailable",
    "rejected",
    "conflict",
    "cancelled",
]
SkillState = Literal["draft", "practiced", "verified", "retired"]

VALID_OUTCOMES: frozenset[str] = frozenset(
    {
        "completed",
        "needs_input",
        "needs_confirmation",
        "invalid_input",
        "runtime_unavailable",
        "rejected",
        "conflict",
        "cancelled",
    }
)


class StoreConflictError(LocallyError):
    """Optimistic concurrency conflict or mismatched request_key retry."""

    exit_code = 11
    error_kind = "conflict"


class StoreStateError(LocallyError):
    """Invalid state transition or missing/immutable record."""

    exit_code = 12
    error_kind = "invalid_state"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65_536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp-{uuid.uuid4().hex[:8]}")
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


@dataclass(frozen=True)
class ObservationRecord:
    workspace_id: str
    source_digest: str
    obs_id: str
    start_ms: int
    end_ms: int
    channel: str
    evidence_ref: str
    text_excerpt: str
    created_at: str


@dataclass(frozen=True)
class SkillRevisionRecord:
    workspace_id: str
    skill_id: str
    revision: int
    state: SkillState
    group_field: str
    metric: str
    schema_version: str
    tool_version: str
    source_digest: str
    evidence_ids: tuple[str, ...]
    practice_digest: str | None
    practice_receipt_id: str | None
    approval_actor: str | None
    origin_label: str
    created_at: str


@dataclass(frozen=True)
class ActiveSkillRecord:
    workspace_id: str
    skill_id: str
    active_revision: int
    change_counter: int
    updated_at: str


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    workspace_id: str
    request_key: str
    request_fingerprint: str
    input_digest: str
    skill_id: str | None
    skill_revision: int | None
    status: str
    stage: str
    staged_path: str | None
    staged_digest: str | None
    published_path: str | None
    receipt_path: str | None
    output_digest: str | None
    total_cents: int | None
    row_count: int | None
    group_count: int | None
    model_calls: int
    reason: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ReconciliationReport:
    completed_from_published: tuple[str, ...]
    completed_from_staged: tuple[str, ...]
    quarantined: tuple[str, ...]


class LocallyStore:
    """SQLite persistence layer for Locally Phase 2."""

    def __init__(self, db_path: Path, *, busy_timeout_ms: int = 5000) -> None:
        self.db_path = db_path.resolve()
        self.busy_timeout_ms = busy_timeout_ms
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=self.busy_timeout_ms / 1000.0,
            isolation_level=None,  # Explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = FULL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_ms)};")
        return conn

    def _init_schema(self) -> None:
        ddl_statements = (
            """
            CREATE TABLE IF NOT EXISTS observations (
                workspace_id TEXT NOT NULL,
                source_digest TEXT NOT NULL,
                obs_id TEXT NOT NULL,
                start_ms INTEGER NOT NULL CHECK (start_ms >= 0),
                end_ms INTEGER NOT NULL CHECK (end_ms >= start_ms),
                channel TEXT NOT NULL,
                evidence_ref TEXT NOT NULL,
                text_excerpt TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (workspace_id, source_digest, obs_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS skill_revisions (
                workspace_id TEXT NOT NULL,
                skill_id TEXT NOT NULL,
                revision INTEGER NOT NULL CHECK (revision >= 1),
                state TEXT NOT NULL CHECK (state IN ('draft', 'practiced', 'verified', 'retired')),
                group_field TEXT NOT NULL CHECK (group_field IN ('Region', 'Product')),
                metric TEXT NOT NULL CHECK (metric IN ('gross', 'net')),
                schema_version TEXT NOT NULL,
                tool_version TEXT NOT NULL,
                source_digest TEXT NOT NULL,
                evidence_ids_json TEXT NOT NULL,
                practice_digest TEXT,
                practice_receipt_id TEXT,
                approval_actor TEXT,
                origin_label TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (workspace_id, skill_id, revision)
            )
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_skill_verified_immutable
            BEFORE UPDATE ON skill_revisions
            WHEN OLD.state = 'verified' AND NOT (
                NEW.state = 'retired'
                AND NEW.group_field = OLD.group_field
                AND NEW.metric = OLD.metric
                AND NEW.schema_version = OLD.schema_version
                AND NEW.tool_version = OLD.tool_version
                AND NEW.source_digest = OLD.source_digest
                AND NEW.evidence_ids_json = OLD.evidence_ids_json
                AND COALESCE(NEW.practice_digest, '') = COALESCE(OLD.practice_digest, '')
                AND COALESCE(NEW.practice_receipt_id, '') = COALESCE(OLD.practice_receipt_id, '')
                AND COALESCE(NEW.approval_actor, '') = COALESCE(OLD.approval_actor, '')
                AND NEW.origin_label = OLD.origin_label
            )
            BEGIN
                SELECT RAISE(ABORT, 'Verified skill revisions are immutable except retiring.');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_skill_retired_immutable
            BEFORE UPDATE ON skill_revisions
            WHEN OLD.state = 'retired'
            BEGIN
                SELECT RAISE(ABORT, 'Retired skill revisions cannot be modified.');
            END
            """,
            """
            CREATE TABLE IF NOT EXISTS active_skills (
                workspace_id TEXT NOT NULL,
                skill_id TEXT NOT NULL,
                active_revision INTEGER NOT NULL,
                change_counter INTEGER NOT NULL CHECK (change_counter >= 1),
                updated_at TEXT NOT NULL,
                PRIMARY KEY (workspace_id, skill_id),
                FOREIGN KEY (workspace_id, skill_id, active_revision)
                    REFERENCES skill_revisions(workspace_id, skill_id, revision)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL,
                request_key TEXT NOT NULL,
                request_fingerprint TEXT NOT NULL,
                input_digest TEXT NOT NULL,
                skill_id TEXT,
                skill_revision INTEGER,
                status TEXT NOT NULL,
                stage TEXT NOT NULL,
                staged_path TEXT,
                staged_digest TEXT,
                published_path TEXT,
                receipt_path TEXT,
                output_digest TEXT,
                total_cents INTEGER,
                row_count INTEGER,
                group_count INTEGER,
                model_calls INTEGER NOT NULL DEFAULT 0,
                reason TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE (workspace_id, request_key)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS tasks (
                run_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                role TEXT NOT NULL,
                dependency_ids_json TEXT NOT NULL,
                state TEXT NOT NULL,
                deadline_at TEXT,
                reservation_json TEXT NOT NULL,
                evidence_refs_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (run_id, task_id)
            )
            """,
        )
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            for stmt in ddl_statements:
                conn.execute(stmt)
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------
    def record_observation(
        self,
        *,
        workspace_id: str,
        source_digest: str,
        obs_id: str,
        start_ms: int,
        end_ms: int,
        channel: str,
        evidence_ref: str,
        text_excerpt: str,
    ) -> ObservationRecord:
        now = _utc_now()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                INSERT INTO observations(
                    workspace_id, source_digest, obs_id, start_ms, end_ms,
                    channel, evidence_ref, text_excerpt, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    workspace_id,
                    source_digest,
                    obs_id,
                    start_ms,
                    end_ms,
                    channel,
                    evidence_ref,
                    text_excerpt,
                    now,
                ),
            )
            conn.execute("COMMIT;")
            return ObservationRecord(
                workspace_id=workspace_id,
                source_digest=source_digest,
                obs_id=obs_id,
                start_ms=start_ms,
                end_ms=end_ms,
                channel=channel,
                evidence_ref=evidence_ref,
                text_excerpt=text_excerpt,
                created_at=now,
            )
        except sqlite3.IntegrityError as exc:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise StoreConflictError(
                f"Duplicate observation {obs_id!r} for source {source_digest!r}."
            ) from exc
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def list_observations(
        self, *, workspace_id: str, source_digest: str
    ) -> list[ObservationRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM observations
                WHERE workspace_id = ? AND source_digest = ?
                ORDER BY start_ms ASC, obs_id ASC
                """,
                (workspace_id, source_digest),
            ).fetchall()
            return [
                ObservationRecord(
                    workspace_id=r["workspace_id"],
                    source_digest=r["source_digest"],
                    obs_id=r["obs_id"],
                    start_ms=int(r["start_ms"]),
                    end_ms=int(r["end_ms"]),
                    channel=r["channel"],
                    evidence_ref=r["evidence_ref"],
                    text_excerpt=r["text_excerpt"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Skill revisions (explicit 4-state lifecycle: draft -> practiced -> verified -> retired)
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_skill(r: sqlite3.Row) -> SkillRevisionRecord:
        return SkillRevisionRecord(
            workspace_id=r["workspace_id"],
            skill_id=r["skill_id"],
            revision=int(r["revision"]),
            state=r["state"],
            group_field=r["group_field"],
            metric=r["metric"],
            schema_version=r["schema_version"],
            tool_version=r["tool_version"],
            source_digest=r["source_digest"],
            evidence_ids=tuple(json.loads(r["evidence_ids_json"])),
            practice_digest=r["practice_digest"],
            practice_receipt_id=r["practice_receipt_id"],
            approval_actor=r["approval_actor"],
            origin_label=r["origin_label"],
            created_at=r["created_at"],
        )

    @staticmethod
    def _verify_observations_exist_in_tx(
        conn: sqlite3.Connection,
        *,
        workspace_id: str,
        source_digest: str,
        evidence_ids: Sequence[str],
    ) -> list[str]:
        if not source_digest or not source_digest.strip():
            raise StoreStateError("source_digest is required for skill evidence verification.")
        if not evidence_ids:
            raise StoreStateError("At least one evidence_id is required for a skill draft.")
        cleaned_ids: list[str] = []
        seen: set[str] = set()
        for raw_id in evidence_ids:
            eid = str(raw_id).strip()
            if not eid or eid in seen:
                raise StoreStateError(f"Invalid or duplicate evidence_id: {raw_id!r}")
            seen.add(eid)
            cleaned_ids.append(eid)

        placeholders = ",".join("?" for _ in cleaned_ids)
        rows = conn.execute(
            f"""
            SELECT obs_id FROM observations
            WHERE workspace_id = ? AND source_digest = ? AND obs_id IN ({placeholders})
            """,
            (workspace_id, source_digest, *cleaned_ids),
        ).fetchall()
        found = {str(r["obs_id"]) for r in rows}
        missing = [eid for eid in cleaned_ids if eid not in found]
        if missing:
            raise StoreStateError(
                f"Evidence observation record(s) not found in workspace {workspace_id!r} "
                f"for source_digest {source_digest!r}: {missing}."
            )
        return cleaned_ids

    @staticmethod
    def _verify_completed_practice_run_in_tx(
        conn: sqlite3.Connection,
        *,
        workspace_id: str,
        skill_id: str,
        revision: int,
        practice_digest: str,
        practice_receipt_id: str,
        practice_output_digest: str | None = None,
    ) -> None:
        if not practice_digest or not practice_receipt_id:
            raise StoreStateError("practice_digest and practice_receipt_id are required.")
        run_row = conn.execute(
            "SELECT * FROM runs WHERE run_id = ? AND workspace_id = ?",
            (practice_receipt_id, workspace_id),
        ).fetchone()
        if run_row is None:
            raise StoreStateError(
                f"Practice run {practice_receipt_id!r} not found in workspace {workspace_id!r}."
            )
        if run_row["status"] != "completed" or run_row["stage"] != "completed":
            raise StoreStateError(
                f"Practice run {practice_receipt_id!r} is not completed "
                f"(status={run_row['status']!r}, stage={run_row['stage']!r})."
            )
        if run_row["skill_id"] != skill_id or int(run_row["skill_revision"] or -1) != revision:
            raise StoreStateError(
                f"Practice run {practice_receipt_id!r} belongs to "
                f"{run_row['skill_id']}@{run_row['skill_revision']}, not {skill_id}@{revision}."
            )
        if run_row["input_digest"] != practice_digest:
            raise StoreStateError(
                f"Practice run {practice_receipt_id!r} input_digest does not match practice_digest."
            )
        if not run_row["output_digest"]:
            raise StoreStateError(
                f"Practice run {practice_receipt_id!r} is missing a verified output_digest."
            )
        if practice_output_digest is not None and run_row["output_digest"] != practice_output_digest:
            raise StoreStateError(
                f"Practice run {practice_receipt_id!r} output_digest mismatch."
            )

    def create_draft_skill(
        self,
        *,
        workspace_id: str,
        skill_id: str,
        group_field: str,
        metric: str,
        schema_version: str,
        tool_version: str,
        source_digest: str,
        evidence_ids: Sequence[str],
        origin_label: str,
    ) -> SkillRevisionRecord:
        if not origin_label or not origin_label.strip():
            raise StoreStateError("origin_label is required for a skill draft.")
        now = _utc_now()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            verified_ids = self._verify_observations_exist_in_tx(
                conn,
                workspace_id=workspace_id,
                source_digest=source_digest,
                evidence_ids=evidence_ids,
            )
            ev_json = json.dumps(verified_ids)
            row = conn.execute(
                """
                SELECT COALESCE(MAX(revision), 0) AS max_rev
                FROM skill_revisions
                WHERE workspace_id = ? AND skill_id = ?
                """,
                (workspace_id, skill_id),
            ).fetchone()
            next_rev = int(row["max_rev"]) + 1
            conn.execute(
                """
                INSERT INTO skill_revisions(
                    workspace_id, skill_id, revision, state, group_field, metric,
                    schema_version, tool_version, source_digest, evidence_ids_json,
                    practice_digest, practice_receipt_id, approval_actor,
                    origin_label, created_at
                ) VALUES (?, ?, ?, 'draft', ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?)
                """,
                (
                    workspace_id,
                    skill_id,
                    next_rev,
                    group_field,
                    metric,
                    schema_version,
                    tool_version,
                    source_digest,
                    ev_json,
                    origin_label.strip(),
                    now,
                ),
            )
            saved = conn.execute(
                "SELECT * FROM skill_revisions WHERE workspace_id = ? AND skill_id = ? AND revision = ?",
                (workspace_id, skill_id, next_rev),
            ).fetchone()
            conn.execute("COMMIT;")
            return self._row_to_skill(saved)
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def mark_skill_practiced(
        self,
        *,
        workspace_id: str,
        skill_id: str,
        revision: int,
        practice_digest: str,
        practice_receipt_id: str,
        practice_output_digest: str | None = None,
    ) -> SkillRevisionRecord:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            cur = conn.execute(
                "SELECT * FROM skill_revisions WHERE workspace_id = ? AND skill_id = ? AND revision = ?",
                (workspace_id, skill_id, revision),
            ).fetchone()
            if cur is None:
                raise StoreStateError(f"Skill revision {skill_id}@{revision} not found.")
            if cur["state"] != "draft":
                raise StoreStateError(
                    f"Only 'draft' revisions can enter 'practiced', got {cur['state']!r}."
                )
            self._verify_completed_practice_run_in_tx(
                conn,
                workspace_id=workspace_id,
                skill_id=skill_id,
                revision=revision,
                practice_digest=practice_digest,
                practice_receipt_id=practice_receipt_id,
                practice_output_digest=practice_output_digest,
            )
            conn.execute(
                """
                UPDATE skill_revisions
                SET state = 'practiced', practice_digest = ?, practice_receipt_id = ?
                WHERE workspace_id = ? AND skill_id = ? AND revision = ? AND state = 'draft'
                """,
                (practice_digest, practice_receipt_id, workspace_id, skill_id, revision),
            )
            saved = conn.execute(
                "SELECT * FROM skill_revisions WHERE workspace_id = ? AND skill_id = ? AND revision = ?",
                (workspace_id, skill_id, revision),
            ).fetchone()
            conn.execute("COMMIT;")
            return self._row_to_skill(saved)
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def promote_skill_revision(
        self,
        *,
        workspace_id: str,
        skill_id: str,
        revision: int,
        approval_actor: str,
        expected_change_counter: int,
    ) -> tuple[SkillRevisionRecord, ActiveSkillRecord]:
        """Conditionally promote a practiced revision to verified and advance active_skills.

        expected_change_counter == 0 creates the first active pointer (failing with
        StoreConflictError if another writer created it first).
        expected_change_counter >= 1 performs CAS WHERE change_counter = expected_change_counter;
        a stale writer leaves its revision unpromoted and raises StoreConflictError.
        """
        if not approval_actor or not approval_actor.strip():
            raise StoreStateError("approval_actor is required to promote a skill revision.")
        now = _utc_now()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            cur = conn.execute(
                "SELECT * FROM skill_revisions WHERE workspace_id = ? AND skill_id = ? AND revision = ?",
                (workspace_id, skill_id, revision),
            ).fetchone()
            if cur is None:
                raise StoreStateError(f"Skill revision {skill_id}@{revision} not found.")
            if cur["state"] != "practiced":
                raise StoreStateError(
                    f"Skill revision {skill_id}@{revision} must be in 'practiced' state before promotion, got {cur['state']!r}."
                )
            if not cur["practice_digest"] or not cur["practice_receipt_id"]:
                raise StoreStateError("Cannot promote without verified practice digest and receipt.")
            self._verify_observations_exist_in_tx(
                conn,
                workspace_id=workspace_id,
                source_digest=cur["source_digest"],
                evidence_ids=json.loads(cur["evidence_ids_json"]),
            )
            self._verify_completed_practice_run_in_tx(
                conn,
                workspace_id=workspace_id,
                skill_id=skill_id,
                revision=revision,
                practice_digest=cur["practice_digest"],
                practice_receipt_id=cur["practice_receipt_id"],
            )

            active_row = conn.execute(
                "SELECT * FROM active_skills WHERE workspace_id = ? AND skill_id = ?",
                (workspace_id, skill_id),
            ).fetchone()

            if expected_change_counter == 0:
                if active_row is not None:
                    raise StoreConflictError(
                        f"Active skill {skill_id!r} already exists (change_counter={active_row['change_counter']}); "
                        "draft kept unpromoted."
                    )
                conn.execute(
                    """
                    UPDATE skill_revisions
                    SET state = 'verified', approval_actor = ?
                    WHERE workspace_id = ? AND skill_id = ? AND revision = ? AND state = 'practiced'
                    """,
                    (approval_actor.strip(), workspace_id, skill_id, revision),
                )
                conn.execute(
                    """
                    INSERT INTO active_skills(workspace_id, skill_id, active_revision, change_counter, updated_at)
                    VALUES (?, ?, ?, 1, ?)
                    """,
                    (workspace_id, skill_id, revision, now),
                )
                new_counter = 1
            else:
                if active_row is None or int(active_row["change_counter"]) != expected_change_counter:
                    observed = 0 if active_row is None else int(active_row["change_counter"])
                    raise StoreConflictError(
                        f"Stale writer conflict on skill {skill_id!r}: expected change_counter={expected_change_counter}, "
                        f"observed {observed}. Candidate revision {revision} kept unpromoted."
                    )
                conn.execute(
                    """
                    UPDATE skill_revisions
                    SET state = 'verified', approval_actor = ?
                    WHERE workspace_id = ? AND skill_id = ? AND revision = ? AND state = 'practiced'
                    """,
                    (approval_actor.strip(), workspace_id, skill_id, revision),
                )
                new_counter = expected_change_counter + 1
                res = conn.execute(
                    """
                    UPDATE active_skills
                    SET active_revision = ?, change_counter = ?, updated_at = ?
                    WHERE workspace_id = ? AND skill_id = ? AND change_counter = ?
                    """,
                    (revision, new_counter, now, workspace_id, skill_id, expected_change_counter),
                )
                if res.rowcount != 1:
                    raise StoreConflictError(f"Concurrent CAS update failed for skill {skill_id!r}.")

            saved = conn.execute(
                "SELECT * FROM skill_revisions WHERE workspace_id = ? AND skill_id = ? AND revision = ?",
                (workspace_id, skill_id, revision),
            ).fetchone()
            conn.execute("COMMIT;")
            return (
                self._row_to_skill(saved),
                ActiveSkillRecord(
                    workspace_id=workspace_id,
                    skill_id=skill_id,
                    active_revision=revision,
                    change_counter=new_counter,
                    updated_at=now,
                ),
            )
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def retire_skill_revision(
        self, *, workspace_id: str, skill_id: str, revision: int
    ) -> SkillRevisionRecord:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            cur = conn.execute(
                "SELECT state FROM skill_revisions WHERE workspace_id = ? AND skill_id = ? AND revision = ?",
                (workspace_id, skill_id, revision),
            ).fetchone()
            if cur is None:
                raise StoreStateError(f"Skill revision {skill_id}@{revision} not found.")
            if cur["state"] != "verified":
                raise StoreStateError(
                    f"Only 'verified' revisions can be retired, got {cur['state']!r}."
                )
            conn.execute(
                """
                UPDATE skill_revisions
                SET state = 'retired'
                WHERE workspace_id = ? AND skill_id = ? AND revision = ? AND state = 'verified'
                """,
                (workspace_id, skill_id, revision),
            )
            saved = conn.execute(
                "SELECT * FROM skill_revisions WHERE workspace_id = ? AND skill_id = ? AND revision = ?",
                (workspace_id, skill_id, revision),
            ).fetchone()
            conn.execute("COMMIT;")
            return self._row_to_skill(saved)
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def get_skill_revision(
        self, *, workspace_id: str, skill_id: str, revision: int
    ) -> SkillRevisionRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM skill_revisions WHERE workspace_id = ? AND skill_id = ? AND revision = ?",
                (workspace_id, skill_id, revision),
            ).fetchone()
            return self._row_to_skill(row) if row is not None else None
        finally:
            conn.close()

    def get_active_skill(
        self, *, workspace_id: str, skill_id: str
    ) -> ActiveSkillRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM active_skills WHERE workspace_id = ? AND skill_id = ?",
                (workspace_id, skill_id),
            ).fetchone()
            if row is None:
                return None
            return ActiveSkillRecord(
                workspace_id=row["workspace_id"],
                skill_id=row["skill_id"],
                active_revision=int(row["active_revision"]),
                change_counter=int(row["change_counter"]),
                updated_at=row["updated_at"],
            )
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Runs, idempotent request keys, safe publication, and crash recovery
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_run(r: sqlite3.Row) -> RunRecord:
        return RunRecord(
            run_id=r["run_id"],
            workspace_id=r["workspace_id"],
            request_key=r["request_key"],
            request_fingerprint=r["request_fingerprint"],
            input_digest=r["input_digest"],
            skill_id=r["skill_id"],
            skill_revision=int(r["skill_revision"]) if r["skill_revision"] is not None else None,
            status=r["status"],
            stage=r["stage"],
            staged_path=r["staged_path"],
            staged_digest=r["staged_digest"],
            published_path=r["published_path"],
            receipt_path=r["receipt_path"],
            output_digest=r["output_digest"],
            total_cents=int(r["total_cents"]) if r["total_cents"] is not None else None,
            row_count=int(r["row_count"]) if r["row_count"] is not None else None,
            group_count=int(r["group_count"]) if r["group_count"] is not None else None,
            model_calls=int(r["model_calls"]),
            reason=r["reason"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
        )

    def create_or_get_run(
        self,
        *,
        workspace_id: str,
        request_key: str,
        request_fingerprint: str,
        input_digest: str,
        skill_id: str | None = None,
        skill_revision: int | None = None,
    ) -> tuple[RunRecord, bool]:
        """Idempotently create or retrieve a run for (workspace_id, request_key).

        Returns (record, created). Raises StoreConflictError if request_key already
        exists in this workspace with a different request_fingerprint.
        """
        now = _utc_now()
        run_id = f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            existing = conn.execute(
                "SELECT * FROM runs WHERE workspace_id = ? AND request_key = ?",
                (workspace_id, request_key),
            ).fetchone()
            if existing is not None:
                if existing["request_fingerprint"] != request_fingerprint:
                    conn.execute("ROLLBACK;")
                    raise StoreConflictError(
                        f"Request key {request_key!r} already exists with different parameters/input."
                    )
                conn.execute("COMMIT;")
                return self._row_to_run(existing), False

            conn.execute(
                """
                INSERT INTO runs(
                    run_id, workspace_id, request_key, request_fingerprint, input_digest,
                    skill_id, skill_revision, status, stage, model_calls, reason,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'in_progress', 'started', 0, '', ?, ?)
                """,
                (
                    run_id,
                    workspace_id,
                    request_key,
                    request_fingerprint,
                    input_digest,
                    skill_id,
                    skill_revision,
                    now,
                    now,
                ),
            )
            saved = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            conn.execute("COMMIT;")
            return self._row_to_run(saved), True
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def mark_run_outcome(
        self,
        *,
        run_id: str,
        status: RunOutcome,
        stage: str,
        reason: str,
        model_calls: int = 0,
    ) -> RunRecord:
        if status not in VALID_OUTCOMES:
            raise ValueError(f"Unsupported run outcome: {status!r}")
        now = _utc_now()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                UPDATE runs
                SET status = ?, stage = ?, reason = ?, model_calls = ?, updated_at = ?
                WHERE run_id = ?
                """,
                (status, stage, reason, int(model_calls), now, run_id),
            )
            saved = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            conn.execute("COMMIT;")
            return self._row_to_run(saved)
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def prepare_publication(
        self,
        *,
        run_id: str,
        staged_path: Path,
        staged_digest: str,
        published_path: Path,
        receipt_path: Path,
        total_cents: int,
        row_count: int,
        group_count: int,
        model_calls: int,
    ) -> RunRecord:
        """Record a prepared publication after independent verification succeeds."""
        now = _utc_now()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                UPDATE runs
                SET stage = 'prepared',
                    staged_path = ?,
                    staged_digest = ?,
                    published_path = ?,
                    receipt_path = ?,
                    total_cents = ?,
                    row_count = ?,
                    group_count = ?,
                    model_calls = ?,
                    updated_at = ?
                WHERE run_id = ?
                """,
                (
                    str(staged_path.resolve()),
                    staged_digest,
                    str(published_path.resolve()),
                    str(receipt_path.resolve()),
                    int(total_cents),
                    int(row_count),
                    int(group_count),
                    int(model_calls),
                    now,
                    run_id,
                ),
            )
            saved = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            conn.execute("COMMIT;")
            return self._row_to_run(saved)
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def _build_receipt_payload(self, run: RunRecord) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": run.run_id,
            "workspace_id": run.workspace_id,
            "request_key": run.request_key,
            "input_digest": run.input_digest,
            "skill_id": run.skill_id,
            "skill_revision": run.skill_revision,
            "status": "completed",
            "published_path": run.published_path,
            "output_digest": run.staged_digest,
            "total_cents": run.total_cents,
            "total_formatted": (
                f"{'-' if run.total_cents < 0 else ''}{abs(run.total_cents) // 100}.{abs(run.total_cents) % 100:02d}"
                if run.total_cents is not None
                else None
            ),
            "row_count": run.row_count,
            "group_count": run.group_count,
            "model_calls": run.model_calls,
            "completed_at": _utc_now(),
        }

    def finalize_publication(
        self,
        *,
        run_id: str,
        stop_after_rename_for_test: bool = False,
    ) -> RunRecord:
        """Atomically move verified staged file to unique run-specific path, write receipt, commit."""
        run = self.get_run(run_id)
        if run is None:
            raise StoreStateError(f"Run {run_id!r} not found.")
        if run.stage != "prepared" or not run.staged_path or not run.published_path or not run.receipt_path:
            raise StoreStateError(f"Run {run_id!r} is not in 'prepared' stage (stage={run.stage!r}).")

        staged = Path(run.staged_path)
        published = Path(run.published_path)
        receipt = Path(run.receipt_path)

        if published.exists():
            raise StoreStateError(
                f"Refusing to overwrite existing published result at {published}."
            )
        if not staged.is_file():
            raise StoreStateError(f"Staged file missing before publish: {staged}")
        if _sha256_file(staged) != run.staged_digest:
            raise StoreStateError("Staged file digest changed before publish; refusing publication.")

        published.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staged, published)

        if stop_after_rename_for_test:
            # Simulates a crash immediately after filesystem rename before DB commit (T08).
            return self.get_run(run_id)  # type: ignore[return-value]

        _atomic_write_json(receipt, self._build_receipt_payload(run))

        now = _utc_now()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                UPDATE runs
                SET status = 'completed',
                    stage = 'completed',
                    output_digest = ?,
                    reason = 'verified_and_published',
                    updated_at = ?
                WHERE run_id = ?
                """,
                (run.staged_digest, now, run_id),
            )
            saved = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            conn.execute("COMMIT;")
            return self._row_to_run(saved)
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def quarantine_staged_artifact(
        self,
        *,
        run_id: str,
        staged_path: Path | None,
        quarantine_root: Path,
        reason: str,
        model_calls: int = 0,
    ) -> RunRecord:
        if staged_path is not None and staged_path.exists():
            q_dir = quarantine_root / run_id
            q_dir.mkdir(parents=True, exist_ok=True)
            dest = q_dir / staged_path.name
            shutil.move(str(staged_path), str(dest))
        return self.mark_run_outcome(
            run_id=run_id,
            status="rejected",
            stage="quarantined",
            reason=reason,
            model_calls=model_calls,
        )

    def reconcile_on_startup(self, *, quarantine_root: Path) -> ReconciliationReport:
        """Reconcile any 'prepared' runs left behind by a crash before or after rename."""
        conn = self._connect()
        try:
            prepared_rows = conn.execute(
                "SELECT * FROM runs WHERE stage = 'prepared' ORDER BY created_at ASC"
            ).fetchall()
            prepared = [self._row_to_run(r) for r in prepared_rows]
        finally:
            conn.close()

        from_published: list[str] = []
        from_staged: list[str] = []
        quarantined: list[str] = []

        for run in prepared:
            staged = Path(run.staged_path) if run.staged_path else None
            published = Path(run.published_path) if run.published_path else None
            receipt = Path(run.receipt_path) if run.receipt_path else None
            expected_digest = run.staged_digest

            # Case A: rename succeeded before crash, DB commit did not.
            if published is not None and published.is_file() and expected_digest:
                if _sha256_file(published) == expected_digest:
                    if receipt is not None and not receipt.is_file():
                        _atomic_write_json(receipt, self._build_receipt_payload(run))
                    self._complete_reconciled_run(run.run_id, expected_digest, "reconciled_from_published")
                    from_published.append(run.run_id)
                    continue
                # Published file exists with wrong digest -> quarantine it!
                q_dir = quarantine_root / run.run_id
                q_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(published), str(q_dir / published.name))
                self.mark_run_outcome(
                    run_id=run.run_id,
                    status="rejected",
                    stage="quarantined",
                    reason="startup_reconciliation_published_digest_mismatch",
                    model_calls=run.model_calls,
                )
                quarantined.append(run.run_id)
                continue

            # Case B: DB prepared commit succeeded before crash, rename did not.
            if staged is not None and staged.is_file() and expected_digest and published is not None:
                if _sha256_file(staged) == expected_digest:
                    published.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staged, published)
                    if receipt is not None:
                        _atomic_write_json(receipt, self._build_receipt_payload(run))
                    self._complete_reconciled_run(run.run_id, expected_digest, "reconciled_from_staged")
                    from_staged.append(run.run_id)
                    continue
                q_dir = quarantine_root / run.run_id
                q_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(staged), str(q_dir / staged.name))
                self.mark_run_outcome(
                    run_id=run.run_id,
                    status="rejected",
                    stage="quarantined",
                    reason="startup_reconciliation_staged_digest_mismatch",
                    model_calls=run.model_calls,
                )
                quarantined.append(run.run_id)
                continue

            # Case C: Neither valid staged nor valid published file exists -> quarantine.
            self.mark_run_outcome(
                run_id=run.run_id,
                status="rejected",
                stage="quarantined",
                reason="startup_reconciliation_missing_artifact",
                model_calls=run.model_calls,
            )
            quarantined.append(run.run_id)

        return ReconciliationReport(
            completed_from_published=tuple(from_published),
            completed_from_staged=tuple(from_staged),
            quarantined=tuple(quarantined),
        )

    def _complete_reconciled_run(self, run_id: str, output_digest: str, reason: str) -> None:
        now = _utc_now()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                UPDATE runs
                SET status = 'completed',
                    stage = 'completed',
                    output_digest = ?,
                    reason = ?,
                    updated_at = ?
                WHERE run_id = ? AND stage = 'prepared'
                """,
                (output_digest, reason, now, run_id),
            )
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def get_run(self, run_id: str) -> RunRecord | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            return self._row_to_run(row) if row is not None else None
        finally:
            conn.close()

    def verify_completed_run_artifacts(
        self,
        run_id: str,
        *,
        expected_workspace_id: str | None = None,
        expected_output_root: Path | None = None,
    ) -> tuple[bool, dict[str, Any] | None, str]:
        """Revalidate run state, ownership, receipt integrity, and published file SHA-256."""
        run = self.get_run(run_id)
        if run is None:
            return False, None, f"Run {run_id!r} not found."
        if run.status != "completed" or run.stage != "completed":
            return False, None, f"Run {run_id!r} is not completed (status={run.status!r}, stage={run.stage!r})."
        if expected_workspace_id is not None and run.workspace_id != expected_workspace_id:
            return False, None, f"Run workspace mismatch: expected {expected_workspace_id!r}, got {run.workspace_id!r}."
        if not run.published_path or not run.receipt_path or not run.output_digest:
            return False, None, f"Run {run_id!r} is missing published_path, receipt_path, or output_digest."

        pub = Path(run.published_path)
        rec = Path(run.receipt_path)

        if pub.is_symlink() or rec.is_symlink():
            return False, None, f"Symlink rejected for completed run artifacts of {run_id!r}."

        if expected_output_root is not None:
            expected_run_dir = (expected_output_root / "published" / run.run_id).resolve(strict=False)
            pub_res = pub.resolve(strict=False)
            rec_res = rec.resolve(strict=False)
            if not pub_res.is_relative_to(expected_run_dir) or not rec_res.is_relative_to(expected_run_dir):
                return (
                    False,
                    None,
                    f"Completed artifact path outside run-owned directory {expected_run_dir}.",
                )

        if not pub.is_file():
            return False, None, f"Published output file is missing: {pub}"
        if _sha256_file(pub) != run.output_digest:
            return False, None, f"Published output digest mismatch for {pub}."

        if not rec.is_file():
            return False, None, f"Receipt file is missing: {rec}"
        try:
            payload = json.loads(rec.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return False, None, f"Receipt JSON is unreadable or damaged: {exc}"
        if not isinstance(payload, dict):
            return False, None, "Receipt JSON must be an object."

        checks = (
            ("run_id", run.run_id),
            ("workspace_id", run.workspace_id),
            ("request_key", run.request_key),
            ("input_digest", run.input_digest),
            ("output_digest", run.output_digest),
            ("status", "completed"),
            ("published_path", run.published_path),
        )
        for field, expected_val in checks:
            if payload.get(field) != expected_val:
                return (
                    False,
                    None,
                    f"Receipt field {field!r} mismatch: expected {expected_val!r}, got {payload.get(field)!r}.",
                )
        return True, payload, "ok"

    def quarantine_completed_integrity_violation(
        self,
        *,
        run_id: str,
        output_root: Path,
        reason: str,
    ) -> RunRecord:
        """Quarantine an owned tampered published file without ever touching foreign files."""
        run = self.get_run(run_id)
        if run is None:
            raise StoreStateError(f"Run {run_id!r} not found.")
        expected_run_dir = (output_root / "published" / run.run_id).resolve(strict=False)
        if run.published_path:
            pub = Path(run.published_path)
            if (
                not pub.is_symlink()
                and pub.is_file()
                and pub.resolve(strict=False).is_relative_to(expected_run_dir)
            ):
                q_dir = output_root / "quarantine" / run.run_id
                q_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(pub), str(q_dir / pub.name))
        return self.mark_run_outcome(
            run_id=run_id,
            status="rejected",
            stage="integrity_violation",
            reason=reason,
            model_calls=run.model_calls,
        )

    def get_completed_receipt(self, run_id: str) -> dict[str, Any] | None:
        """Readers use verified completed receipts only; tampered/missing/uncompleted runs return None."""
        ok, payload, _ = self.verify_completed_run_artifacts(run_id)
        return payload if ok else None

    # ------------------------------------------------------------------
    # Tasks table (bounded small records only)
    # ------------------------------------------------------------------
    def upsert_task_record(
        self,
        *,
        run_id: str,
        task_id: str,
        role: str,
        dependency_ids: Sequence[str],
        state: str,
        deadline_at: str | None,
        reservation: dict[str, Any],
        evidence_refs: Sequence[str],
    ) -> None:
        now = _utc_now()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                INSERT INTO tasks(
                    run_id, task_id, role, dependency_ids_json, state,
                    deadline_at, reservation_json, evidence_refs_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, task_id) DO UPDATE SET
                    state = excluded.state,
                    reservation_json = excluded.reservation_json,
                    updated_at = excluded.updated_at
                """,
                (
                    run_id,
                    task_id,
                    role,
                    json.dumps(list(dependency_ids)),
                    state,
                    deadline_at,
                    json.dumps(reservation, sort_keys=True),
                    json.dumps(list(evidence_refs)),
                    now,
                    now,
                ),
            )
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()
