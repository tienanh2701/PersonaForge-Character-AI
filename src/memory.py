"""SQLite-backed Short-Term Conversation & Long-Term Episodic Memory Store."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from src.config import (
    DB_PATH,
    MEMORY_TOP_K,
    RECENCY_HALF_LIFE_HOURS,
    SHORT_TERM_TURNS,
    W_IMPORTANCE,
    W_RECENCY,
    W_SIM,
)
from src.embeddings import OnnxE5Embedder


def _clamp_importance(importance: int) -> int:
    return max(1, min(10, int(importance)))


def _compress_turn_heuristic(user_text: str, assistant_text: str) -> str:
    """Zero-latency heuristic summary of an older conversation turn pair."""
    u = " ".join(user_text.strip().split())
    a = " ".join(assistant_text.strip().split())
    if len(u) > 120:
        u = u[:117].rstrip() + "..."
    if len(a) > 140:
        a = a[:137].rstrip() + "..."
    if u and a:
        return f"Người chơi nói: \"{u}\" -> Nhân vật đáp: \"{a}\""
    return u or a


class MemoryStore:
    """Stores short-term turns and vectorized episodic memories in SQLite."""

    def __init__(
        self,
        db_path: Path | str = DB_PATH,
        embedder: OnnxE5Embedder | None = None,
        short_term_turns: int = SHORT_TERM_TURNS,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or OnnxE5Embedder()
        self.short_term_turns = short_term_turns
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    meta_json TEXT,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages (session_id, id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodic_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    importance INTEGER NOT NULL DEFAULT 5,
                    created_at REAL NOT NULL,
                    embedding_blob BLOB NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_session ON episodic_memories (session_id, id)"
            )
            conn.commit()

    # -----------------------------------------------------------------------
    # Short-Term Messages
    # -----------------------------------------------------------------------
    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        meta: dict[str, Any] | None = None,
    ) -> int:
        now = time.time()
        meta_str = json.dumps(meta, ensure_ascii=False) if meta else None
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (session_id, role, content, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, content, meta_str, now),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def get_recent_messages(
        self,
        session_id: str,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        max_rows = limit if limit is not None else self.short_term_turns * 2
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, meta_json, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, max_rows),
            ).fetchall()

        result: list[dict[str, Any]] = []
        for r in reversed(rows):
            result.append(
                {
                    "id": int(r["id"]),
                    "role": r["role"],
                    "content": r["content"],
                    "meta": json.loads(r["meta_json"]) if r["meta_json"] else {},
                    "created_at": float(r["created_at"]),
                }
            )
        return result

    def count_messages(self, session_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    # -----------------------------------------------------------------------
    # Long-Term Episodic Memories
    # -----------------------------------------------------------------------
    def add_memory(
        self,
        session_id: str,
        text: str,
        importance: int = 5,
    ) -> dict[str, Any]:
        clean_text = " ".join(text.strip().split())
        if not clean_text:
            raise ValueError("Memory text cannot be empty.")

        imp = _clamp_importance(importance)
        now = time.time()

        # Skip exact duplicate in the same session
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT id, text, importance, created_at
                FROM episodic_memories
                WHERE session_id = ? AND text = ?
                LIMIT 1
                """,
                (session_id, clean_text),
            ).fetchone()
            if existing is not None:
                return {
                    "id": int(existing["id"]),
                    "text": existing["text"],
                    "importance": int(existing["importance"]),
                    "created_at": float(existing["created_at"]),
                }

        vec = self.embedder.encode_passages([clean_text])[0].astype(np.float32, copy=False)
        blob = vec.tobytes()

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO episodic_memories (session_id, text, importance, created_at, embedding_blob)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, clean_text, imp, now, blob),
            )
            conn.commit()
            mem_id = int(cur.lastrowid or 0)

        return {
            "id": mem_id,
            "text": clean_text,
            "importance": imp,
            "created_at": now,
        }

    def list_memories(self, session_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, text, importance, created_at
                FROM episodic_memories
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "text": r["text"],
                "importance": int(r["importance"]),
                "created_at": float(r["created_at"]),
            }
            for r in rows
        ]

    def retrieve_memories(
        self,
        session_id: str,
        query: str,
        top_k: int = MEMORY_TOP_K,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k memories scored by 0.50*sim + 0.30*recency + 0.20*importance_norm."""
        if not query or not query.strip() or top_k <= 0:
            return []

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, text, importance, created_at, embedding_blob
                FROM episodic_memories
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchall()

        if not rows:
            return []

        q_vec = self.embedder.encode_query(query).astype(np.float32, copy=False)
        q_dim = q_vec.shape[0]
        now = time.time()
        decay_lambda = math.log(2.0) / max(RECENCY_HALF_LIFE_HOURS, 1e-6)

        vectors: list[np.ndarray] = []
        valid_rows: list[sqlite3.Row] = []
        for r in rows:
            arr = np.frombuffer(r["embedding_blob"], dtype=np.float32)
            if arr.shape[0] == q_dim:
                vectors.append(arr)
                valid_rows.append(r)

        if not valid_rows:
            return []

        mat = np.vstack(vectors)
        raw_sims = mat @ q_vec

        scored: list[dict[str, Any]] = []
        for idx, r in enumerate(valid_rows):
            sim = max(0.0, min(1.0, float(raw_sims[idx])))
            age_hours = max(0.0, (now - float(r["created_at"])) / 3600.0)
            recency = math.exp(-decay_lambda * age_hours)
            imp_norm = _clamp_importance(int(r["importance"])) / 10.0
            final_score = (W_SIM * sim) + (W_RECENCY * recency) + (W_IMPORTANCE * imp_norm)
            scored.append(
                {
                    "id": int(r["id"]),
                    "text": r["text"],
                    "importance": int(r["importance"]),
                    "similarity": round(sim, 4),
                    "recency": round(recency, 4),
                    "score": round(final_score, 4),
                    "created_at": float(r["created_at"]),
                }
            )

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    def consolidate_if_needed(
        self,
        session_id: str,
        max_messages: int | None = None,
    ) -> int:
        """Compress oldest turn pairs into episodic memories when short-term history exceeds limit."""
        limit = max_messages if max_messages is not None else self.short_term_turns * 2
        consolidated = 0

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()

        excess = len(rows) - limit
        if excess <= 0:
            return 0

        # Pop oldest pairs (at least 2 messages per consolidation step)
        to_remove = rows[: max(2, ((excess + 1) // 2) * 2)]
        ids_to_delete: list[int] = []
        idx = 0
        while idx < len(to_remove):
            first = to_remove[idx]
            if idx + 1 < len(to_remove) and first["role"] == "user" and to_remove[idx + 1]["role"] == "assistant":
                second = to_remove[idx + 1]
                summary = _compress_turn_heuristic(first["content"], second["content"])
                if summary:
                    self.add_memory(session_id, summary, importance=6)
                    consolidated += 1
                ids_to_delete.extend([int(first["id"]), int(second["id"])])
                idx += 2
            else:
                summary = _compress_turn_heuristic(first["content"], "")
                if summary:
                    self.add_memory(session_id, summary, importance=5)
                    consolidated += 1
                ids_to_delete.append(int(first["id"]))
                idx += 1

        if ids_to_delete:
            placeholders = ",".join("?" for _ in ids_to_delete)
            with self._connect() as conn:
                conn.execute(
                    f"DELETE FROM messages WHERE id IN ({placeholders})",
                    ids_to_delete,
                )
                conn.commit()

        return consolidated

    def clear_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM episodic_memories WHERE session_id = ?", (session_id,))
            conn.commit()
