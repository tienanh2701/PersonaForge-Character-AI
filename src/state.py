"""SQLite-backed Dynamic Psychological State Store with Emotional Inertia."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

from src.config import (
    AFFINITY_MAX,
    AFFINITY_MIN,
    DB_PATH,
    MAX_AFFINITY_DELTA,
    MAX_TRUST_DELTA,
    STRESS_MAX,
    STRESS_MIN,
    TRUST_MAX,
    TRUST_MIN,
    VALID_MOODS,
)

_MOOD_SYNONYMS: dict[str, str] = {
    "neutral": "calm",
    "relaxed": "calm",
    "peaceful": "calm",
    "happy": "amused",
    "playful": "amused",
    "cheerful": "amused",
    "smug": "amused",
    "irritated": "annoyed",
    "frustrated": "annoyed",
    "displeased": "annoyed",
    "furious": "angry",
    "mad": "angry",
    "hostile": "angry",
    "wary": "suspicious",
    "doubtful": "suspicious",
    "distrustful": "suspicious",
    "warm": "touched",
    "grateful": "touched",
    "moved": "touched",
    "affectionate": "touched",
    "melancholic": "sad",
    "lonely": "sad",
    "hurt": "sad",
    "enthusiastic": "excited",
    "eager": "excited",
    "passionate": "excited",
    "cautious": "guarded",
    "defensive": "guarded",
    "nervous": "guarded",
    "fearful": "guarded",
    "tense": "guarded",
    "cold": "guarded",
}

_MOOD_STRESS_DELTA: dict[str, int] = {
    "calm": -5,
    "amused": -6,
    "touched": -6,
    "excited": -2,
    "guarded": 3,
    "suspicious": 5,
    "sad": 4,
    "annoyed": 6,
    "angry": 10,
}


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


def normalize_mood(raw_mood: str | None, fallback: str = "calm") -> str:
    if not raw_mood:
        return fallback if fallback in VALID_MOODS else "calm"
    cleaned = str(raw_mood).strip().lower()
    if cleaned in VALID_MOODS:
        return cleaned
    if cleaned in _MOOD_SYNONYMS:
        return _MOOD_SYNONYMS[cleaned]
    return fallback if fallback in VALID_MOODS else "calm"


def _apply_mood_inertia(
    current_mood: str,
    target_mood: str,
    affinity: int,
    affinity_delta: int,
) -> str:
    """Prevent jarring single-turn emotional whiplash."""
    if current_mood == "angry" and target_mood in ("amused", "touched", "excited"):
        return "guarded" if affinity_delta > 0 else "annoyed"
    if current_mood == "annoyed" and target_mood == "touched" and affinity < 20:
        return "calm"
    if affinity <= -40 and target_mood in ("touched", "excited"):
        return "guarded"
    if current_mood == "suspicious" and target_mood == "touched" and affinity < 10:
        return "guarded"
    return target_mood


class StateStore:
    """Persistent SQLite store for character sessions and psychological states."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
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
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    persona_id TEXT,
                    world_id TEXT,
                    custom_persona TEXT,
                    custom_world TEXT,
                    mood TEXT NOT NULL DEFAULT 'calm',
                    affinity INTEGER NOT NULL DEFAULT 0,
                    trust INTEGER NOT NULL DEFAULT 25,
                    stress INTEGER NOT NULL DEFAULT 20,
                    current_goal TEXT NOT NULL DEFAULT '',
                    scene_context TEXT NOT NULL DEFAULT '',
                    turn_count INTEGER NOT NULL DEFAULT 0,
                    last_thought TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> dict[str, Any]:
        custom_persona = json.loads(row["custom_persona"]) if row["custom_persona"] else None
        custom_world = json.loads(row["custom_world"]) if row["custom_world"] else None
        return {
            "session_id": row["session_id"],
            "persona_id": row["persona_id"],
            "world_id": row["world_id"],
            "custom_persona": custom_persona,
            "custom_world": custom_world,
            "mood": row["mood"],
            "affinity": int(row["affinity"]),
            "trust": int(row["trust"]),
            "stress": int(row["stress"]),
            "current_goal": row["current_goal"] or "",
            "scene_context": row["scene_context"] or "",
            "turn_count": int(row["turn_count"]),
            "last_thought": row["last_thought"] or "",
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
        }

    @staticmethod
    def extract_state_dict(session: dict[str, Any]) -> dict[str, Any]:
        return {
            "mood": session["mood"],
            "affinity": int(session["affinity"]),
            "trust": int(session["trust"]),
            "stress": int(session["stress"]),
            "current_goal": session.get("current_goal", ""),
            "scene_context": session.get("scene_context", ""),
            "turn_count": int(session.get("turn_count", 0)),
            "last_thought": session.get("last_thought", ""),
        }

    def create_session(
        self,
        persona_id: str | None = None,
        world_id: str | None = None,
        custom_persona: dict[str, Any] | None = None,
        custom_world: dict[str, Any] | None = None,
        default_state: dict[str, Any] | None = None,
        current_goal: str = "",
        scene_context: str = "",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        sid = session_id or uuid.uuid4().hex[:12]
        now = time.time()
        ds = default_state or {}
        mood = normalize_mood(ds.get("mood"), fallback="calm")
        affinity = clamp(int(ds.get("affinity", 0)), AFFINITY_MIN, AFFINITY_MAX)
        trust = clamp(int(ds.get("trust", 25)), TRUST_MIN, TRUST_MAX)
        stress = clamp(int(ds.get("stress", 20)), STRESS_MIN, STRESS_MAX)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, persona_id, world_id, custom_persona, custom_world,
                    mood, affinity, trust, stress, current_goal, scene_context,
                    turn_count, last_thought, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, '', ?, ?)
                """,
                (
                    sid,
                    persona_id,
                    world_id,
                    json.dumps(custom_persona, ensure_ascii=False) if custom_persona else None,
                    json.dumps(custom_world, ensure_ascii=False) if custom_world else None,
                    mood,
                    affinity,
                    trust,
                    stress,
                    current_goal.strip(),
                    scene_context.strip(),
                    now,
                    now,
                ),
            )
            conn.commit()
        return self.get_session(sid)  # type: ignore[return-value]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if row is None:
            return None
        return self._row_to_session(row)

    def update_state(
        self,
        session_id: str,
        emotion: str | None = None,
        affinity_delta: int = 0,
        trust_delta: int = 0,
        stress_delta: int | None = None,
        current_goal: str | None = None,
        last_thought: str | None = None,
        increment_turn: bool = True,
    ) -> dict[str, Any]:
        session = self.get_session(session_id)
        if session is None:
            raise KeyError(f"Session '{session_id}' not found.")

        clamped_aff_delta = clamp(affinity_delta, -MAX_AFFINITY_DELTA, MAX_AFFINITY_DELTA)
        clamped_trust_delta = clamp(trust_delta, -MAX_TRUST_DELTA, MAX_TRUST_DELTA)

        new_affinity = clamp(session["affinity"] + clamped_aff_delta, AFFINITY_MIN, AFFINITY_MAX)
        new_trust = clamp(session["trust"] + clamped_trust_delta, TRUST_MIN, TRUST_MAX)

        target_mood = normalize_mood(emotion, fallback=session["mood"])
        new_mood = _apply_mood_inertia(
            current_mood=session["mood"],
            target_mood=target_mood,
            affinity=new_affinity,
            affinity_delta=clamped_aff_delta,
        )

        if stress_delta is None:
            inferred_stress = _MOOD_STRESS_DELTA.get(new_mood, 0)
            if clamped_aff_delta <= -8:
                inferred_stress += 4
            elif clamped_aff_delta >= 8:
                inferred_stress -= 3
            s_delta = inferred_stress
        else:
            s_delta = clamp(stress_delta, -20, 20)

        new_stress = clamp(session["stress"] + s_delta, STRESS_MIN, STRESS_MAX)
        new_turn = session["turn_count"] + (1 if increment_turn else 0)
        new_goal = session["current_goal"] if current_goal is None else current_goal.strip()
        new_thought = session["last_thought"] if last_thought is None else last_thought.strip()
        now = time.time()

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET mood = ?, affinity = ?, trust = ?, stress = ?,
                    current_goal = ?, turn_count = ?, last_thought = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (
                    new_mood,
                    new_affinity,
                    new_trust,
                    new_stress,
                    new_goal,
                    new_turn,
                    new_thought,
                    now,
                    session_id,
                ),
            )
            conn.commit()

        updated = self.get_session(session_id)
        assert updated is not None
        state_out = self.extract_state_dict(updated)
        state_out["applied_affinity_delta"] = clamped_aff_delta
        state_out["applied_trust_delta"] = clamped_trust_delta
        return state_out

    def reset_session(
        self,
        session_id: str,
        default_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        session = self.get_session(session_id)
        if session is None:
            raise KeyError(f"Session '{session_id}' not found.")

        ds = default_state or {}
        mood = normalize_mood(ds.get("mood"), fallback="calm")
        affinity = clamp(int(ds.get("affinity", 0)), AFFINITY_MIN, AFFINITY_MAX)
        trust = clamp(int(ds.get("trust", 25)), TRUST_MIN, TRUST_MAX)
        stress = clamp(int(ds.get("stress", 20)), STRESS_MIN, STRESS_MAX)
        now = time.time()

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET mood = ?, affinity = ?, trust = ?, stress = ?,
                    turn_count = 0, last_thought = '', updated_at = ?
                WHERE session_id = ?
                """,
                (mood, affinity, trust, stress, now, session_id),
            )
            conn.commit()

        updated = self.get_session(session_id)
        assert updated is not None
        return self.extract_state_dict(updated)

    def delete_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            conn.commit()
