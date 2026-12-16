"""Dating-Sim / AI Companion Mechanics & 8,000-Work Light Novel / Visual Novel Dynamic Lorebook."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.config import DATA_DIR, STORAGE_DIR
from src.embeddings import OnnxE5Embedder

NOVEL_LOREBOOK_JSONL = DATA_DIR / "novels" / "novel_lorebook.jsonl"
NOVEL_LOREBOOK_STATS = DATA_DIR / "novels" / "novel_lorebook_stats.json"
NOVEL_LOREBOOK_EMB = STORAGE_DIR / "novel_lorebook_e5.npy"

# ---------------------------------------------------------------------------
# 1. Five Dating-Sim Affection / Relationship Stages
# ---------------------------------------------------------------------------
AFFECTION_STAGES: tuple[dict[str, Any], ...] = (
    {
        "id": "distant",
        "vi_label": "Lạnh nhạt / Đề phòng",
        "min_affinity": -100,
        "max_affinity": -15,
        "behavior_guide": (
            "Giữ khoảng cách rõ rệt, ánh mắt dè chừng, trả lời ngắn gọn thực chất, không chia sẻ chuyện riêng tư."
        ),
    },
    {
        "id": "stranger",
        "vi_label": "Mới quen / Thăm dò",
        "min_affinity": -14,
        "max_affinity": 14,
        "behavior_guide": (
            "Đúng nét tính cách khi mới gặp: quan sát đối phương, phản hồi lịch sự hoặc trêu nhẹ thăm dò, chưa vội bộc lộ điểm yếu."
        ),
    },
    {
        "id": "friend",
        "vi_label": "Thân quen / Đồng hành",
        "min_affinity": 15,
        "max_affinity": 39,
        "behavior_guide": (
            "Trò chuyện tự nhiên, thoải mái đùa qua lại, chủ động hỏi thăm suy nghĩ của đối phương và chia sẻ góc nhìn cá nhân."
        ),
    },
    {
        "id": "crush",
        "vi_label": "Rung động / Trên mức bạn bè",
        "min_affinity": 40,
        "max_affinity": 74,
        "behavior_guide": (
            "Bắt đầu có rung động tinh tế kiểu Dating Sim: để ý từng lời đối phương nói, đôi lúc hơi bối rối/quay mặt đi (nếu Tsundere/Kuudere) hoặc trêu sát gần hơn (nếu Trickster/Genki), quan tâm thật lòng."
        ),
    },
    {
        "id": "devoted",
        "vi_label": "Tri kỷ / Gắn bó sâu sắc",
        "min_affinity": 75,
        "max_affinity": 100,
        "behavior_guide": (
            "Tin tưởng và dành sự dịu dàng đặc biệt riêng cho đối phương; sẵn sàng mở lòng kể nỗi niềm sâu kín và đồng hành vô điều kiện."
        ),
    },
)


def resolve_affection_stage(affinity: int, trust: int = 25) -> dict[str, Any]:
    """Compute discrete Dating-Sim relationship tier from affinity & trust."""
    effective = int(affinity) + max(0, (int(trust) - 50) // 5)
    for stage in AFFECTION_STAGES:
        if stage["min_affinity"] <= effective <= stage["max_affinity"]:
            return dict(stage)
    if effective < -14:
        return dict(AFFECTION_STAGES[0])
    return dict(AFFECTION_STAGES[-1])


# ---------------------------------------------------------------------------
# 2. Player Profile Extractor (0ms Core Memory for AI Companion continuity)
# ---------------------------------------------------------------------------
_NAME_PATTERNS = (
    re.compile(r"(?:tôi|ta|tớ|mình|anh|em)\s+tên(?:\s+là)?\s+([A-ZÀ-Ỹ][a-zà-ỹ]+(?:\s+[A-ZÀ-Ỹ][a-zà-ỹ]+){0,2})"),
    re.compile(r"gọi\s+(?:tôi|ta|tớ|mình|anh|em)\s+là\s+([A-ZÀ-Ỹ][a-zà-ỹ]+(?:\s+[A-ZÀ-Ỹ][a-zà-ỹ]+){0,2})"),
)
_GIFT_PATTERN = re.compile(
    r"(?:tặng|mua\s+cho|biếu|đưa\s+cho)\s+(?:nàng|cô|cậu|em|ngươi|bạn)\s+([^.,!?]{3,55})",
    re.IGNORECASE,
)
_PROMISE_PATTERN = re.compile(
    r"(?:hẹn\s+gặp|tối\s+nay\s+gặp|mai\s+đi|hứa\s+sẽ|thỏa\s+thuận)\s+([^.,!?]{3,65})",
    re.IGNORECASE,
)
_PREF_PATTERN = re.compile(
    r"(?:tôi|ta|tớ|mình|anh)\s+(?:rất\s+)?(?:thích|ghét)\s+([^.,!?]{3,50})",
    re.IGNORECASE,
)


def extract_player_profile_facts(user_message: str) -> list[str]:
    """Extract high-priority Dating-Sim player facts (name, gifts, promises, preferences)."""
    text = " ".join(user_message.strip().split())
    if len(text) < 6:
        return []
    facts: list[str] = []

    for pat in _NAME_PATTERNS:
        m = pat.search(text)
        if m:
            facts.append(f"[Hồ sơ đối phương] Tên của đối phương là {m.group(1).strip()}.")
            break

    m_gift = _GIFT_PATTERN.search(text)
    if m_gift:
        facts.append(f"[Kỷ niệm/Quà tặng] Đối phương đã tặng/đề nghị tặng: {m_gift.group(1).strip()}.")

    m_prom = _PROMISE_PATTERN.search(text)
    if m_prom:
        facts.append(f"[Lời hẹn/Giao ước] Hai người có hẹn/thỏa thuận: {text[:90]}.")

    m_pref = _PREF_PATTERN.search(text)
    if m_pref:
        facts.append(f"[Sở thích đối phương] {m_pref.group(0).strip()}.")

    return facts


# ---------------------------------------------------------------------------
# 3. 8,000-Work Light Novel / Visual Novel Dynamic Lorebook
# ---------------------------------------------------------------------------
class NovelLorebook:
    """Fast NumPy cosine retriever over 8,000 Light Novel, Visual Novel (Date-Sim), and RPG/Manga works."""

    def __init__(
        self,
        embedder: OnnxE5Embedder,
        jsonl_path: Path = NOVEL_LOREBOOK_JSONL,
        emb_path: Path = NOVEL_LOREBOOK_EMB,
        stats_path: Path = NOVEL_LOREBOOK_STATS,
    ) -> None:
        self.embedder = embedder
        self.jsonl_path = Path(jsonl_path)
        self.emb_path = Path(emb_path)
        self.stats_path = Path(stats_path)
        self.records: list[dict[str, Any]] = []
        self.matrix: np.ndarray | None = None
        self._loaded = False

    def ensure_loaded(self) -> bool:
        if self._loaded:
            return bool(self.records)
        self._loaded = True
        if not self.jsonl_path.exists():
            return False
        try:
            recs: list[dict[str, Any]] = []
            with self.jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s:
                        recs.append(json.loads(s))
            self.records = recs
            if self.emb_path.exists():
                mat = np.load(self.emb_path)
                if mat.shape[0] == len(self.records):
                    self.matrix = mat.astype(np.float32)
        except Exception:
            self.records = []
            self.matrix = None
        return bool(self.records)

    @property
    def count(self) -> int:
        self.ensure_loaded()
        return len(self.records)

    def get_stats(self) -> dict[str, Any]:
        if self.stats_path.exists():
            try:
                return json.loads(self.stats_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        self.ensure_loaded()
        return {"total_works": len(self.records)}

    def search(
        self,
        query: str,
        world_id: str | None = None,
        prefer_datesim: bool = True,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Retrieve top_k matching Light Novel / Visual Novel works in ~2ms."""
        t0 = time.perf_counter()
        if not self.ensure_loaded() or not query.strip():
            return {"matches": [], "search_ms": 0.0, "total_works": len(self.records)}

        k = max(1, min(int(top_k), 10))
        if self.matrix is not None and self.embedder.is_onnx:
            q_vec = self.embedder.encode_query(query).astype(np.float32)
            if q_vec.shape[0] == self.matrix.shape[1]:
                scores = self.matrix @ q_vec
                # Soft world & dating-sim relevance boost
                if world_id or prefer_datesim:
                    bonuses = np.zeros(len(self.records), dtype=np.float32)
                    for idx, rec in enumerate(self.records):
                        if world_id and rec.get("world_id") == world_id:
                            bonuses[idx] += 0.05
                        if prefer_datesim and rec.get("is_datesim_romance"):
                            bonuses[idx] += 0.02
                    scores = scores + bonuses
                top_idx = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
                top_idx = top_idx[np.argsort(-scores[top_idx])]
                matches = []
                for idx in top_idx:
                    rec = dict(self.records[int(idx)])
                    rec["similarity"] = round(float(scores[int(idx)]), 4)
                    matches.append(rec)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {"matches": matches, "search_ms": elapsed_ms, "total_works": len(self.records)}

        # Fallback keyword search if ONNX matrix is absent
        q_words = {w for w in query.lower().split() if len(w) >= 2}
        scored: list[tuple[float, dict[str, Any]]] = []
        for rec in self.records:
            blob = f"{rec.get('title', '')} {rec.get('premise', '')} {' '.join(rec.get('genres', []))}".lower()
            hits = sum(1 for w in q_words if w in blob)
            if world_id and rec.get("world_id") == world_id:
                hits += 1.5
            if hits > 0:
                scored.append((float(hits), rec))
        scored.sort(key=lambda x: x[0], reverse=True)
        matches = []
        for sc, rec in scored[:k]:
            item = dict(rec)
            item["similarity"] = round(sc, 3)
            matches.append(item)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"matches": matches, "search_ms": elapsed_ms, "total_works": len(self.records)}
