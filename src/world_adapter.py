"""Dynamic loader & semantic adapter for Persona Archetypes and World Setting Packs."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.config import PERSONAS_DIR, TAG_TAXONOMY_PATH, WORLDS_DIR
from src.embeddings import OnnxE5Embedder

DEFAULT_FALLBACK_WORLD: dict[str, Any] = {
    "id": "default_world",
    "name": "Thế giới Đời thường Hiện đại",
    "era_category": "Hiện đại",
    "summary": "Bối cảnh đời thường hiện đại, giao tiếp tự nhiên bằng tiếng Việt.",
    "keywords": ["hiện đại", "đời thường", "thành phố"],
    "media_references": [],
    "pronoun_matrix": {
        "stranger_formal": {"self": "tôi", "other": "bạn / anh / chị"},
        "friendly": {"self": "mình / em", "other": "cậu / anh / chị"},
        "hostile": {"self": "tôi", "other": "cô / anh / người kia"},
        "respectful": {"self": "em", "other": "anh / chị"},
    },
    "lexicon": ["quán cà phê", "điện thoại", "phố", "công việc"],
    "currency_and_time": {"currency": "đồng / tiền mặt", "time_units": "phút, giờ"},
    "social_norms_and_taboos": ["Tôn trọng không gian cá nhân khi mới quen."],
    "knowledge_boundaries": {
        "known_concepts": ["đời sống đô thị hiện đại"],
        "forbidden_modern_concepts": [],
    },
    "ambient_events": [
        "Trời bất chợt đổ cơn mưa rào ngoài cửa sổ.",
        "Chuông điện thoại reo vang giữa không gian yên tĩnh.",
    ],
    "sample_utterances": [],
}

DEFAULT_FALLBACK_PERSONA: dict[str, Any] = {
    "id": "default_persona",
    "name": "Nhân vật Nữ Mặc định",
    "short_label": "Trầm tĩnh",
    "archetype": "Balanced",
    "gender": "female",
    "summary": "Một cô gái thông minh, tinh tế, nói chuyện tự nhiên và có chiều sâu cảm xúc.",
    "manga_manhwa_references": [],
    "big_five": {
        "openness": 60,
        "conscientiousness": 65,
        "extraversion": 45,
        "agreeableness": 55,
        "neuroticism": 35,
    },
    "core_values": ["Chân thành", "Độc lập"],
    "fears_and_triggers": {
        "likes": ["Sự tôn trọng", "Trò chuyện sâu sắc"],
        "dislikes": ["Sự giả tạo"],
        "triggers_anger": ["Bị phản bội hoặc xúc phạm"],
        "builds_trust": ["Giữ lời hứa", "Lắng nghe thật lòng"],
    },
    "default_state": {"mood": "calm", "affinity": 0, "trust": 25, "stress": 20},
    "speech_style": {
        "sentence_length": "vừa phải, tự nhiên",
        "tone": "nhẹ nhàng nhưng sắc sảo",
        "catchphrases": [],
        "behavioral_tics": [],
        "emotional_expression": "tinh tế, rõ ràng",
    },
    "few_shot_examples": [],
}


def _world_to_embed_text(world: dict[str, Any]) -> str:
    parts = [
        str(world.get("name", "")),
        str(world.get("era_category", "")),
        str(world.get("summary", "")),
        " ".join(str(k) for k in (world.get("keywords") or [])),
        " ".join(str(x) for x in (world.get("lexicon") or [])[:15]),
        " ".join(str(m) for m in (world.get("media_references") or [])),
    ]
    return " | ".join(p for p in parts if p.strip())


def _persona_to_embed_text(persona: dict[str, Any]) -> str:
    style = persona.get("speech_style") or {}
    parts = [
        str(persona.get("name", "")),
        str(persona.get("short_label", "")),
        str(persona.get("archetype", "")),
        str(persona.get("summary", "")),
        " ".join(str(v) for v in (persona.get("core_values") or [])),
        str(style.get("tone", "")),
        str(style.get("emotional_expression", "")),
    ]
    return " | ".join(p for p in parts if p.strip())


def _infer_gender(custom_desc: str, default_gender: str = "female") -> str:
    lower = f" {custom_desc.lower()} "
    male_markers = (
        " nhân vật nam ",
        " đàn ông ",
        " chàng trai ",
        " anh chàng ",
        " thiếu niên ",
        " lão ông ",
        " male ",
        " boy ",
        " man ",
    )
    female_markers = (
        " nhân vật nữ ",
        " cô gái ",
        " phụ nữ ",
        " thiếu nữ ",
        " nữ nhân ",
        " nàng ",
        " female ",
        " girl ",
        " woman ",
    )
    if any(m in lower for m in female_markers):
        return "female"
    if any(m in lower for m in male_markers):
        return "male"
    return default_gender


class WorldAdapter:
    """Loads persona/world packs dynamically and matches free-text descriptions via E5."""

    def __init__(
        self,
        worlds_dir: Path | str = WORLDS_DIR,
        personas_dir: Path | str = PERSONAS_DIR,
        tag_taxonomy_path: Path | str = TAG_TAXONOMY_PATH,
        embedder: OnnxE5Embedder | None = None,
    ) -> None:
        self.worlds_dir = Path(worlds_dir)
        self.personas_dir = Path(personas_dir)
        self.tag_taxonomy_path = Path(tag_taxonomy_path)
        self.embedder = embedder or OnnxE5Embedder()

        self._worlds_sig: tuple[tuple[str, float], ...] = ()
        self._worlds_cache: dict[str, dict[str, Any]] = {}
        self._world_ids_order: list[str] = []
        self._world_embs: np.ndarray | None = None

        self._personas_sig: tuple[tuple[str, float], ...] = ()
        self._personas_cache: dict[str, dict[str, Any]] = {}
        self._persona_ids_order: list[str] = []
        self._persona_embs: np.ndarray | None = None

        self._tags_mtime: float = -1.0
        self._tag_taxonomy_cache: dict[str, Any] = {"categories": {}, "tags": [], "total_tags": 0}
        self._tag_lookup: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _dir_signature(directory: Path) -> tuple[tuple[str, float], ...]:
        if not directory.exists():
            return ()
        items: list[tuple[str, float]] = []
        for path in sorted(directory.glob("*.json")):
            try:
                items.append((path.name, path.stat().st_mtime))
            except OSError:
                continue
        return tuple(items)

    def _reload_worlds_if_needed(self) -> None:
        sig = self._dir_signature(self.worlds_dir)
        if sig == self._worlds_sig:
            return

        loaded: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        if self.worlds_dir.exists():
            for path in sorted(self.worlds_dir.glob("*.json")):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        wid = str(data.get("id") or path.stem)
                        data["id"] = wid
                        loaded[wid] = data
                        order.append(wid)
                except Exception:
                    continue

        self._worlds_sig = sig
        self._worlds_cache = loaded
        self._world_ids_order = order
        self._world_embs = None

    def _reload_personas_if_needed(self) -> None:
        sig = self._dir_signature(self.personas_dir)
        if sig == self._personas_sig:
            return

        loaded: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        if self.personas_dir.exists():
            for path in sorted(self.personas_dir.glob("*.json")):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        pid = str(data.get("id") or path.stem)
                        data["id"] = pid
                        data.setdefault("gender", "female")
                        loaded[pid] = data
                        order.append(pid)
                except Exception:
                    continue

        self._personas_sig = sig
        self._personas_cache = loaded
        self._persona_ids_order = order
        self._persona_embs = None

    def _ensure_world_embeddings(self) -> None:
        self._reload_worlds_if_needed()
        if self._world_embs is not None or not self._world_ids_order:
            return
        texts = [_world_to_embed_text(self._worlds_cache[wid]) for wid in self._world_ids_order]
        self._world_embs = self.embedder.encode_passages(texts)

    def _ensure_persona_embeddings(self) -> None:
        self._reload_personas_if_needed()
        if self._persona_embs is not None or not self._persona_ids_order:
            return
        texts = [_persona_to_embed_text(self._personas_cache[pid]) for pid in self._persona_ids_order]
        self._persona_embs = self.embedder.encode_passages(texts)

    def list_worlds(self) -> list[dict[str, Any]]:
        self._reload_worlds_if_needed()
        return [copy.deepcopy(self._worlds_cache[wid]) for wid in self._world_ids_order]

    def list_personas(self) -> list[dict[str, Any]]:
        self._reload_personas_if_needed()
        return [copy.deepcopy(self._personas_cache[pid]) for pid in self._persona_ids_order]

    def get_world(self, world_id: str) -> dict[str, Any] | None:
        self._reload_worlds_if_needed()
        found = self._worlds_cache.get(world_id)
        return copy.deepcopy(found) if found is not None else None

    def get_persona(self, persona_id: str) -> dict[str, Any] | None:
        self._reload_personas_if_needed()
        found = self._personas_cache.get(persona_id)
        return copy.deepcopy(found) if found is not None else None

    @staticmethod
    def _normalize_tag_key(raw: str) -> str:
        return " ".join(str(raw).strip().lower().replace("_", " ").replace("-", " ").split())

    def load_tag_taxonomy(self) -> dict[str, Any]:
        """Dynamically load and cache persona_ai/data/tags/manga_personality_tags.json."""
        if not self.tag_taxonomy_path.exists():
            return {"categories": {}, "tags": [], "total_tags": 0}

        try:
            mtime = self.tag_taxonomy_path.stat().st_mtime
        except OSError:
            return copy.deepcopy(self._tag_taxonomy_cache)

        if mtime == self._tags_mtime and self._tag_lookup:
            return copy.deepcopy(self._tag_taxonomy_cache)

        try:
            raw = json.loads(self.tag_taxonomy_path.read_text(encoding="utf-8"))
        except Exception:
            return copy.deepcopy(self._tag_taxonomy_cache)

        flat_tags: list[dict[str, Any]] = []
        categories_raw = raw.get("categories") if isinstance(raw, dict) else None

        if isinstance(raw, dict) and isinstance(raw.get("tags"), list):
            flat_tags = [t for t in raw["tags"] if isinstance(t, dict)]
        elif isinstance(categories_raw, dict):
            for cat_key, cat_val in categories_raw.items():
                if isinstance(cat_val, list):
                    for item in cat_val:
                        if isinstance(item, dict):
                            item_copy = dict(item)
                            item_copy.setdefault("category", cat_key)
                            flat_tags.append(item_copy)
                elif isinstance(cat_val, dict) and isinstance(cat_val.get("tags"), list):
                    for item in cat_val["tags"]:
                        if isinstance(item, dict):
                            item_copy = dict(item)
                            item_copy.setdefault("category", cat_key)
                            flat_tags.append(item_copy)
        elif isinstance(categories_raw, list):
            for cat_obj in categories_raw:
                if isinstance(cat_obj, dict) and isinstance(cat_obj.get("tags"), list):
                    cat_key = str(cat_obj.get("id") or cat_obj.get("name") or "general")
                    for item in cat_obj["tags"]:
                        if isinstance(item, dict):
                            item_copy = dict(item)
                            item_copy.setdefault("category", cat_key)
                            flat_tags.append(item_copy)

        lookup: dict[str, dict[str, Any]] = {}
        for tag in flat_tags:
            tid = str(tag.get("id") or "").strip()
            label = str(tag.get("label") or tid).strip()
            if tid:
                lookup[tid.lower()] = tag
                lookup[self._normalize_tag_key(tid)] = tag
            if label:
                lookup[label.lower()] = tag
                lookup[self._normalize_tag_key(label)] = tag
                # Also index slash-separated aliases like "Bokukko / Tomboy"
                if "/" in label:
                    for part in label.split("/"):
                        p = part.strip()
                        if p:
                            lookup[p.lower()] = tag
                            lookup[self._normalize_tag_key(p)] = tag

        normalized: dict[str, Any] = dict(raw) if isinstance(raw, dict) else {}
        normalized["tags"] = flat_tags
        normalized["total_tags"] = len(flat_tags)
        if "categories" not in normalized:
            grouped: dict[str, list[dict[str, Any]]] = {}
            for tag in flat_tags:
                grouped.setdefault(str(tag.get("category", "general")), []).append(tag)
            normalized["categories"] = grouped

        self._tags_mtime = mtime
        self._tag_taxonomy_cache = normalized
        self._tag_lookup = lookup
        return copy.deepcopy(self._tag_taxonomy_cache)

    def resolve_tags(self, tag_list: list[str] | None) -> list[dict[str, Any]]:
        """Resolve a list of tag IDs or labels against the manga personality taxonomy."""
        if not tag_list:
            return []
        self.load_tag_taxonomy()

        resolved: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for raw_tag in tag_list:
            text = str(raw_tag or "").strip()
            if not text:
                continue
            found = self._tag_lookup.get(text.lower()) or self._tag_lookup.get(
                self._normalize_tag_key(text)
            )
            if found is not None:
                fid = str(found.get("id") or found.get("label") or text).lower()
                if fid not in seen_ids:
                    seen_ids.add(fid)
                    resolved.append(copy.deepcopy(found))
            else:
                slug = text.lower().replace(" ", "_")
                if slug not in seen_ids:
                    seen_ids.add(slug)
                    resolved.append(
                        {
                            "id": slug,
                            "label": text,
                            "category": "custom",
                            "vi_name": text,
                            "description": "",
                            "speech_cues": [],
                            "thought_pattern": "",
                        }
                    )
        return resolved

    def resolve_world(
        self,
        world_id: str | None = None,
        custom_world_desc: str | None = None,
    ) -> dict[str, Any]:
        """Resolve a preset world or blend a free-text description with the closest world scaffold."""
        self._reload_worlds_if_needed()

        if world_id and world_id in self._worlds_cache and not (custom_world_desc and custom_world_desc.strip()):
            return copy.deepcopy(self._worlds_cache[world_id])

        if custom_world_desc and custom_world_desc.strip():
            desc = custom_world_desc.strip()
            scaffold: dict[str, Any] = copy.deepcopy(DEFAULT_FALLBACK_WORLD)
            best_sim = 0.0

            if world_id and world_id in self._worlds_cache:
                scaffold = copy.deepcopy(self._worlds_cache[world_id])
                best_sim = 1.0
            elif self._world_ids_order:
                self._ensure_world_embeddings()
                if self._world_embs is not None and self._world_embs.shape[0] > 0:
                    q_vec = self.embedder.encode_query(desc)
                    sims = self._world_embs @ q_vec
                    best_idx = int(np.argmax(sims))
                    best_sim = float(sims[best_idx])
                    best_wid = self._world_ids_order[best_idx]
                    scaffold = copy.deepcopy(self._worlds_cache[best_wid])

            merged = copy.deepcopy(scaffold)
            merged["id"] = "custom_world"
            merged["name"] = f"Thế giới Tùy chỉnh (nền: {scaffold.get('name', 'Cơ bản')})"
            merged["summary"] = desc
            merged["is_custom"] = True
            merged["scaffold_world_id"] = scaffold.get("id", "default_world")
            merged["scaffold_similarity"] = round(best_sim, 4)
            return merged

        if self._world_ids_order:
            return copy.deepcopy(self._worlds_cache[self._world_ids_order[0]])
        return copy.deepcopy(DEFAULT_FALLBACK_WORLD)

    def _collect_persona_tag_names(
        self,
        persona: dict[str, Any],
        extra_tags: list[str] | None = None,
    ) -> list[str]:
        raw: list[str] = []
        for t in (extra_tags or []):
            s = str(t).strip()
            if s:
                raw.append(s)
        for t in (persona.get("tags") or []):
            s = str(t).strip()
            if s:
                raw.append(s)
        dt = persona.get("dere_tags")
        if isinstance(dt, dict):
            prim = str(dt.get("primary") or "").strip()
            if prim:
                raw.append(prim)
            for sec in (dt.get("secondary") or []):
                s = str(sec).strip()
                if s:
                    raw.append(s)
        elif isinstance(dt, list):
            for item in dt:
                s = str(item).strip()
                if s:
                    raw.append(s)

        seen: set[str] = set()
        deduped: list[str] = []
        for item in raw:
            key = self._normalize_tag_key(item)
            if key not in seen:
                seen.add(key)
                deduped.append(item)
        return deduped

    def resolve_persona(
        self,
        persona_id: str | None = None,
        custom_persona_desc: str | None = None,
        custom_name: str | None = None,
        custom_dere_tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Resolve a preset persona or blend a free-text description with the closest archetype."""
        self._reload_personas_if_needed()

        cleaned_dere_tags = [str(t).strip() for t in (custom_dere_tags or []) if str(t).strip()]

        if persona_id and persona_id in self._personas_cache and not (custom_persona_desc and custom_persona_desc.strip()):
            persona = copy.deepcopy(self._personas_cache[persona_id])
            if custom_name and custom_name.strip():
                persona["name"] = custom_name.strip()
            if cleaned_dere_tags:
                persona["dere_tags"] = {
                    "primary": cleaned_dere_tags[0],
                    "secondary": cleaned_dere_tags[1:],
                    "vi_note": f"Tag tùy chỉnh: {', '.join(cleaned_dere_tags)}",
                }
            persona.setdefault("gender", "female")
            all_tags = self._collect_persona_tag_names(persona, cleaned_dere_tags)
            persona["tags"] = all_tags
            persona["resolved_tags"] = self.resolve_tags(all_tags)
            return persona

        if custom_persona_desc and custom_persona_desc.strip():
            desc = custom_persona_desc.strip()
            scaffold: dict[str, Any] = copy.deepcopy(DEFAULT_FALLBACK_PERSONA)
            best_sim = 0.0

            if persona_id and persona_id in self._personas_cache:
                scaffold = copy.deepcopy(self._personas_cache[persona_id])
                best_sim = 1.0
            elif self._persona_ids_order:
                self._ensure_persona_embeddings()
                if self._persona_embs is not None and self._persona_embs.shape[0] > 0:
                    q_text = f"{desc} {' '.join(cleaned_dere_tags)}".strip()
                    q_vec = self.embedder.encode_query(q_text)
                    sims = self._persona_embs @ q_vec
                    best_idx = int(np.argmax(sims))
                    best_sim = float(sims[best_idx])
                    best_pid = self._persona_ids_order[best_idx]
                    scaffold = copy.deepcopy(self._personas_cache[best_pid])

            merged = copy.deepcopy(scaffold)
            merged["id"] = "custom_persona"
            merged["name"] = (custom_name or "").strip() or "Nhân vật Tùy chỉnh"
            merged["short_label"] = cleaned_dere_tags[0] if cleaned_dere_tags else "Tùy chỉnh"
            merged["archetype"] = f"Custom ({scaffold.get('archetype', 'Balanced')})"
            merged["gender"] = _infer_gender(desc, default_gender=str(scaffold.get("gender", "female")))
            merged["summary"] = desc
            merged["is_custom"] = True
            merged["scaffold_persona_id"] = scaffold.get("id", "default_persona")
            merged["scaffold_similarity"] = round(best_sim, 4)
            if cleaned_dere_tags:
                merged["dere_tags"] = {
                    "primary": cleaned_dere_tags[0],
                    "secondary": cleaned_dere_tags[1:],
                    "vi_note": f"Phong cách Anime/Manga tùy chọn: {', '.join(cleaned_dere_tags)}",
                }
                merged["tags"] = cleaned_dere_tags
            else:
                merged["tags"] = self._collect_persona_tag_names(merged)
            merged["resolved_tags"] = self.resolve_tags(merged["tags"])
            # Clear preset few-shots so custom personality isn't overridden by another preset's dialogue
            merged["few_shot_examples"] = []
            return merged

        if self._persona_ids_order:
            p = copy.deepcopy(self._personas_cache[self._persona_ids_order[0]])
            p.setdefault("gender", "female")
            if cleaned_dere_tags:
                p["dere_tags"] = {
                    "primary": cleaned_dere_tags[0],
                    "secondary": cleaned_dere_tags[1:],
                    "vi_note": f"Tag tùy chỉnh: {', '.join(cleaned_dere_tags)}",
                }
            all_tags = self._collect_persona_tag_names(p, cleaned_dere_tags)
            p["tags"] = all_tags
            p["resolved_tags"] = self.resolve_tags(all_tags)
            return p

        fallback = copy.deepcopy(DEFAULT_FALLBACK_PERSONA)
        if cleaned_dere_tags:
            fallback["tags"] = cleaned_dere_tags
            fallback["resolved_tags"] = self.resolve_tags(cleaned_dere_tags)
        return fallback
