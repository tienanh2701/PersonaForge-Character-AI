"""Stateful Character AI Engine (PersonaForge) with Streaming Tag Parser."""

from __future__ import annotations

import re
import time
from typing import Any, Iterator

from src.config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_REPEAT_PENALTY,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    MEMORY_TOP_K,
    SHORT_TERM_TURNS,
    VALID_MOODS,
)
from src.datesim import (
    NovelLorebook,
    extract_player_profile_facts,
    resolve_affection_stage,
)
from src.embeddings import OnnxE5Embedder
from src.llm_client import LLMClient
from src.memory import MemoryStore
from src.state import StateStore, normalize_mood
from src.world_adapter import WorldAdapter

_EMOTION_RE = re.compile(r"emotion\s*=\s*['\"]?([a-zA-Z_]+)['\"]?", re.IGNORECASE)
_AFFINITY_RE = re.compile(r"affinity_delta\s*=\s*['\"]?([+-]?\d+)['\"]?", re.IGNORECASE)
_TRUST_RE = re.compile(r"trust_delta\s*=\s*['\"]?([+-]?\d+)['\"]?", re.IGNORECASE)
_TRAILING_BROKEN_TAG_RE = re.compile(r"(?:\s*\[/?(?:REPLY|THOUGHT|STATE)?\]?)+\s*$", re.IGNORECASE)
_LEAKED_TAG_BLOCK_RE = re.compile(
    r"\[/?(?:THOUGHT|STATE|REPLY)[^\]]*\]"
    r"|\b(?:emotion|affinity_delta|trust_delta)\s*=\s*['\"]?[+-]?[a-zA-Z0-9_]+['\"]?",
    re.IGNORECASE,
)


def _sanitize_reply(text: str) -> str:
    """Guarantee zero leaked control tags, state attributes, or literal '*...*' placeholders reach dialogue."""
    cleaned = _LEAKED_TAG_BLOCK_RE.sub(" ", text)
    cleaned = re.sub(r"\*\s*\.{2,}\s*\*", "", cleaned)
    cleaned = _TRAILING_BROKEN_TAG_RE.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned

_FACT_MARKERS = (
    "tôi tên",
    "ta tên",
    "mình tên",
    "em tên",
    "anh tên",
    "tên tôi là",
    "tên ta là",
    "gọi tôi là",
    "gọi ta là",
    "bí mật",
    "hứa",
    "tặng",
    "mật khẩu",
    "chìa khóa",
    "nhớ nhé",
    "đừng quên",
    "đến từ",
    "nhiệm vụ",
    "thích nhất",
    "ghét nhất",
)

_CLOSING_REPLY_TAG = "[/REPLY]"
_OPENING_TAGS = ("[THOUGHT]", "[STATE", "[REPLY]")


def _trailing_partial_len(text: str, targets: tuple[str, ...]) -> int:
    """Return length of the longest suffix of text that is a prefix of any target tag."""
    if not text:
        return 0
    upper = text.upper()
    max_len = 0
    for target in targets:
        t_upper = target.upper()
        limit = min(len(upper), len(t_upper) - 1)
        for k in range(limit, 0, -1):
            if upper.endswith(t_upper[:k]):
                if k > max_len:
                    max_len = k
                break
    return max_len


def _parse_state_attrs(attr_str: str) -> tuple[str, int, int]:
    emotion = "calm"
    affinity_delta = 0
    trust_delta = 0

    m_em = _EMOTION_RE.search(attr_str)
    if m_em:
        emotion = normalize_mood(m_em.group(1), fallback="calm")
    m_aff = _AFFINITY_RE.search(attr_str)
    if m_aff:
        try:
            affinity_delta = int(m_aff.group(1))
        except ValueError:
            affinity_delta = 0
    m_tr = _TRUST_RE.search(attr_str)
    if m_tr:
        try:
            trust_delta = int(m_tr.group(1))
        except ValueError:
            trust_delta = 0
    return emotion, affinity_delta, trust_delta


class StreamTagParser:
    """Incremental parser for `[THOUGHT]...[/THOUGHT][STATE ...][REPLY]...[/REPLY]`.

    Safely handles tags split across arbitrary token chunk boundaries and falls back
    gracefully to plain-text reply streaming if the model omits tags.
    """

    def __init__(self) -> None:
        self.mode: str = "SEEKING"
        self.buffer: str = ""
        self.thought: str = ""
        self.emotion: str = "calm"
        self.affinity_delta: int = 0
        self.trust_delta: int = 0
        self.state_emitted: bool = False
        self.thought_emitted: bool = False
        self.reply_parts: list[str] = []

    def feed(self, chunk: str) -> list[dict[str, Any]]:
        if not chunk:
            return []
        self.buffer += chunk
        events: list[dict[str, Any]] = []

        while True:
            if self.mode == "DONE":
                self.buffer = ""
                break

            if self.mode == "FALLBACK_PLAIN":
                if self.buffer:
                    token = self.buffer
                    self.buffer = ""
                    self.reply_parts.append(token)
                    events.append({"type": "reply_token", "token": token})
                break

            if self.mode == "SEEKING":
                stripped = self.buffer.lstrip()
                upper = self.buffer.upper()
                idx_th = upper.find("[THOUGHT]")
                idx_st = upper.find("[STATE")
                idx_rp = upper.find("[REPLY]")

                found = [(i, name) for i, name in ((idx_th, "TH"), (idx_st, "ST"), (idx_rp, "RP")) if i != -1]
                if found:
                    pos, kind = min(found, key=lambda x: x[0])
                    if kind == "TH":
                        self.buffer = self.buffer[pos + len("[THOUGHT]") :]
                        self.mode = "IN_THOUGHT"
                        continue
                    if kind == "ST":
                        self.buffer = self.buffer[pos + len("[STATE") :]
                        self.mode = "IN_STATE"
                        continue
                    if kind == "RP":
                        self.buffer = self.buffer[pos + len("[REPLY]") :]
                        self.mode = "IN_REPLY"
                        continue

                # Check if buffer could still be a partial opening tag
                if stripped.startswith("[") and len(stripped) < 16:
                    break
                if _trailing_partial_len(self.buffer, _OPENING_TAGS) > 0 and len(self.buffer) < 40:
                    break

                # If no tags appeared after enough text and we haven't seen any structured tag yet, fallback
                if not self.thought_emitted and not self.state_emitted and len(stripped) >= 24 and "[" not in stripped:
                    self.mode = "FALLBACK_PLAIN"
                    continue
                break

            if self.mode == "IN_THOUGHT":
                upper = self.buffer.upper()
                idx_end = upper.find("[/THOUGHT]")
                if idx_end != -1:
                    self.thought = self.buffer[:idx_end].strip()
                    self.buffer = self.buffer[idx_end + len("[/THOUGHT]") :]
                    self.thought_emitted = True
                    events.append({"type": "thought", "thought": self.thought})
                    self.mode = "SEEKING"
                    continue

                # Recover if model forgot [/THOUGHT] and jumped straight to [STATE or [REPLY]
                idx_st = upper.find("[STATE")
                idx_rp = upper.find("[REPLY]")
                alt = [i for i in (idx_st, idx_rp) if i != -1]
                if alt:
                    cut = min(alt)
                    self.thought = self.buffer[:cut].strip()
                    self.buffer = self.buffer[cut:]
                    self.thought_emitted = True
                    events.append({"type": "thought", "thought": self.thought})
                    self.mode = "SEEKING"
                    continue
                break

            if self.mode == "IN_STATE":
                idx_close = self.buffer.find("]")
                if idx_close != -1:
                    attr_str = self.buffer[:idx_close]
                    self.buffer = self.buffer[idx_close + 1 :]
                    em, aff, tr = _parse_state_attrs(attr_str)
                    self.emotion = em
                    self.affinity_delta = aff
                    self.trust_delta = tr
                    self.state_emitted = True
                    events.append(
                        {
                            "type": "state",
                            "emotion": em,
                            "affinity_delta": aff,
                            "trust_delta": tr,
                        }
                    )
                    self.mode = "SEEKING"
                    continue
                break

            if self.mode == "IN_REPLY":
                upper = self.buffer.upper()
                idx_end = upper.find(_CLOSING_REPLY_TAG)
                idx_short = self.buffer.find("[/]")
                if idx_short != -1 and (idx_end == -1 or idx_short < idx_end):
                    idx_end = idx_short
                if idx_end != -1:
                    piece = self.buffer[:idx_end]
                    if not self.reply_parts:
                        piece = piece.lstrip()
                    if piece:
                        self.reply_parts.append(piece)
                        events.append({"type": "reply_token", "token": piece})
                    self.buffer = ""
                    self.mode = "DONE"
                    break

                hold = _trailing_partial_len(self.buffer, (_CLOSING_REPLY_TAG, "[/]"))
                emit_len = len(self.buffer) - hold
                if emit_len > 0:
                    piece = self.buffer[:emit_len]
                    if not self.reply_parts:
                        piece = piece.lstrip()
                    self.buffer = self.buffer[emit_len:]
                    if piece:
                        self.reply_parts.append(piece)
                        events.append({"type": "reply_token", "token": piece})
                break

        return events

    def finalize(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []

        if self.mode == "IN_THOUGHT" and self.buffer.strip():
            # Model never closed [/THOUGHT] and never produced [REPLY]
            self.thought = self.buffer.strip()
            self.thought_emitted = True
            events.append({"type": "thought", "thought": self.thought})
            self.buffer = ""
        elif self.mode == "IN_STATE" and self.buffer.strip():
            em, aff, tr = _parse_state_attrs(self.buffer)
            self.emotion = em
            self.affinity_delta = aff
            self.trust_delta = tr
            self.state_emitted = True
            events.append(
                {
                    "type": "state",
                    "emotion": em,
                    "affinity_delta": aff,
                    "trust_delta": tr,
                }
            )
            self.buffer = ""
        elif self.mode in ("IN_REPLY", "FALLBACK_PLAIN") and self.buffer:
            piece = self.buffer.rstrip()
            if not self.reply_parts:
                piece = piece.lstrip()
            if piece:
                self.reply_parts.append(piece)
                events.append({"type": "reply_token", "token": piece})
            self.buffer = ""
        elif self.mode == "SEEKING" and self.buffer.strip() and not self.reply_parts:
            piece = self.buffer.strip()
            self.reply_parts.append(piece)
            events.append({"type": "reply_token", "token": piece})
            self.buffer = ""

        if not self.state_emitted:
            self.state_emitted = True
            events.append(
                {
                    "type": "state",
                    "emotion": self.emotion,
                    "affinity_delta": self.affinity_delta,
                    "trust_delta": self.trust_delta,
                }
            )

        final_reply = "".join(self.reply_parts).strip()
        if not self.thought and "[/THOUGHT]" in final_reply.upper():
            idx_th = final_reply.upper().find("[/THOUGHT]")
            candidate_th = final_reply[:idx_th].strip()
            rest = final_reply[idx_th + len("[/THOUGHT]") :].strip()
            if candidate_th:
                self.thought = _sanitize_reply(candidate_th)
            if rest:
                final_reply = rest
        final_reply = _sanitize_reply(final_reply)
        self.thought = _sanitize_reply(self.thought)
        if not final_reply and self.thought:
            final_reply = self.thought
            self.thought = ""

        events.append(
            {
                "type": "done",
                "thought": self.thought,
                "emotion": self.emotion,
                "affinity_delta": self.affinity_delta,
                "trust_delta": self.trust_delta,
                "reply": final_reply,
            }
        )
        self.mode = "DONE"
        return events


def parse_tagged_output(raw_text: str) -> dict[str, Any]:
    """Parse a complete LLM response using StreamTagParser for full consistency."""
    parser = StreamTagParser()
    parser.feed(raw_text)
    events = parser.finalize()
    done_ev = next((e for e in reversed(events) if e.get("type") == "done"), None)
    if done_ev is None:
        return {
            "thought": "",
            "emotion": "calm",
            "affinity_delta": 0,
            "trust_delta": 0,
            "state_emitted": False,
            "reply": raw_text.strip(),
        }
    return {
        "thought": done_ev["thought"],
        "emotion": done_ev["emotion"],
        "affinity_delta": done_ev["affinity_delta"],
        "trust_delta": done_ev["trust_delta"],
        "state_emitted": parser.state_emitted,
        "reply": done_ev["reply"],
    }


def _pick_single_pronoun(raw: str, default: str) -> str:
    """Pick one clean canonical pronoun from a slash-separated list like 'ta / tiểu nữ / bổn cô nương'."""
    text = str(raw or "").strip()
    if not text:
        return default
    parts = [p.strip() for p in re.split(r"[/,|]", text) if p.strip()]
    return parts[0] if parts else default


def _extract_pronoun_pair(world: dict[str, Any], affinity: int, mood: str) -> tuple[str, str, str]:
    """Return (register_label, self_pronoun, other_pronoun) tailored to world & relationship."""
    matrix = world.get("pronoun_matrix") or {}
    if mood in ("angry", "annoyed") or affinity <= -25:
        pair = matrix.get("hostile") or matrix.get("stranger_formal")
        label = "Khó chịu/Cảnh giác"
    elif affinity >= 25 or mood in ("touched", "amused"):
        pair = matrix.get("friendly") or matrix.get("stranger_formal")
        label = "Thân thiết/Cởi mở"
    else:
        pair = matrix.get("stranger_formal") or matrix.get("friendly")
        label = "Xã giao/Lần đầu"

    if isinstance(pair, dict):
        self_p = _pick_single_pronoun(pair.get("self", ""), "tôi")
        other_p = _pick_single_pronoun(pair.get("other", ""), "bạn")
        return label, self_p, other_p
    return "Tự nhiên", "tôi", "bạn"


def _select_active_pronoun(world: dict[str, Any], affinity: int, mood: str) -> str:
    label, self_p, other_p = _extract_pronoun_pair(world, affinity=affinity, mood=mood)
    return f"{label}: LUÔN tự xưng '{self_p}', gọi người chơi là '{other_p}'"


_PRAISE_CUES = (
    "xinh đẹp", "người đẹp", "tài năng", "mạnh mẽ", "giỏi", "tuyệt vời", "thông minh",
    "ngưỡng mộ", "cảm ơn", "đa tạ", "cám ơn", "tặng", "quà", "bảo kiếm", "yêu", "thích nàng",
    "thích cô", "thích em", "tin tưởng", "đồng ý", "thỏa thuận", "hợp tác", "bảo vệ", "xin lỗi",
    "trà sữa", "mua cho", "vui phết", "đi chung", "thư viện chung", "rất vui", "che chắn",
)
_HOSTILE_CUES = (
    "ngu", "vô dụng", "cút", "giết", "đánh", "lừa", "phản bội", "ghét", "đồ khốn",
    "xấu xí", "yếu đuối", "đe dọa", "chĩa kiếm", "tấn công", "cướp", "dối trá", "kẻ thù",
    "biến đi", "vớ vẩn", "đừng hòng", "không tin", "xéo",
)
_REQUEST_CUES = (
    "giúp", "nhờ", "mong muốn", "điều kiện", "muốn gì", "cần gì", "hỏi", "cho biết", "tại sao",
    "báo cáo", "tình trạng", "đang đọc", "quyển gì",
)


def _refine_state_with_context(
    user_message: str,
    thought: str,
    emotion: str,
    affinity_delta: int,
    trust_delta: int,
    state_emitted: bool,
    persona: dict[str, Any],
) -> tuple[str, int, int]:
    """Sanity-guard and refine [STATE] so 3B models never hallucinate hostile negative deltas on friendly turns."""
    low_msg = user_message.lower()
    low_all = f"{low_msg} {thought.lower()}"
    pid = str(persona.get("id") or "").lower()

    has_hostile = any(k in low_msg for k in _HOSTILE_CUES)
    has_praise = any(k in low_msg for k in _PRAISE_CUES)
    has_request = any(k in low_msg for k in _REQUEST_CUES)

    # 1. Hostile user input -> ensure negative reaction
    if has_hostile and not has_praise:
        if state_emitted and affinity_delta < 0:
            return emotion, affinity_delta, min(trust_delta, -1)
        if "stoic" in pid:
            return "guarded", -5, -4
        if "cunning" in pid:
            return "annoyed", -4, -5
        return "angry", -6, -5

    # 2. Friendly / praise / gift / gratitude -> NEVER allow negative affinity/trust hallucination
    if has_praise and not has_hostile:
        if state_emitted and affinity_delta > 0:
            safe_em = emotion if emotion not in ("angry", "annoyed", "suspicious") else "amused"
            return safe_em, affinity_delta, max(trust_delta, 1)
        if "stoic" in pid:
            return "calm", 2, 2
        if "cunning" in pid:
            return "amused", 4, 2
        if "guarded" in pid:
            return "touched", 4, 2
        return "excited", 5, 3

    # 3. Neutral greeting / normal question / request -> prevent unprovoked hostility
    if not has_hostile:
        safe_aff = max(0, affinity_delta) if state_emitted else 0
        safe_tr = max(0, trust_delta) if state_emitted else 0
        safe_em = emotion
        if safe_em in ("angry", "annoyed", "suspicious"):
            if "cunning" in pid:
                safe_em = "amused"
            elif "passionate" in pid:
                safe_em = "excited"
            elif "stoic" in pid or "guarded" in pid:
                safe_em = "calm"
            else:
                safe_em = "calm"
        if not state_emitted or (safe_em == "calm" and safe_aff == 0 and has_request):
            if "cunning" in pid:
                return "amused", max(1, safe_aff), safe_tr
            if "passionate" in pid:
                return "excited", max(1, safe_aff), max(1, safe_tr)
            if "stoic" in pid or "guarded" in pid:
                return "calm", safe_aff, max(1, safe_tr)
        return safe_em, safe_aff, safe_tr

    if any(w in low_all for w in ("thú vị", "hấp dẫn", "buồn cười", "tò mò")):
        return "amused", max(1, affinity_delta), max(0, trust_delta)

    return emotion, affinity_delta, trust_delta


def _format_dere_tags(dere_tags: Any) -> str:
    if not dere_tags:
        return ""
    if isinstance(dere_tags, dict):
        primary = str(dere_tags.get("primary") or "").strip()
        secondary = [str(s).strip() for s in (dere_tags.get("secondary") or []) if str(s).strip()]
        vi_note = str(dere_tags.get("vi_note") or "").strip()
        tag_str = primary
        if secondary:
            tag_str = f"{tag_str} ({', '.join(secondary)})" if tag_str else ", ".join(secondary)
        if vi_note and tag_str:
            return f"{tag_str} — {vi_note}"
        return tag_str or vi_note
    if isinstance(dere_tags, (list, tuple)):
        cleaned = [str(x).strip() for x in dere_tags if str(x).strip()]
        if not cleaned:
            return ""
        if len(cleaned) == 1:
            return cleaned[0]
        return f"{cleaned[0]} ({', '.join(cleaned[1:])})"
    return str(dere_tags).strip()


def _format_multi_tag_guidance(
    persona: dict[str, Any],
    resolved_tags: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Synthesize multi-tag Anime/Manga cues concisely for Qwen2.5-3B."""
    tags_info = resolved_tags if resolved_tags is not None else (persona.get("resolved_tags") or [])
    dere_str = _format_dere_tags(persona.get("dere_tags"))

    out: list[str] = []
    if tags_info:
        labels = [str(t.get("label") or t.get("id") or "").strip() for t in tags_info if t.get("label") or t.get("id")]
        if labels:
            out.append(f"- Tổ hợp Tag tính cách Anime/Manga: {', '.join(labels[:8])}.")
        cue_parts: list[str] = []
        for t in tags_info[:4]:
            lbl = str(t.get("label") or t.get("id") or "").strip()
            desc = str(t.get("description") or "").strip()
            cues = [str(c).strip() for c in (t.get("speech_cues") or [])[:1] if str(c).strip()]
            if desc or cues:
                short_desc = desc[:75].rstrip() + ("..." if len(desc) > 75 else "")
                cue_txt = f" ({cues[0][:50]})" if cues else ""
                cue_parts.append(f"  * {lbl}: {short_desc}{cue_txt}")
        if cue_parts:
            out.append("- Sắc thái phối hợp theo tag:")
            out.extend(cue_parts)
    elif dere_str:
        out.append(f"- Tag tính cách Anime/Manga: {dere_str}.")
    return out


def build_system_prompt(
    persona: dict[str, Any],
    world: dict[str, Any],
    state: dict[str, Any],
    retrieved_memories: list[dict[str, Any]] | None = None,
    resolved_tags: list[dict[str, Any]] | None = None,
) -> str:
    """Build a concise, anti-parroting Vietnamese roleplay prompt (~400 tokens for Qwen2.5-3B)."""
    name = str(persona.get("name", "Nhân vật")).strip()
    # Avoid letting the model say its given name is an archetype label with parentheses like "Nữ Học giả Trầm tư (Khép kín - Tinh tế)"
    role_desc = name
    is_custom_named = "(" not in name and not name.lower().startswith("nữ ")
    gender_raw = str(persona.get("gender", "female")).strip().lower()
    if gender_raw in ("female", "nữ", "nu"):
        gender_label = "Nữ"
    elif gender_raw in ("male", "nam"):
        gender_label = "Nam"
    else:
        gender_label = gender_raw

    tags_info = resolved_tags if resolved_tags is not None else (persona.get("resolved_tags") or [])
    tag_labels = [
        str(t.get("label") or t.get("id") or "").strip()
        for t in tags_info[:5]
        if t.get("label") or t.get("id")
    ]
    dere_str = _format_dere_tags(persona.get("dere_tags"))

    summary = str(persona.get("summary", "")).strip()
    if len(summary) > 170:
        summary = summary[:167].rstrip() + "..."
    style = persona.get("speech_style") or {}
    tone = str(style.get("tone", "")).strip()

    world_name = world.get("name", "Thế giới game")
    era = world.get("era_category", "")
    world_summary = str(world.get("summary", "")).strip()
    if len(world_summary) > 150:
        world_summary = world_summary[:147].rstrip() + "..."
    lexicon = ", ".join(str(w) for w in (world.get("lexicon") or [])[:7])
    kb = world.get("knowledge_boundaries") or {}
    forbidden = ", ".join(str(f) for f in (kb.get("forbidden_modern_concepts") or [])[:6])

    mood = state.get("mood", "calm")
    affinity = int(state.get("affinity", 0))
    trust = int(state.get("trust", 25))
    stress = int(state.get("stress", 20))
    scene_context = str(state.get("scene_context", "")).strip()
    stage = resolve_affection_stage(affinity=affinity, trust=trust)

    _, self_p, other_p = _extract_pronoun_pair(world, affinity=affinity, mood=mood)

    intro_line = (
        f"Bạn nhập vai nhân vật nữ tên {name} ({gender_label})."
        if is_custom_named
        else f"Bạn nhập vai một nhân vật nữ thuộc hình mẫu {role_desc} ({gender_label})."
    )
    lines: list[str] = [
        intro_line,
        f"- Tính cách: {summary}",
    ]
    if tag_labels:
        lines.append(f"- Tag tính cách Anime/Manga: {', '.join(tag_labels)}.")
    elif dere_str:
        lines.append(f"- Tag tính cách Anime/Manga: {dere_str}.")
    if tone:
        lines.append(f"- Giọng điệu: {tone}.")

    lines.extend(
        [
            "",
            f"BỐI CẢNH: {world_name} ({era}) — {world_summary}",
            f"- XƯNG HÔ BẮT BUỘC: Bạn tự xưng '{self_p}', gọi đối phương là '{other_p}'. Nếu đối phương gọi bạn là 'nàng/cô/em/cậu' thì đó là họ đang gọi bạn — bạn vẫn luôn gọi lại đối phương là '{other_p}'.",
        ]
    )
    if lexicon:
        lines.append(f"- Từ vựng bối cảnh: {lexicon}.")
    if forbidden:
        lines.append(f"- Cấm nhắc khái niệm lạc thời đại: {forbidden}.")
    if scene_context:
        lines.append(f"- Tình huống: {scene_context}")

    lines.extend(
        [
            "",
            f"TRẠNG THÁI & GIAI ĐOẠN TÌNH CẢM (DATE-SIM): bậc='{stage['vi_label']}' | tâm trạng={mood} | thiện cảm={affinity}/100 | tin cậy={trust}/100 | căng thẳng={stress}/100.",
            f"- Sắc thái quan hệ hiện tại: {stage['behavior_guide']}",
        ]
    )

    if retrieved_memories:
        lines.append("KÝ ỨC & HỒ SƠ ĐỐI PHƯƠNG ĐÃ NHỚ:")
        for mem in retrieved_memories[:MEMORY_TOP_K]:
            lines.append(f"- {mem['text']}")

    valid_moods_str = "|".join(VALID_MOODS)
    lines.extend(
        [
            "",
            "QUY TẮC TƯƠNG TÁC TỰ NHIÊN (CHUẨN VISUAL NOVEL / DATE-SIM):",
            "1. BÁM SÁT THỰC TẾ VỪA NÓI: Chỉ biết những gì đã thực sự xuất hiện trong cuộc trò chuyện. Nếu đối phương mới mở lời rào trước (ví dụ 'ta có một giao kèo muốn bàn', 'này cho hỏi chút') mà CHƯA nêu nội dung cụ thể, hãy phản ứng đúng tính cách và hỏi xem nội dung/điều kiện cụ thể là gì — TUYỆT ĐỐI KHÔNG tự suy diễn hay bịa chuyện như đã bàn từ trước.",
            "2. SỐNG ĐỘNG & CÓ HỒN: Có thể mở đầu bằng 1 cử chỉ hoặc ánh mắt thật ngắn bọc trong dấu sao (tối đa 6 chữ) rồi nói 1-3 câu tiếng Việt tự nhiên, mềm mại, không lặp câu cũ, không chào lại nếu đã chào, không dùng từ 'người chơi' hay 'AI'.",
            "3. GHI NHỚ CÁ NHÂN: Nhắc lại chính xác tên, món quà, lời hẹn, mật khẩu trong KÝ ỨC ĐÃ NHỚ khi liên quan.",
            "4. Xuất đúng 1 dòng gồm 3 thẻ (affinity_delta dương +1..+8 khi thiện chí/khen/tặng quà, 0 khi bình thường, âm -1..-8 chỉ khi bị xúc phạm/đe dọa):",
            f"[THOUGHT]<1 câu suy nghĩ thật riêng cho lượt này>[/THOUGHT][STATE emotion=({valid_moods_str}) affinity_delta=(-10..+10) trust_delta=(-10..+10)][REPLY]<lời thoại trực tiếp của {self_p}>[/REPLY]",
        ]
    )
    return "\n".join(lines)


class PersonaEngine:
    """Orchestrates WorldAdapter, StateStore, MemoryStore, and LLMClient."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        embedder: OnnxE5Embedder | None = None,
        state_store: StateStore | None = None,
        memory_store: MemoryStore | None = None,
        world_adapter: WorldAdapter | None = None,
    ) -> None:
        self.embedder = embedder or OnnxE5Embedder()
        self.llm_client = llm_client or LLMClient()
        self.state_store = state_store or StateStore()
        self.memory_store = memory_store or MemoryStore(embedder=self.embedder)
        self.world_adapter = world_adapter or WorldAdapter(embedder=self.embedder)
        self.lorebook = NovelLorebook(embedder=self.embedder)

    def _resolve_session_entities(self, session: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        if session.get("custom_persona"):
            persona = dict(session["custom_persona"])
            raw_tags = persona.get("tags") or []
            if not raw_tags and isinstance(persona.get("dere_tags"), dict):
                dt = persona["dere_tags"]
                raw_tags = ([dt.get("primary")] if dt.get("primary") else []) + list(dt.get("secondary") or [])
            persona["resolved_tags"] = self.world_adapter.resolve_tags(raw_tags)
        else:
            persona = self.world_adapter.resolve_persona(persona_id=session.get("persona_id"))

        if session.get("custom_world"):
            world = session["custom_world"]
        else:
            world = self.world_adapter.resolve_world(world_id=session.get("world_id"))

        return persona, world

    def _maybe_store_user_fact(self, session_id: str, user_message: str) -> None:
        text = " ".join(user_message.strip().split())
        if len(text) < 8:
            return
        profile_facts = extract_player_profile_facts(text)
        for pf in profile_facts:
            self.memory_store.add_memory(
                session_id=session_id,
                text=pf,
                importance=10,
            )
        lower = text.lower()
        if not profile_facts and len(text) >= 12 and any(marker in lower for marker in _FACT_MARKERS):
            self.memory_store.add_memory(
                session_id=session_id,
                text=f"Đối phương cho biết: {text}",
                importance=8,
            )

    def _build_messages(
        self,
        session_id: str,
        persona: dict[str, Any],
        world: dict[str, Any],
        state: dict[str, Any],
        user_content: str,
        retrieved_memories: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        system_prompt = build_system_prompt(
            persona=persona,
            world=world,
            state=state,
            retrieved_memories=retrieved_memories,
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        recent = self.memory_store.get_recent_messages(session_id, limit=SHORT_TERM_TURNS * 2)
        for msg in recent:
            if msg["role"] == "user":
                messages.append({"role": "user", "content": msg["content"]})
            elif msg["role"] == "assistant":
                meta = msg.get("meta") or {}
                th = str(meta.get("thought") or "").strip()
                em = str(meta.get("emotion") or "calm").strip()
                aff_d = int(meta.get("affinity_delta") or 0)
                tr_d = int(meta.get("trust_delta") or 0)
                reply_txt = str(msg["content"] or "").strip()
                if th:
                    formatted = (
                        f"[THOUGHT]{th}[/THOUGHT]"
                        f"[STATE emotion={em} affinity_delta={aff_d:+d} trust_delta={tr_d:+d}]"
                        f"[REPLY]{reply_txt}[/REPLY]"
                    )
                else:
                    formatted = (
                        f"[STATE emotion={em} affinity_delta={aff_d:+d} trust_delta={tr_d:+d}]"
                        f"[REPLY]{reply_txt}[/REPLY]"
                    )
                messages.append({"role": "assistant", "content": formatted})
        messages.append({"role": "user", "content": user_content})
        return messages

    def create_session(
        self,
        persona_id: str | None = None,
        world_id: str | None = None,
        custom_persona_name: str | None = None,
        custom_persona_desc: str | None = None,
        custom_world_desc: str | None = None,
        custom_dere_tags: list[str] | None = None,
        scene_context: str | None = None,
    ) -> dict[str, Any]:
        persona = self.world_adapter.resolve_persona(
            persona_id=persona_id,
            custom_persona_desc=custom_persona_desc,
            custom_name=custom_persona_name,
            custom_dere_tags=custom_dere_tags,
        )
        world = self.world_adapter.resolve_world(
            world_id=world_id,
            custom_world_desc=custom_world_desc,
        )

        is_custom_persona = (
            bool(custom_persona_desc and custom_persona_desc.strip())
            or bool(custom_persona_name and custom_persona_name.strip())
            or bool(custom_dere_tags)
        )
        is_custom_world = bool(custom_world_desc and custom_world_desc.strip())
        lore_query = (custom_world_desc or scene_context or world.get("summary") or world.get("name") or "").strip()
        if lore_query:
            lore_res = self.lorebook.search(lore_query, world_id=world.get("id"), top_k=3)
            if lore_res["matches"]:
                world = dict(world)
                world["matched_novels"] = lore_res["matches"]

        session = self.state_store.create_session(
            persona_id=None if is_custom_persona else persona.get("id"),
            world_id=None if is_custom_world else world.get("id"),
            custom_persona=persona if is_custom_persona else None,
            custom_world=world if is_custom_world else None,
            default_state=persona.get("default_state"),
            current_goal=f"Quan sát và tương tác trong bối cảnh {world.get('name', '')}".strip(),
            scene_context=scene_context or "",
        )
        state = self.state_store.extract_state_dict(session)
        state["affection_stage"] = resolve_affection_stage(state["affinity"], state["trust"])
        return {
            "session_id": session["session_id"],
            "persona": persona,
            "world": world,
            "state": state,
        }

    def talk(self, session_id: str, user_message: str) -> dict[str, Any]:
        session = self.state_store.get_session(session_id)
        if session is None:
            raise KeyError(f"Session '{session_id}' not found.")

        persona, world = self._resolve_session_entities(session)
        state = self.state_store.extract_state_dict(session)

        t_mem0 = time.perf_counter()
        retrieved = self.memory_store.retrieve_memories(session_id, user_message, top_k=MEMORY_TOP_K)
        lore_hit = self.lorebook.search(user_message, world_id=world.get("id"), top_k=2)
        if lore_hit["matches"] and not world.get("matched_novels"):
            world = dict(world)
            world["matched_novels"] = lore_hit["matches"]
        memory_ms = round((time.perf_counter() - t_mem0) * 1000.0, 1)

        messages = self._build_messages(
            session_id=session_id,
            persona=persona,
            world=world,
            state=state,
            user_content=user_message,
            retrieved_memories=retrieved,
        )

        res = self.llm_client.chat(
            messages=messages,
            temperature=DEFAULT_TEMPERATURE,
            max_tokens=DEFAULT_MAX_TOKENS,
            top_p=DEFAULT_TOP_P,
            repeat_penalty=DEFAULT_REPEAT_PENALTY,
        )
        parsed = parse_tagged_output(res["text"])
        eff_emotion, eff_aff, eff_tr = _refine_state_with_context(
            user_message=user_message,
            thought=parsed["thought"],
            emotion=parsed["emotion"],
            affinity_delta=parsed["affinity_delta"],
            trust_delta=parsed["trust_delta"],
            state_emitted=bool(parsed.get("state_emitted")),
            persona=persona,
        )

        new_state = self.state_store.update_state(
            session_id=session_id,
            emotion=eff_emotion,
            affinity_delta=eff_aff,
            trust_delta=eff_tr,
            last_thought=parsed["thought"],
            increment_turn=True,
        )

        applied_aff = new_state.pop("applied_affinity_delta", eff_aff)
        applied_tr = new_state.pop("applied_trust_delta", eff_tr)
        new_state["affection_stage"] = resolve_affection_stage(new_state["affinity"], new_state["trust"])

        self.memory_store.add_message(session_id, "user", user_message)
        self.memory_store.add_message(
            session_id,
            "assistant",
            parsed["reply"],
            meta={
                "thought": parsed["thought"],
                "emotion": new_state["mood"],
                "affinity_delta": applied_aff,
                "trust_delta": applied_tr,
            },
        )
        self._maybe_store_user_fact(session_id, user_message)
        self.memory_store.consolidate_if_needed(session_id)

        return {
            "session_id": session_id,
            "thought": parsed["thought"],
            "reply": parsed["reply"],
            "emotion": new_state["mood"],
            "affinity_delta": applied_aff,
            "trust_delta": applied_tr,
            "state": new_state,
            "retrieved_memories": retrieved,
            "lorebook_matches": lore_hit["matches"],
            "memory_ms": memory_ms,
            "ttft_ms": res["ttft_ms"],
            "latency_ms": res["latency_ms"],
        }

    def talk_stream(self, session_id: str, user_message: str) -> Iterator[dict[str, Any]]:
        session = self.state_store.get_session(session_id)
        if session is None:
            raise KeyError(f"Session '{session_id}' not found.")

        persona, world = self._resolve_session_entities(session)
        state = self.state_store.extract_state_dict(session)

        t_mem0 = time.perf_counter()
        retrieved = self.memory_store.retrieve_memories(session_id, user_message, top_k=MEMORY_TOP_K)
        lore_hit = self.lorebook.search(user_message, world_id=world.get("id"), top_k=2)
        if lore_hit["matches"] and not world.get("matched_novels"):
            world = dict(world)
            world["matched_novels"] = lore_hit["matches"]
        memory_ms = round((time.perf_counter() - t_mem0) * 1000.0, 1)

        yield {
            "event": "meta",
            "data": {
                "retrieved_memories": retrieved,
                "lorebook_matches": lore_hit["matches"],
                "memory_ms": memory_ms,
            },
        }

        messages = self._build_messages(
            session_id=session_id,
            persona=persona,
            world=world,
            state=state,
            user_content=user_message,
            retrieved_memories=retrieved,
        )

        parser = StreamTagParser()
        ttft_ms = 0.0
        latency_ms = 0.0
        updated_state: dict[str, Any] | None = None
        applied_aff = 0
        applied_tr = 0

        def _commit_state_once(em: str, aff: int, tr: int, emitted: bool = True) -> dict[str, Any]:
            nonlocal updated_state, applied_aff, applied_tr
            if updated_state is None:
                eff_em, eff_aff, eff_tr = _refine_state_with_context(
                    user_message=user_message,
                    thought=parser.thought,
                    emotion=em,
                    affinity_delta=aff,
                    trust_delta=tr,
                    state_emitted=emitted,
                    persona=persona,
                )
                st = self.state_store.update_state(
                    session_id=session_id,
                    emotion=eff_em,
                    affinity_delta=eff_aff,
                    trust_delta=eff_tr,
                    last_thought=parser.thought,
                    increment_turn=True,
                )
                applied_aff = st.pop("applied_affinity_delta", eff_aff)
                applied_tr = st.pop("applied_trust_delta", eff_tr)
                st["affection_stage"] = resolve_affection_stage(st["affinity"], st["trust"])
                updated_state = st
            return updated_state

        for chunk in self.llm_client.chat_stream(
            messages=messages,
            temperature=DEFAULT_TEMPERATURE,
            max_tokens=DEFAULT_MAX_TOKENS,
            top_p=DEFAULT_TOP_P,
            repeat_penalty=DEFAULT_REPEAT_PENALTY,
        ):
            if chunk.get("done"):
                ttft_ms = float(chunk.get("ttft_ms", 0.0))
                latency_ms = float(chunk.get("latency_ms", 0.0))
                break

            tok = chunk.get("token", "")
            for ev in parser.feed(tok):
                etype = ev["type"]
                if etype == "thought":
                    yield {"event": "thought", "data": {"thought": ev["thought"]}}
                elif etype == "state":
                    st = _commit_state_once(ev["emotion"], ev["affinity_delta"], ev["trust_delta"])
                    yield {
                        "event": "state",
                        "data": {
                            "state": st,
                            "emotion": st["mood"],
                            "affinity_delta": applied_aff,
                            "trust_delta": applied_tr,
                        },
                    }
                elif etype == "reply_token":
                    yield {"event": "token", "data": {"token": ev["token"]}}

        final_reply = ""
        final_thought = parser.thought
        for ev in parser.finalize():
            etype = ev["type"]
            if etype == "thought":
                final_thought = ev["thought"]
                yield {"event": "thought", "data": {"thought": ev["thought"]}}
            elif etype == "state":
                st = _commit_state_once(ev["emotion"], ev["affinity_delta"], ev["trust_delta"])
                yield {
                    "event": "state",
                    "data": {
                        "state": st,
                        "emotion": st["mood"],
                        "affinity_delta": applied_aff,
                        "trust_delta": applied_tr,
                    },
                }
            elif etype == "reply_token":
                yield {"event": "token", "data": {"token": ev["token"]}}
            elif etype == "done":
                final_reply = ev["reply"]
                final_thought = ev["thought"]

        if updated_state is None:
            updated_state = _commit_state_once(
                parser.emotion,
                parser.affinity_delta,
                parser.trust_delta,
                emitted=parser.state_emitted,
            )
            yield {
                "event": "state",
                "data": {
                    "state": updated_state,
                    "emotion": updated_state["mood"],
                    "affinity_delta": applied_aff,
                    "trust_delta": applied_tr,
                },
            }

        self.memory_store.add_message(session_id, "user", user_message)
        self.memory_store.add_message(
            session_id,
            "assistant",
            final_reply,
            meta={
                "thought": final_thought,
                "emotion": updated_state["mood"],
                "affinity_delta": applied_aff,
                "trust_delta": applied_tr,
            },
        )
        self._maybe_store_user_fact(session_id, user_message)
        self.memory_store.consolidate_if_needed(session_id)

        yield {
            "event": "done",
            "data": {
                "reply": final_reply,
                "thought": final_thought,
                "state": updated_state,
                "ttft_ms": ttft_ms,
                "latency_ms": latency_ms,
            },
        }

    def react_event(self, session_id: str, event_text: str) -> dict[str, Any]:
        """Inject a world/ambient event and get an immediate in-character reaction."""
        session = self.state_store.get_session(session_id)
        if session is None:
            raise KeyError(f"Session '{session_id}' not found.")

        clean_event = event_text.strip()
        self.memory_store.add_memory(
            session_id=session_id,
            text=f"[Sự kiện thế giới] {clean_event}",
            importance=8,
        )
        prompt_msg = f"[SỰ KIỆN XẢY RA XUNG QUANH]: {clean_event}\nHãy phản ứng tự nhiên đúng tính cách và bối cảnh ngay lúc này."
        return self.talk(session_id=session_id, user_message=prompt_msg)

    def get_inspector(self, session_id: str) -> dict[str, Any]:
        session = self.state_store.get_session(session_id)
        if session is None:
            raise KeyError(f"Session '{session_id}' not found.")

        persona, world = self._resolve_session_entities(session)
        state = self.state_store.extract_state_dict(session)
        state["affection_stage"] = resolve_affection_stage(state["affinity"], state["trust"])
        memories = self.memory_store.list_memories(session_id, limit=50)
        history = self.memory_store.get_recent_messages(session_id, limit=50)

        return {
            "session_id": session_id,
            "persona": persona,
            "world": world,
            "state": state,
            "memories": memories,
            "history": history,
            "novel_lorebook_count": self.lorebook.count,
        }

    def reset_session(self, session_id: str) -> dict[str, Any]:
        session = self.state_store.get_session(session_id)
        if session is None:
            raise KeyError(f"Session '{session_id}' not found.")

        persona, _ = self._resolve_session_entities(session)
        state = self.state_store.reset_session(
            session_id=session_id,
            default_state=persona.get("default_state"),
        )
        self.memory_store.clear_session(session_id)
        return {"ok": True, "state": state}
