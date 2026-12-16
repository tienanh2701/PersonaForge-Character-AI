"""Comprehensive schema, unit, and FastAPI tests for PersonaForge.

Runs cleanly with either `python -m unittest persona_ai/tests/test_persona_system.py -v`
or `pytest persona_ai/tests/test_persona_system.py -v`.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api import app
from src.config import (
    MAX_AFFINITY_DELTA,
    MAX_TRUST_DELTA,
    PERSONAS_DIR,
    TAG_TAXONOMY_PATH,
    TRAINING_DIR,
    WORLDS_DIR,
)
from src.embeddings import OnnxE5Embedder
from src.memory import MemoryStore
from src.persona_engine import StreamTagParser, build_system_prompt, parse_tagged_output
from src.state import StateStore
from src.world_adapter import WorldAdapter

BANNED_MALE_CHARACTERS = (
    "Sung Jin-Woo",
    "Levi Ackerman",
    "Guts",
    "Yoo Joonghyuk",
    "Lloyd Frontera",
    "Kim Dokja",
    "Satoru Gojo",
    "Cale Henituse",
    "Monkey D. Luffy",
    "Itadori Yuji",
    "Kamado Tanjiro",
    "Kurapika",
)


class TestPersonaSystem(unittest.TestCase):
    """Schema, female-policy, multi-tag taxonomy, unit, and API tests."""

    embedder: OnnxE5Embedder
    adapter: WorldAdapter

    @classmethod
    def setUpClass(cls) -> None:
        cls.embedder = OnnxE5Embedder()
        cls.adapter = WorldAdapter(embedder=cls.embedder)

    # -----------------------------------------------------------------------
    # 1. Schema & Policy Validation
    # -----------------------------------------------------------------------
    def test_01_personas_schema_and_female_only_policy(self) -> None:
        persona_files = sorted(PERSONAS_DIR.glob("*.json"))
        self.assertEqual(len(persona_files), 4, f"Expected 4 persona files, found {len(persona_files)}")

        required_keys = {
            "id",
            "name",
            "short_label",
            "archetype",
            "gender",
            "summary",
            "manga_manhwa_references",
            "big_five",
            "core_values",
            "fears_and_triggers",
            "default_state",
            "speech_style",
            "few_shot_examples",
            "dere_tags",
            "tags",
        }

        for path in persona_files:
            raw_text = path.read_text(encoding="utf-8")
            data = json.loads(raw_text)

            missing = required_keys - set(data.keys())
            self.assertFalse(missing, f"{path.name} missing keys: {missing}")

            # 100% female policy
            self.assertEqual(
                str(data["gender"]).strip().lower(),
                "female",
                f"{path.name} must have gender='female', got {data['gender']!r}",
            )
            lower_raw = raw_text.lower()
            for banned in BANNED_MALE_CHARACTERS:
                self.assertNotIn(
                    banned.lower(),
                    lower_raw,
                    f"Leftover male character reference '{banned}' found in {path.name}",
                )

            # Big Five bounds
            bf = data["big_five"]
            for trait in ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"):
                self.assertIn(trait, bf)
                self.assertTrue(0 <= int(bf[trait]) <= 100)

            # Dere tags & multi-tag taxonomy resolution
            dt = data["dere_tags"]
            self.assertIsInstance(dt, dict)
            self.assertTrue(dt.get("primary"))
            self.assertIsInstance(dt.get("secondary"), list)

            self.assertIsInstance(data["tags"], list)
            self.assertGreaterEqual(len(data["tags"]), 5)
            resolved = self.adapter.resolve_tags(data["tags"])
            custom_fallbacks = [t["id"] for t in resolved if t.get("category") == "custom"]
            self.assertEqual(custom_fallbacks, [], f"{path.name} has unmapped tags: {custom_fallbacks}")

            # Few-shot examples
            self.assertIsInstance(data["few_shot_examples"], list)
            self.assertGreaterEqual(len(data["few_shot_examples"]), 3)
            for ex in data["few_shot_examples"]:
                for k in ("situation", "user", "thought", "emotion", "affinity_delta", "reply"):
                    self.assertIn(k, ex, f"{path.name} few_shot missing '{k}'")

    def test_02_worlds_schema_and_female_pronouns(self) -> None:
        world_files = sorted(WORLDS_DIR.glob("*.json"))
        self.assertEqual(len(world_files), 8, f"Expected 8 world files, found {len(world_files)}")

        required_keys = {
            "id",
            "name",
            "era_category",
            "summary",
            "keywords",
            "media_references",
            "pronoun_matrix",
            "lexicon",
            "currency_and_time",
            "social_norms_and_taboos",
            "knowledge_boundaries",
            "ambient_events",
            "sample_utterances",
        }

        for path in world_files:
            data = json.loads(path.read_text(encoding="utf-8"))
            missing = required_keys - set(data.keys())
            self.assertFalse(missing, f"{path.name} missing keys: {missing}")

            pm = data["pronoun_matrix"]
            for rel in ("stranger_formal", "friendly", "hostile", "respectful"):
                self.assertIn(rel, pm)
                self.assertTrue(pm[rel].get("self"), f"{path.name} missing self pronoun in {rel}")
                self.assertTrue(pm[rel].get("other"), f"{path.name} missing other pronoun in {rel}")

            self.assertGreaterEqual(len(data["lexicon"]), 15)
            self.assertGreaterEqual(len(data["ambient_events"]), 4)
            self.assertGreaterEqual(len(data["sample_utterances"]), 3)

    def test_03_tag_taxonomy_schema(self) -> None:
        self.assertTrue(TAG_TAXONOMY_PATH.exists(), "manga_personality_tags.json missing")
        data = json.loads(TAG_TAXONOMY_PATH.read_text(encoding="utf-8"))
        tags = data.get("tags", [])
        self.assertGreaterEqual(len(tags), 32, f"Expected >=32 tags, found {len(tags)}")

        cat_ids = {c["id"] if isinstance(c, dict) else c for c in data.get("categories", [])}
        self.assertTrue(
            {"dere_types", "archetype_roles", "emotional_traits", "speech_quirks"}.issubset(cat_ids)
        )

        tag_ids = {t["id"] for t in tags}
        self.assertEqual(len(tag_ids), len(tags), "Duplicate tag IDs in manga_personality_tags.json")

        for t in tags:
            for k in (
                "id",
                "label",
                "category",
                "vi_name",
                "description",
                "speech_cues",
                "thought_pattern",
                "manga_examples",
            ):
                self.assertTrue(t.get(k), f"Tag {t.get('id')} missing or empty '{k}'")
            self.assertIn(t["category"], cat_ids)

    def test_04_training_jsonl_and_manifest(self) -> None:
        expected_files = {
            "personas_dialogues.jsonl": 40,
            "world_lexicon_corpus.jsonl": 64,
            "persona_world_conversations.jsonl": 104,
        }

        for fname, min_count in expected_files.items():
            fpath = TRAINING_DIR / fname
            self.assertTrue(fpath.exists(), f"Missing training file: {fpath}")
            lines = [ln for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertGreaterEqual(len(lines), min_count, f"{fname} expected >={min_count}, got {len(lines)}")

            for idx, line in enumerate(lines, 1):
                rec = json.loads(line)
                self.assertIn("messages", rec)
                self.assertIsInstance(rec["messages"], list)
                self.assertGreaterEqual(len(rec["messages"]), 3)
                self.assertEqual(rec["messages"][0]["role"], "system")
                assistant_msgs = [m for m in rec["messages"] if m["role"] == "assistant"]
                self.assertTrue(assistant_msgs, f"{fname}:{idx} has no assistant turn")
                for am in assistant_msgs:
                    parsed = parse_tagged_output(am["content"])
                    self.assertTrue(parsed["thought"], f"{fname}:{idx} empty [THOUGHT]")
                    self.assertTrue(parsed["reply"], f"{fname}:{idx} empty [REPLY]")

        manifest_path = TRAINING_DIR / "dataset_manifest.json"
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["counts"]["personas"], 4)
        self.assertEqual(manifest["counts"]["worlds"], 8)
        self.assertEqual(manifest["counts"]["merged_total_records"], 104)
        self.assertEqual(manifest["character_gender_policy"], "100% female")

    # -----------------------------------------------------------------------
    # 2. Unit Tests: StateStore, MemoryStore, WorldAdapter, StreamTagParser
    # -----------------------------------------------------------------------
    def test_05_state_store_inertia_and_sqlite_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "test_state.db"
            store = StateStore(db_path=db_file)
            sess = store.create_session(
                persona_id="stoic_pragmatist",
                world_id="02_medieval_dark_fantasy_rpg",
                default_state={"mood": "angry", "affinity": -10, "trust": 20, "stress": 50},
            )
            sid = sess["session_id"]

            updated = store.update_state(
                session_id=sid,
                emotion="touched",
                affinity_delta=99,
                trust_delta=-99,
                last_thought="Vẫn còn cảnh giác.",
            )
            self.assertEqual(updated["applied_affinity_delta"], MAX_AFFINITY_DELTA)
            self.assertEqual(updated["applied_trust_delta"], -MAX_TRUST_DELTA)
            self.assertEqual(updated["affinity"], -10 + MAX_AFFINITY_DELTA)
            self.assertEqual(updated["trust"], 20 - MAX_TRUST_DELTA)
            self.assertEqual(updated["mood"], "guarded")
            self.assertEqual(updated["turn_count"], 1)

            # Re-open SQLite from scratch to verify persistence
            reopened = StateStore(db_path=db_file)
            loaded = reopened.get_session(sid)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded["affinity"], updated["affinity"])
            self.assertEqual(loaded["mood"], "guarded")
            self.assertEqual(loaded["last_thought"], "Vẫn còn cảnh giác.")

            reset_st = reopened.reset_session(
                sid, default_state={"mood": "calm", "affinity": 0, "trust": 25, "stress": 20}
            )
            self.assertEqual(reset_st["mood"], "calm")
            self.assertEqual(reset_st["affinity"], 0)
            self.assertEqual(reset_st["turn_count"], 0)

    def test_06_memory_store_retrieval_latency_and_consolidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "test_mem.db"
            mem = MemoryStore(db_path=db_file, embedder=self.embedder, short_term_turns=2)
            sid = "sess_mem_test"

            mem.add_memory(sid, "Người chơi tên là Minh và mang theo thanh kiếm bạc khắc hình sói.", importance=9)
            mem.add_memory(sid, "Hôm nay trời có chút mây mù ở quảng trường trung tâm.", importance=2)
            mem.add_memory(sid, "Quán trọ phía đông bán bánh mì lúa mạch giá ba đồng bạc.", importance=4)

            # Warm-up then measure latency (< 50ms)
            _ = mem.retrieve_memories(sid, "Minh và thanh kiếm bạc", top_k=2)
            t0 = time.perf_counter()
            results = mem.retrieve_memories(sid, "Thanh kiếm bạc của Minh đâu rồi?", top_k=2)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            self.assertEqual(len(results), 2)
            self.assertTrue("Minh" in results[0]["text"] or "kiếm bạc" in results[0]["text"])
            self.assertGreaterEqual(results[0]["score"], results[1]["score"])
            self.assertLess(elapsed_ms, 50.0, f"Memory retrieval took {elapsed_ms:.2f}ms (must be < 50ms)")

            # Auto-consolidation: 3 turns (6 messages) with short_term_turns=2 (limit=4)
            for i in range(3):
                mem.add_message(sid, "user", f"Câu hỏi số {i + 1} về hành trình.")
                mem.add_message(sid, "assistant", f"Câu trả lời số {i + 1} rõ ràng.")
            consolidated = mem.consolidate_if_needed(sid)
            self.assertGreaterEqual(consolidated, 1)
            self.assertLessEqual(mem.count_messages(sid), 4)
            self.assertGreaterEqual(len(mem.list_memories(sid)), 4)

    def test_07_world_adapter_preset_custom_and_tags(self) -> None:
        self.assertEqual(len(self.adapter.list_personas()), 4)
        self.assertEqual(len(self.adapter.list_worlds()), 8)

        custom_w = self.adapter.resolve_world(
            custom_world_desc="Thành phố tương lai ngập tràn đèn neon, tập đoàn công nghệ và cấy ghép máy móc."
        )
        self.assertTrue(custom_w["is_custom"])
        self.assertIn(custom_w["scaffold_world_id"], {"06_cyberpunk_dystopia", "07_interstellar_space_opera"})

        custom_p = self.adapter.resolve_persona(
            custom_persona_desc="Một cô gái kiếm sĩ lạnh lùng nhưng luôn âm thầm bảo vệ đồng đội.",
            custom_name="Linh Nhi",
            custom_dere_tags=["Kuudere", "Tsundere", "Protective"],
        )
        self.assertTrue(custom_p["is_custom"])
        self.assertEqual(custom_p["gender"], "female")
        self.assertEqual(custom_p["name"], "Linh Nhi")
        resolved_ids = {t["id"] for t in custom_p["resolved_tags"]}
        self.assertTrue({"kuudere", "tsundere", "protective"}.issubset(resolved_ids))

        prompt = build_system_prompt(custom_p, custom_w, {"mood": "calm", "affinity": 10, "trust": 30, "stress": 15})
        self.assertIn("Nữ", prompt)
        self.assertIn("Kuudere", prompt)
        self.assertIn("[THOUGHT]", prompt)
        self.assertIn("[REPLY]", prompt)

    def test_08_stream_tag_parser_split_chunks_and_fallback(self) -> None:
        raw = (
            "[THOUGHT]Hắn ta có vẻ thật lòng nhưng vẫn cần quan sát thêm.[/THOUGHT]"
            "[STATE emotion=amused affinity_delta=+6 trust_delta=+4]"
            "[REPLY]Ồ, thú vị đấy. Ngươi nói tiếp xem nào?[/REPLY]"
        )

        parser = StreamTagParser()
        all_events = []
        for i in range(0, len(raw), 2):
            all_events.extend(parser.feed(raw[i : i + 2]))
        all_events.extend(parser.finalize())

        thought_evs = [e for e in all_events if e["type"] == "thought"]
        state_evs = [e for e in all_events if e["type"] == "state"]
        tokens = "".join(e["token"] for e in all_events if e["type"] == "reply_token")
        done_ev = [e for e in all_events if e["type"] == "done"][-1]

        self.assertEqual(len(thought_evs), 1)
        self.assertIn("quan sát thêm", thought_evs[0]["thought"])
        self.assertEqual(len(state_evs), 1)
        self.assertEqual(state_evs[0]["emotion"], "amused")
        self.assertEqual(state_evs[0]["affinity_delta"], 6)
        self.assertEqual(state_evs[0]["trust_delta"], 4)
        self.assertEqual(tokens, "Ồ, thú vị đấy. Ngươi nói tiếp xem nào?")
        self.assertEqual(done_ev["reply"], tokens)

        # Plain-text fallback
        plain = "Chào bạn, hôm nay trời đẹp quá, chúng ta đi dạo một chút nhé?"
        p2 = StreamTagParser()
        evs2 = []
        for i in range(0, len(plain), 7):
            evs2.extend(p2.feed(plain[i : i + 7]))
        evs2.extend(p2.finalize())
        done2 = [e for e in evs2 if e["type"] == "done"][-1]
        self.assertEqual(done2["reply"], plain)
        self.assertEqual(done2["emotion"], "calm")

    # -----------------------------------------------------------------------
    # 3. FastAPI TestClient Integration Tests
    # -----------------------------------------------------------------------
    def test_09_fastapi_endpoints_and_static_assets(self) -> None:
        client = TestClient(app)

        r_idx = client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        self.assertIn("<html", r_idx.text.lower())

        r_js = client.get("/static/app.js")
        self.assertEqual(r_js.status_code, 200)
        self.assertGreater(len(r_js.text), 1000)

        r_css = client.get("/static/styles.css")
        self.assertEqual(r_css.status_code, 200)
        self.assertGreater(len(r_css.text), 1000)

        r_health = client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        h = r_health.json()
        self.assertEqual(h["status"], "ok")
        self.assertEqual(h["personas_count"], 4)
        self.assertEqual(h["worlds_count"], 8)

        r_tags = client.get("/api/tags")
        self.assertEqual(r_tags.status_code, 200)
        self.assertGreaterEqual(r_tags.json()["total_tags"], 32)

        r_presets = client.get("/api/presets")
        self.assertEqual(r_presets.status_code, 200)
        pr = r_presets.json()
        self.assertEqual(len(pr["personas"]), 4)
        self.assertEqual(len(pr["worlds"]), 8)
        self.assertGreaterEqual(pr["tag_taxonomy"]["total_tags"], 32)

        r_stats = client.get("/api/datasets/stats")
        self.assertEqual(r_stats.status_code, 200)
        st = r_stats.json()
        self.assertEqual(st["personas_count"], 4)
        self.assertEqual(st["worlds_count"], 8)
        self.assertEqual(st["novel_lorebook_count"], 8000)
        self.assertGreaterEqual(st["total_training_records"], 104)

        r_lore = client.get("/api/lorebook/search", params={"q": "magic academy villainess romance", "top_k": 3})
        self.assertEqual(r_lore.status_code, 200)
        self.assertEqual(len(r_lore.json()["matches"]), 3)

        r_sess = client.post(
            "/api/session/create",
            json={
                "persona_id": "cunning_trickster",
                "world_id": "01_ancient_eastern_murim",
                "scene_context": "Trà lâu giữa đêm mưa.",
            },
        )
        self.assertEqual(r_sess.status_code, 200)
        s_data = r_sess.json()
        sid = s_data["session_id"]
        self.assertEqual(s_data["persona"]["gender"], "female")
        self.assertEqual(s_data["world"]["id"], "01_ancient_eastern_murim")

        r_insp = client.get(f"/api/session/{sid}/inspector")
        self.assertEqual(r_insp.status_code, 200)
        insp = r_insp.json()
        self.assertEqual(insp["session_id"], sid)
        self.assertIn("state", insp)
        self.assertIn("memories", insp)

        r_rst = client.post(f"/api/session/{sid}/reset")
        self.assertEqual(r_rst.status_code, 200)

        r_custom = client.post(
            "/api/session/create",
            json={
                "custom_persona_name": "Hàn Băng",
                "custom_persona_desc": "Một nữ học giả trẻ yêu thích cơ khí cổ đại, bề ngoài lạnh nhạt nhưng rất dễ đỏ mặt khi được khen.",
                "custom_world_desc": "Một thành phố nổi trên mây chạy bằng tinh thể gió và bánh răng đồng.",
                "custom_dere_tags": ["Tsundere", "Bookworm", "Polite-but-deadly"],
            },
        )
        self.assertEqual(r_custom.status_code, 200)
        c_data = r_custom.json()
        self.assertTrue(c_data["persona"]["is_custom"])
        self.assertTrue(c_data["world"]["is_custom"])
        self.assertEqual(len(c_data["persona"]["resolved_tags"]), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
