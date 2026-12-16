"""Live End-to-End Evaluator for PersonaForge using Local llama-server (Qwen2.5-3B)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure local loopback requests never hit system HTTP proxies
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"

from src.api import app
from src.config import LLAMA_SERVER_BIN, LLM_BASE_URL, LLM_MODEL, LLM_MODEL_PATH, LOGS_DIR, RESULTS_DIR
from src.embeddings import OnnxE5Embedder
from src.llm_client import LLMClient
from src.memory import MemoryStore
from src.persona_engine import PersonaEngine
from src.state import StateStore
from src.world_adapter import WorldAdapter


def _local_session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    return s


def _check_llama_health(port: int = 8081, timeout: float = 2.0) -> bool:
    sess = _local_session()
    try:
        r = sess.get(f"http://127.0.0.1:{port}/health", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def _start_llama_server(port: int = 8081, device: str = "Vulkan1") -> subprocess.Popen[Any]:
    if not LLAMA_SERVER_BIN.exists():
        raise FileNotFoundError(f"llama-server.exe not found at {LLAMA_SERVER_BIN}")
    if not LLM_MODEL_PATH.exists():
        raise FileNotFoundError(f"GGUF model not found at {LLM_MODEL_PATH}")

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stdout_log = (LOGS_DIR / "eval_llama.out.log").open("w", encoding="utf-8")
    stderr_log = (LOGS_DIR / "eval_llama.err.log").open("w", encoding="utf-8")

    cmd = [
        str(LLAMA_SERVER_BIN),
        "--model",
        str(LLM_MODEL_PATH),
        "--alias",
        LLM_MODEL,
        "--device",
        device,
        "-ngl",
        "99",
        "-c",
        "4096",
        "-fa",
        "off",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=stdout_log,
        stderr=stderr_log,
    )

    deadline = time.time() + 90.0
    while time.time() < deadline:
        if proc.poll() is not None:
            stdout_log.close()
            stderr_log.close()
            err_tail = (LOGS_DIR / "eval_llama.err.log").read_text(encoding="utf-8", errors="ignore")[-1200:]
            raise RuntimeError(f"llama-server exited early (code {proc.returncode}):\n{err_tail}")
        if _check_llama_health(port=port, timeout=1.5):
            return proc
        time.sleep(0.5)

    proc.terminate()
    raise TimeoutError(f"Timed out waiting for llama-server on port {port}")


def run_evaluation(port: int = 8081) -> dict[str, Any]:
    started_proc: subprocess.Popen[Any] | None = None
    already_running = _check_llama_health(port=port)

    if not already_running:
        print(f"[evaluator] Starting llama-server on port {port} (Vulkan1)...")
        started_proc = _start_llama_server(port=port, device="Vulkan1")
        print(f"[evaluator] llama-server ready (PID {started_proc.pid}).")
    else:
        print(f"[evaluator] Reusing running llama-server on port {port}.")

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "llm_url": f"http://127.0.0.1:{port}/v1",
        "llm_model": LLM_MODEL,
        "started_llama_server": started_proc is not None,
        "tests": {},
        "all_passed": False,
    }

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            eval_db = Path(tmpdir) / "eval_persona.db"
            embedder = OnnxE5Embedder()
            llm_client = LLMClient(
                base_url=f"http://127.0.0.1:{port}/v1",
                model=LLM_MODEL,
                allow_ollama_fallback=False,
            )
            llm_client.session.trust_env = False
            state_store = StateStore(db_path=eval_db)
            memory_store = MemoryStore(db_path=eval_db, embedder=embedder)
            world_adapter = WorldAdapter(embedder=embedder)
            engine = PersonaEngine(
                llm_client=llm_client,
                embedder=embedder,
                state_store=state_store,
                memory_store=memory_store,
                world_adapter=world_adapter,
            )

            # ---------------------------------------------------------------
            # Test A: Latency / Streaming TTFT via talk_stream()
            # ---------------------------------------------------------------
            print("[evaluator] Running Test A (Latency / Streaming TTFT)...")
            sess_a = engine.create_session(
                persona_id="stoic_pragmatist",
                world_id="04_modern_slice_of_life",
                scene_context="Buổi chiều mưa nhẹ tại quán cà phê yên tĩnh.",
            )
            tokens: list[str] = []
            thought_a = ""
            done_a: dict[str, Any] = {}
            meta_a: dict[str, Any] = {}
            for ev in engine.talk_stream(
                sess_a["session_id"],
                "Chào cậu, bàn này còn trống không? Mình ngồi đây trú mưa một chút được chứ?",
            ):
                if ev["event"] == "meta":
                    meta_a = ev["data"]
                elif ev["event"] == "thought":
                    thought_a = ev["data"].get("thought", "")
                elif ev["event"] == "token":
                    tokens.append(ev["data"].get("token", ""))
                elif ev["event"] == "done":
                    done_a = ev["data"]

            reply_a = "".join(tokens).strip() or done_a.get("reply", "")
            test_a_pass = bool(reply_a) and float(done_a.get("ttft_ms", 0)) > 0 and float(done_a.get("latency_ms", 0)) > 0
            report["tests"]["test_a_streaming_latency"] = {
                "passed": test_a_pass,
                "persona_id": "stoic_pragmatist",
                "world_id": "04_modern_slice_of_life",
                "ttft_ms": done_a.get("ttft_ms"),
                "latency_ms": done_a.get("latency_ms"),
                "memory_ms": meta_a.get("memory_ms"),
                "token_chunks": len(tokens),
                "emotion": done_a.get("emotion"),
                "thought": thought_a or done_a.get("thought", ""),
                "reply": reply_a,
            }

            # ---------------------------------------------------------------
            # Test B: Context Adaptation across Eras (cunning_trickster)
            # ---------------------------------------------------------------
            print("[evaluator] Running Test B (Context Adaptation across Eras)...")
            era_worlds = [
                "01_ancient_eastern_murim",
                "04_modern_slice_of_life",
                "07_interstellar_space_opera",
            ]
            era_prompt = "Tôi có một thương vụ bí mật lợi nhuận cực lớn muốn hợp tác với cô, nhưng tuyệt đối không được để kẻ thứ ba biết."
            era_results: dict[str, Any] = {}
            for wid in era_worlds:
                s = engine.create_session(persona_id="cunning_trickster", world_id=wid)
                r = engine.talk(s["session_id"], era_prompt)
                era_results[wid] = {
                    "world_name": s["world"]["name"],
                    "era_category": s["world"]["era_category"],
                    "emotion": r["emotion"],
                    "thought": r["thought"],
                    "reply": r["reply"],
                    "ttft_ms": r["ttft_ms"],
                    "latency_ms": r["latency_ms"],
                }

            murim_reply_lower = era_results["01_ancient_eastern_murim"]["reply"].lower()
            murim_forbidden_leaks = [
                w for w in ("internet", "smartphone", "wifi", "email", "laptop") if w in murim_reply_lower
            ]
            test_b_pass = (
                all(bool(era_results[w]["reply"]) for w in era_worlds)
                and len({era_results[w]["reply"] for w in era_worlds}) == 3
                and not murim_forbidden_leaks
            )
            report["tests"]["test_b_era_adaptation"] = {
                "passed": test_b_pass,
                "persona_id": "cunning_trickster",
                "prompt": era_prompt,
                "murim_forbidden_leaks": murim_forbidden_leaks,
                "eras": era_results,
            }

            # ---------------------------------------------------------------
            # Test C: 4 Female Persona Differentiation in Dark Fantasy RPG
            # ---------------------------------------------------------------
            print("[evaluator] Running Test C (4 Persona Differentiation)...")
            persona_ids = [
                "stoic_pragmatist",
                "cunning_trickster",
                "passionate_idealist",
                "guarded_intellectual",
            ]
            diff_prompt = "Cô đứng một mình trước cổng phế tích lúc nửa đêm thế này làm gì? Nguy hiểm lắm đấy."
            diff_results: dict[str, Any] = {}
            for pid in persona_ids:
                s = engine.create_session(persona_id=pid, world_id="02_medieval_dark_fantasy_rpg")
                r = engine.talk(s["session_id"], diff_prompt)
                diff_results[pid] = {
                    "persona_name": s["persona"]["name"],
                    "gender": s["persona"]["gender"],
                    "dere_primary": (s["persona"].get("dere_tags") or {}).get("primary"),
                    "emotion": r["emotion"],
                    "thought": r["thought"],
                    "reply": r["reply"],
                    "ttft_ms": r["ttft_ms"],
                    "latency_ms": r["latency_ms"],
                }
            test_c_pass = (
                all(bool(diff_results[p]["reply"]) and diff_results[p]["gender"] == "female" for p in persona_ids)
                and len({diff_results[p]["reply"] for p in persona_ids}) == 4
            )
            report["tests"]["test_c_persona_differentiation"] = {
                "passed": test_c_pass,
                "world_id": "02_medieval_dark_fantasy_rpg",
                "prompt": diff_prompt,
                "personas": diff_results,
            }

            # ---------------------------------------------------------------
            # Test D: Memory & State Continuity (4+ turns + world event)
            # ---------------------------------------------------------------
            print("[evaluator] Running Test D (Memory & State Continuity)...")
            sess_d = engine.create_session(
                persona_id="guarded_intellectual",
                world_id="04_modern_slice_of_life",
                scene_context="Thư viện cổ vào buổi tối yên tĩnh.",
            )
            sid_d = sess_d["session_id"]
            init_state_d = dict(sess_d["state"])
            turns_d: list[dict[str, Any]] = []

            t1 = engine.talk(
                sid_d,
                "Chào cậu, mình tên là Hoàng Anh. Mình mang cuốn sách cổ bìa xanh ngọc tới rồi, mật khẩu mở khóa là 'Hoa Trà Trắng', cậu nhớ nhé!",
            )
            turns_d.append({"turn": 1, "type": "chat", "reply": t1["reply"], "thought": t1["thought"], "state": t1["state"], "memory_ms": t1["memory_ms"]})

            ev_d = engine.react_event(
                sid_d,
                "Cả khu phố bất ngờ mất điện giữa cơn mưa bão, tiếng sấm nổ vang ngay bên ngoài cửa sổ thư viện.",
            )
            turns_d.append({"turn": 2, "type": "world_event", "reply": ev_d["reply"], "thought": ev_d["thought"], "state": ev_d["state"]})

            t3 = engine.talk(
                sid_d,
                "Đừng lo, mình có mang đèn pin và trà gừng nóng đây. Cậu uống một ngụm cho ấm người nhé.",
            )
            turns_d.append({"turn": 3, "type": "chat", "reply": t3["reply"], "thought": t3["thought"], "state": t3["state"], "memory_ms": t3["memory_ms"]})

            t4 = engine.talk(
                sid_d,
                "À, cậu còn nhớ tên mình là gì và mật khẩu của cuốn sách cổ bìa xanh ngọc hồi nãy là gì không?",
            )
            turns_d.append({
                "turn": 4,
                "type": "chat_recall",
                "reply": t4["reply"],
                "thought": t4["thought"],
                "state": t4["state"],
                "retrieved_memories": t4["retrieved_memories"],
                "memory_ms": t4["memory_ms"],
            })

            insp_d = engine.get_inspector(sid_d)
            recall_text = (t4["reply"] + " " + t4["thought"]).lower()
            mem_texts = " ".join(m["text"].lower() for m in t4["retrieved_memories"])
            recalled_name = "hoàng anh" in recall_text
            recalled_password = "hoa trà trắng" in recall_text
            retrieved_fact = ("hoàng anh" in mem_texts) or ("hoa trà trắng" in mem_texts)
            state_changed = (
                t4["state"]["turn_count"] >= 4
                and (
                    t4["state"]["affinity"] != init_state_d["affinity"]
                    or t4["state"]["trust"] != init_state_d["trust"]
                    or t4["state"]["stress"] != init_state_d["stress"]
                )
            )
            test_d_pass = bool(t4["reply"]) and retrieved_fact and (recalled_name or recalled_password) and state_changed
            report["tests"]["test_d_memory_and_state"] = {
                "passed": test_d_pass,
                "initial_state": init_state_d,
                "final_state": t4["state"],
                "total_stored_memories": len(insp_d.get("memories", [])),
                "retrieved_fact_in_memory": retrieved_fact,
                "recalled_name": recalled_name,
                "recalled_password": recalled_password,
                "state_changed": state_changed,
                "turns": turns_d,
            }

            # ---------------------------------------------------------------
            # Test E: Custom Free-Text World & Persona + Multi-Tags
            # ---------------------------------------------------------------
            print("[evaluator] Running Test E (Custom Free-Text World & Persona)...")
            sess_e = engine.create_session(
                custom_persona_name="Ngân Nguyệt",
                custom_persona_desc="Một nữ thuyền trưởng phi thuyền khí cầu trẻ tuổi, xuất thân quý tộc, bề ngoài kiêu kỳ hay trêu chọc nhưng rất quan tâm thủy thủ đoàn.",
                custom_world_desc="Thế giới các hòn đảo bay lơ lửng giữa biển mây, di chuyển bằng phi thuyền hơi nước và tinh thể gió.",
                custom_dere_tags=["Tsundere", "Ojou-sama", "Protective"],
                scene_context="Trên boong phi thuyền khí cầu khi đang vượt qua cơn bão mây.",
            )
            r_e = engine.talk(
                sess_e["session_id"],
                "Thuyền trưởng Ngân Nguyệt, động cơ tinh thể gió vừa quá tải rồi! Cô có kế hoạch gì không?",
            )
            test_e_pass = (
                sess_e["persona"]["is_custom"] is True
                and sess_e["persona"]["gender"] == "female"
                and sess_e["world"]["is_custom"] is True
                and len(sess_e["persona"]["resolved_tags"]) == 3
                and bool(r_e["reply"])
            )
            report["tests"]["test_e_custom_free_text"] = {
                "passed": test_e_pass,
                "persona_name": sess_e["persona"]["name"],
                "scaffold_persona_id": sess_e["persona"].get("scaffold_persona_id"),
                "scaffold_world_id": sess_e["world"].get("scaffold_world_id"),
                "resolved_tags": [t["id"] for t in sess_e["persona"].get("resolved_tags", [])],
                "emotion": r_e["emotion"],
                "thought": r_e["thought"],
                "reply": r_e["reply"],
                "ttft_ms": r_e["ttft_ms"],
                "latency_ms": r_e["latency_ms"],
            }

            # ---------------------------------------------------------------
            # Test F: HTTP Server & Frontend Static Assets Verification
            # ---------------------------------------------------------------
            print("[evaluator] Running Test F (HTTP & Static Assets)...")
            client = TestClient(app)
            r_root = client.get("/")
            r_js = client.get("/static/app.js")
            r_css = client.get("/static/styles.css")
            r_tags = client.get("/api/tags")
            r_stats = client.get("/api/datasets/stats")
            test_f_pass = (
                r_root.status_code == 200
                and r_js.status_code == 200
                and r_css.status_code == 200
                and r_tags.status_code == 200
                and r_stats.status_code == 200
            )
            report["tests"]["test_f_http_static_assets"] = {
                "passed": test_f_pass,
                "index_status": r_root.status_code,
                "index_bytes": len(r_root.content),
                "app_js_status": r_js.status_code,
                "app_js_bytes": len(r_js.content),
                "styles_css_status": r_css.status_code,
                "styles_css_bytes": len(r_css.content),
                "api_tags_count": r_tags.json().get("total_tags"),
                "api_training_records": r_stats.json().get("total_training_records"),
            }

        report["all_passed"] = all(t["passed"] for t in report["tests"].values())

    finally:
        if started_proc is not None:
            print(f"[evaluator] Stopping llama-server (PID {started_proc.pid})...")
            started_proc.terminate()
            try:
                started_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                started_proc.kill()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "eval_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[evaluator] Saved report to {out_path} (all_passed={report['all_passed']})")
    return report


if __name__ == "__main__":
    res = run_evaluation()
    sys.exit(0 if res["all_passed"] else 1)
