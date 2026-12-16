"""FastAPI server for PersonaForge Stateful Character AI Sandbox."""

from __future__ import annotations

import json
from typing import Any, Iterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import TRAINING_DIR, WEB_DIR
from src.persona_engine import PersonaEngine

app = FastAPI(
    title="PersonaForge — Stateful Character AI Engine",
    version="0.1.0",
    description="Low-latency Vietnamese Character AI Sandbox with Dynamic State, Episodic Memory, and Era Adaptation.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://([a-zA-Z0-9-]+\.)?(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static assets safely even before web/ files exist
app.mount("/static", StaticFiles(directory=str(WEB_DIR), check_dir=False), name="static")

_engine: PersonaEngine | None = None


def get_engine() -> PersonaEngine:
    global _engine
    if _engine is None:
        _engine = PersonaEngine()
    return _engine


# ---------------------------------------------------------------------------
# Pydantic Request Models
# ---------------------------------------------------------------------------
class SessionCreateRequest(BaseModel):
    persona_id: str | None = None
    world_id: str | None = None
    custom_persona_name: str | None = None
    custom_persona_desc: str | None = None
    custom_world_desc: str | None = None
    custom_dere_tags: list[str] | None = None
    custom_tags: list[str] | None = None
    scene_context: str | None = None


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


class EventRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    event_text: str = Field(..., min_length=1)


# ---------------------------------------------------------------------------
# Frontend Index
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def serve_index():
    index_path = WEB_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return JSONResponse(
        {"status": "ok", "message": "PersonaForge API is running. Web UI not found in web/index.html yet."}
    )


# ---------------------------------------------------------------------------
# Health, Presets, and Dataset Stats
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, Any]:
    engine = get_engine()
    llm_health = engine.llm_client.check_health(timeout=1.5)
    personas = engine.world_adapter.list_personas()
    worlds = engine.world_adapter.list_worlds()
    return {
        "status": "ok",
        "llm_ready": bool(llm_health.get("ok", False)),
        "llm_model": str(llm_health.get("model") or engine.llm_client.model),
        "llm_backend": str(llm_health.get("backend") or "llama-server"),
        "embedder_ready": bool(engine.embedder.is_onnx),
        "embedder_model": engine.embedder.model_name,
        "personas_count": len(personas),
        "worlds_count": len(worlds),
        "novel_lorebook_count": engine.lorebook.count,
    }


@app.get("/api/tags")
def get_tags() -> dict[str, Any]:
    engine = get_engine()
    return engine.world_adapter.load_tag_taxonomy()


@app.get("/api/presets")
def get_presets() -> dict[str, Any]:
    engine = get_engine()
    personas = engine.world_adapter.list_personas()
    worlds = engine.world_adapter.list_worlds()
    tag_taxonomy = engine.world_adapter.load_tag_taxonomy()

    sample_events: list[str] = []
    for w in worlds:
        for ev in (w.get("ambient_events") or [])[:2]:
            if ev not in sample_events:
                sample_events.append(str(ev))
    if not sample_events:
        sample_events = [
            "Một tiếng nổ lớn vang lên từ phía cổng thành khiến mọi người hoảng loạn.",
            "Trời bất chợt đổ mưa rào, hai người phải trú chung dưới mái hiên.",
            "Một kẻ lạ mặt bất ngờ xuất hiện và ném xuống một phong thư niêm phong.",
        ]

    return {
        "personas": personas,
        "worlds": worlds,
        "sample_events": sample_events[:12],
        "tag_taxonomy": tag_taxonomy,
    }


@app.get("/api/datasets/stats")
def get_datasets_stats() -> dict[str, Any]:
    engine = get_engine()
    personas = engine.world_adapter.list_personas()
    worlds = engine.world_adapter.list_worlds()

    training_files: list[dict[str, Any]] = []
    total_records = 0

    if TRAINING_DIR.exists():
        for path in sorted(TRAINING_DIR.glob("*.jsonl")):
            count = 0
            try:
                with path.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            count += 1
            except OSError:
                count = 0
            training_files.append({"name": path.name, "count": count})
            # Avoid double counting merged corpus files alongside raw source files
            if path.name not in ("persona_world_conversations.jsonl", "personaforge_datesim_ln_sft.jsonl"):
                total_records += count

    # Prefer largest consolidated SFT corpus count when present
    sft_entry = next((x for x in training_files if x["name"] == "personaforge_datesim_ln_sft.jsonl"), None)
    merged_entry = next((x for x in training_files if x["name"] == "persona_world_conversations.jsonl"), None)
    if sft_entry and sft_entry["count"] > total_records:
        total_records = sft_entry["count"]
    elif merged_entry and merged_entry["count"] > 0 and total_records == 0:
        total_records = merged_entry["count"]

    return {
        "personas_count": len(personas),
        "worlds_count": len(worlds),
        "novel_lorebook_count": engine.lorebook.count,
        "novel_lorebook_stats": engine.lorebook.get_stats(),
        "training_files": training_files,
        "total_training_records": total_records,
    }


@app.get("/api/lorebook/search")
def search_lorebook(q: str, world_id: str | None = None, top_k: int = 5) -> dict[str, Any]:
    engine = get_engine()
    return engine.lorebook.search(query=q, world_id=world_id, top_k=top_k)


# ---------------------------------------------------------------------------
# Session & Chat Endpoints
# ---------------------------------------------------------------------------
@app.post("/api/session/create")
def create_session(req: SessionCreateRequest) -> dict[str, Any]:
    engine = get_engine()
    merged_tags: list[str] = []
    for src_list in (req.custom_dere_tags, req.custom_tags):
        for t in (src_list or []):
            s = str(t).strip()
            if s and s not in merged_tags:
                merged_tags.append(s)
    return engine.create_session(
        persona_id=req.persona_id,
        world_id=req.world_id,
        custom_persona_name=req.custom_persona_name,
        custom_persona_desc=req.custom_persona_desc,
        custom_world_desc=req.custom_world_desc,
        custom_dere_tags=merged_tags or None,
        scene_context=req.scene_context,
    )


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    engine = get_engine()
    try:
        return engine.talk(session_id=req.session_id, user_message=req.message)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _format_sse(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    engine = get_engine()
    if engine.state_store.get_session(req.session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session '{req.session_id}' not found.")

    def event_generator() -> Iterator[str]:
        try:
            for item in engine.talk_stream(session_id=req.session_id, user_message=req.message):
                yield _format_sse(item["event"], item["data"])
        except Exception as exc:
            yield _format_sse("error", {"error": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/event")
def trigger_event(req: EventRequest) -> dict[str, Any]:
    engine = get_engine()
    try:
        return engine.react_event(session_id=req.session_id, event_text=req.event_text)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/session/{session_id}/inspector")
def get_inspector(session_id: str) -> dict[str, Any]:
    engine = get_engine()
    try:
        return engine.get_inspector(session_id=session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/session/{session_id}/reset")
def reset_session(session_id: str) -> dict[str, Any]:
    engine = get_engine()
    try:
        return engine.reset_session(session_id=session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
