"""Configuration, paths, generation defaults, and memory weights for PersonaForge."""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Workspace & Sibling Asset Paths (reusing ../HealthCare weights/binaries)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_healthcare_root() -> Path:
    env_override = os.environ.get("PERSONA_HEALTHCARE_ROOT", "").strip()
    if env_override:
        return Path(env_override)
    candidates = [
        PROJECT_ROOT.parent / "HealthCare",
        PROJECT_ROOT.parent.parent / "HealthCare",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


HEALTHCARE_ROOT = _resolve_healthcare_root()

DATA_DIR = PROJECT_ROOT / "data"
PERSONAS_DIR = DATA_DIR / "personas"
WORLDS_DIR = DATA_DIR / "worlds"
TAGS_DIR = DATA_DIR / "tags"
TAG_TAXONOMY_PATH = TAGS_DIR / "manga_personality_tags.json"
TRAINING_DIR = DATA_DIR / "training"
WEB_DIR = PROJECT_ROOT / "web"
STORAGE_DIR = PROJECT_ROOT / "storage"
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = PROJECT_ROOT / "logs"

DB_PATH = Path(os.environ.get("PERSONA_DB_PATH", str(STORAGE_DIR / "persona_state.db")))

_LOCAL_E5_DIR = PROJECT_ROOT / "models" / "e5-small"
E5_MODEL_DIR = Path(
    os.environ.get(
        "PERSONA_E5_DIR",
        str(_LOCAL_E5_DIR if _LOCAL_E5_DIR.exists() else (HEALTHCARE_ROOT / "models" / "e5-small")),
    )
)
LORA_GGUF_PATH = PROJECT_ROOT / "models" / "personaforge-lora-f16.gguf"
LORA_DEFAULT_SCALE = float(os.environ.get("PERSONA_LORA_SCALE", "0.20"))
FINETUNED_GGUF_PATH = PROJECT_ROOT / "models" / "personaforge-qwen2.5-3b-q4_k_m.gguf"
_LOCAL_BASE_GGUF_PATH = PROJECT_ROOT / "models" / "llm" / "qwen2.5-3b-instruct-q4_k_m.gguf"
BASE_HEALTHCARE_GGUF_PATH = (
    _LOCAL_BASE_GGUF_PATH
    if _LOCAL_BASE_GGUF_PATH.exists()
    else (HEALTHCARE_ROOT / "models" / "llm" / "qwen2.5-3b-instruct-q4_k_m.gguf")
)
_DEFAULT_GGUF_PATH = (
    BASE_HEALTHCARE_GGUF_PATH
    if (LORA_GGUF_PATH.exists() and BASE_HEALTHCARE_GGUF_PATH.exists())
    else (FINETUNED_GGUF_PATH if FINETUNED_GGUF_PATH.exists() else BASE_HEALTHCARE_GGUF_PATH)
)
LLM_MODEL_PATH = Path(os.environ.get("PERSONA_LLM_MODEL_PATH", str(_DEFAULT_GGUF_PATH)))
_LOCAL_LLAMA_BIN = PROJECT_ROOT / "bin" / "llama" / "llama-server.exe"
LLAMA_SERVER_BIN = Path(
    os.environ.get(
        "PERSONA_LLAMA_BIN",
        str(_LOCAL_LLAMA_BIN if _LOCAL_LLAMA_BIN.exists() else (HEALTHCARE_ROOT / "bin" / "llama" / "llama-server.exe")),
    )
)

# ---------------------------------------------------------------------------
# Local LLM Server Configuration (llama-server OpenAI API + Ollama fallback)
# ---------------------------------------------------------------------------
LLM_BASE_URL = os.environ.get("PERSONA_LLM_URL", "http://127.0.0.1:8081/v1").rstrip("/")
_DEFAULT_ALIAS = (
    "personaforge-qwen2.5:3b+lora"
    if LORA_GGUF_PATH.exists()
    else ("personaforge-qwen2.5:3b" if FINETUNED_GGUF_PATH.exists() else "qwen2.5:3b")
)
LLM_MODEL = os.environ.get("PERSONA_LLM_MODEL", _DEFAULT_ALIAS)
LLM_API_KEY = os.environ.get("PERSONA_LLM_API_KEY", "local")
LLM_TIMEOUT = float(os.environ.get("PERSONA_LLM_TIMEOUT", "120"))
OLLAMA_FALLBACK_URL = os.environ.get(
    "PERSONA_OLLAMA_URL", "http://127.0.0.1:11434"
).rstrip("/")
OLLAMA_FALLBACK_MODEL = os.environ.get("PERSONA_OLLAMA_MODEL", "qwen2.5:3b")

# ---------------------------------------------------------------------------
# Generation Defaults (tuned for fast, natural roleplay on Qwen2.5-3B)
# ---------------------------------------------------------------------------
DEFAULT_TEMPERATURE = float(os.environ.get("PERSONA_TEMPERATURE", "0.72"))
DEFAULT_TOP_P = float(os.environ.get("PERSONA_TOP_P", "0.9"))
DEFAULT_REPEAT_PENALTY = float(os.environ.get("PERSONA_REPEAT_PENALTY", "1.14"))
DEFAULT_PRESENCE_PENALTY = float(os.environ.get("PERSONA_PRESENCE_PENALTY", "0.20"))
DEFAULT_FREQUENCY_PENALTY = float(os.environ.get("PERSONA_FREQUENCY_PENALTY", "0.18"))
DEFAULT_MAX_TOKENS = int(os.environ.get("PERSONA_MAX_TOKENS", "320"))

# ---------------------------------------------------------------------------
# Memory & Retrieval Defaults
# ---------------------------------------------------------------------------
W_SIM = 0.50
W_RECENCY = 0.30
W_IMPORTANCE = 0.20
SHORT_TERM_TURNS = 8
MEMORY_TOP_K = 3
RECENCY_HALF_LIFE_HOURS = 24.0

# ---------------------------------------------------------------------------
# Psychological State & Emotional Inertia Bounds
# ---------------------------------------------------------------------------
VALID_MOODS: tuple[str, ...] = (
    "calm",
    "amused",
    "annoyed",
    "angry",
    "suspicious",
    "touched",
    "sad",
    "excited",
    "guarded",
)

MAX_AFFINITY_DELTA = 15
MAX_TRUST_DELTA = 12
AFFINITY_MIN = -100
AFFINITY_MAX = 100
TRUST_MIN = 0
TRUST_MAX = 100
STRESS_MIN = 0
STRESS_MAX = 100
