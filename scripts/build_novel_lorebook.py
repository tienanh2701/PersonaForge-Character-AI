"""Build an 8,000-work Light Novel, Visual Novel (Dating Sim), and Manga/Fantasy Lorebook + E5 ONNX vector index."""

from __future__ import annotations

import html
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings import OnnxE5Embedder

HF_CACHE = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\403fce7c-41ca-4662-8175-5a4d7fb0648c\scratch\hf_downloads"
)
NOVELS_DIR = PROJECT_ROOT / "data" / "novels"
STORAGE_DIR = PROJECT_ROOT / "storage"
NOVELS_DIR.mkdir(parents=True, exist_ok=True)
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

OUT_JSONL = NOVELS_DIR / "novel_lorebook.jsonl"
OUT_STATS = NOVELS_DIR / "novel_lorebook_stats.json"
OUT_EMB = STORAGE_DIR / "novel_lorebook_e5.npy"

TARGET_COUNT = 8000

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SOURCE_NOTE_RE = re.compile(r"\(Source:[^)]+\)|\[Written by[^\]]+\]", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def _safe_float(val: Any, default: float = 75.0) -> float:
    if val is None:
        return default
    s = str(val).strip().rstrip("%")
    try:
        return float(s)
    except ValueError:
        return default


def clean_synopsis(raw: Any, max_chars: int = 420) -> str:
    if raw is None:
        return ""
    txt = str(raw).replace("_x000D_", " ")
    txt = html.unescape(txt)
    txt = _HTML_TAG_RE.sub(" ", txt)
    txt = _SOURCE_NOTE_RE.sub(" ", txt)
    txt = _WS_RE.sub(" ", txt).strip()
    if len(txt) > max_chars:
        cut = txt[:max_chars].rsplit(" ", 1)[0]
        txt = (cut if len(cut) > 120 else txt[:max_chars]).rstrip(".,; ") + "..."
    return txt


def classify_world_and_datesim(title: str, synopsis: str, genres: list[str], source_type: str) -> tuple[str, bool]:
    blob = f"{title} {synopsis} {' '.join(genres)}".lower()

    is_datesim = (
        source_type == "VISUAL_NOVEL_DATESIM"
        or any(
            k in blob
            for k in (
                "romance", "dating", "otome", "visual novel", "galgame", "love",
                "confess", "girlfriend", "fiancée", "fiancee", "marriage", "harem",
                "恋爱", "美少女", "告白", "女友", "青梅竹马", "婚约",
            )
        )
    )

    # Classify into 8 canonical PersonaForge world settings
    if any(k in blob for k in ("space", "galaxy", "starship", "planet", "interstellar", "mecha", "orbital", "alien", "federation", "colony", "宇宙", "星际")):
        return "07_interstellar_space_opera", is_datesim
    if any(k in blob for k in ("cyberpunk", "hacker", "cyborg", "android", "dystopia", "megacorp", "neon", "virtual reality", "ai ", "artificial intelligence", "赛博")):
        return "06_cyberpunk_dystopia", is_datesim
    if any(k in blob for k in ("apocalyp", "zombie", "wasteland", "virus", "survival", "ruined world", "extinction", "infected", "末世", "丧尸")):
        return "05_post_apocalyptic_survival", is_datesim
    if any(k in blob for k in ("dungeon", "hunter", "awakened", "tower", "level up", "status window", "rank", "system", "gate", "necromancer", "迷宫", "升级")):
        return "08_hunter_tower_system", is_datesim
    if any(k in blob for k in ("martial arts", "murim", "cultivat", "sect", "jianghu", "immortal", "dynasty", "samurai", "shinobi", "edo", "historical", "swordmaster", "武侠", "修仙", "江湖", "剑")):
        return "01_ancient_eastern_murim", is_datesim
    if any(k in blob for k in ("steampunk", "victorian", "industrial", "alchem", "clockwork", "detective", "19th century", "airship", "empire gun", "蒸汽", "炼金")):
        return "03_industrial_steampunk", is_datesim
    if any(k in blob for k in ("fantasy", "magic", "demon lord", "isekai", "kingdom", "knight", "dragon", "mage", "elf", "guild", "adventurer", "villainess", "reincarnat", "异世界", "魔法", "魔王", "勇者", "恶役千金")):
        return "02_medieval_dark_fantasy_rpg", is_datesim
    return "04_modern_slice_of_life", is_datesim


def main() -> None:
    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    def add_record(
        title: str,
        synopsis: str,
        source_type: str,
        genres: list[str],
        score: float = 0.0,
        popularity: int = 0,
        origin: str = "",
    ) -> bool:
        t_clean = _WS_RE.sub(" ", str(title or "")).strip()
        if not t_clean:
            return False
        key = t_clean.lower()
        if key in seen_titles:
            return False
        s_clean = clean_synopsis(synopsis)
        if len(s_clean) < 55:
            return False
        seen_titles.add(key)
        world_id, is_datesim = classify_world_and_datesim(t_clean, s_clean, genres, source_type)
        records.append(
            {
                "title": t_clean,
                "source_type": source_type,
                "world_id": world_id,
                "is_datesim_romance": is_datesim,
                "genres": [str(g).strip() for g in genres if str(g).strip()][:6],
                "score": round(float(score or 0.0), 2),
                "popularity": int(popularity or 0),
                "origin": origin,
                "premise": s_clean,
            }
        )
        return True

    # 1. Load 582 Visual Novels / Dating Sims (2026 metadata)
    vn_path = HF_CACHE / "dikgames_visual-novels-metadata" / "visual_novels_metadata_2026.json"
    if vn_path.exists():
        vn_data = json.loads(vn_path.read_text(encoding="utf-8"))
        for item in vn_data:
            title = item.get("title") or ""
            genres = item.get("genres") or []
            tags = item.get("tags") or []
            dev = item.get("developer") or ""
            syn = item.get("description") or item.get("summary") or ""
            if not syn:
                # Construct rich contextual summary from VN genres + tags + developer
                g_txt = ", ".join(str(x) for x in genres[:5])
                t_txt = ", ".join(str(x) for x in tags[:10])
                if g_txt or t_txt:
                    syn = f"Visual Novel / Dating Sim '{title}' (by {dev or 'Studio'}). Genres: {g_txt}. Core themes & route elements: {t_txt}."
            add_record(
                title=title,
                synopsis=syn,
                source_type="VISUAL_NOVEL_DATESIM",
                genres=list(genres) + list(tags[:4]),
                score=_safe_float(item.get("rating_score"), 75.0),
                popularity=5000,
                origin="VNDB_2026",
            )
    print(f"[1/3] After Visual Novels 2026: {len(records)} records")

    # 2. Load LightNovel5000 descriptions (949 pure Light Novels)
    ln_path = HF_CACHE / "ln5000_desc.xlsx"
    if ln_path.exists():
        df_ln = pd.read_excel(ln_path)
        for _, row in df_ln.iterrows():
            title = str(row.get("Title") or "").strip()
            des = str(row.get("Des") or "").strip()
            if des.startswith(title):
                des = des[len(title) :].lstrip("内容简介：: ")
            add_record(
                title=title,
                synopsis=des,
                source_type="LIGHT_NOVEL",
                genres=["Light Novel"],
                score=80.0,
                popularity=6000,
                origin="LightNovel5000",
            )
    print(f"[2/3] After LightNovel5000: {len(records)} records")

    # 3. Load MAL CSV map for enriching themes/sources + AniList 2025 (19,788 works)
    mal_themes: dict[int, list[str]] = {}
    mal_source: dict[int, str] = {}
    mal_csv = HF_CACHE / "lyfesan_myanimelist-top-anime-dataset" / "mal_top_anime_dataset.csv"
    if mal_csv.exists():
        df_mal = pd.read_csv(mal_csv)
        for _, r in df_mal.iterrows():
            t_en = str(r.get("Title") or "").strip().lower()
            th = str(r.get("Themes") or "")
            src = str(r.get("Source") or "")
            if t_en:
                if th and th != "nan":
                    mal_themes[hash(t_en)] = [x.strip() for x in th.split(",") if x.strip()]
                if src and src != "nan":
                    mal_source[hash(t_en)] = src.strip()

    ani_path = HF_CACHE / "anilist_2025.json"
    ani_candidates: list[tuple[int, dict[str, Any]]] = []
    if ani_path.exists():
        for line in ani_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("isAdult"):
                continue
            desc = obj.get("description")
            if not desc or len(str(desc)) < 80:
                continue
            src = str(obj.get("source") or "ORIGINAL").upper()
            # Priority tiers: LIGHT_NOVEL & VISUAL_NOVEL & VIDEO_GAME first, then MANGA (incl. KR Manhwa / CN Manhua), then high-pop ORIGINAL
            if src == "LIGHT_NOVEL":
                prio = 5
                stype = "LIGHT_NOVEL"
            elif src == "VISUAL_NOVEL":
                prio = 5
                stype = "VISUAL_NOVEL_DATESIM"
            elif src == "VIDEO_GAME":
                prio = 4
                stype = "RPG_GAME_LORE"
            elif src in ("NOVEL", "WEB_NOVEL"):
                prio = 5
                stype = "WEB_NOVEL"
            elif src == "MANGA":
                country = str(obj.get("countryOfOrigin") or "JP").upper()
                prio = 4 if country in ("KR", "CN") else 3
                stype = "MANHWA_LORE" if country == "KR" else ("MANHUA_LORE" if country == "CN" else "MANGA_LORE")
            else:
                prio = 2
                stype = "ANIME_WORLD_LORE"

            pop = int(obj.get("popularity") or 0)
            ani_candidates.append((prio * 1_000_000 + pop, {"obj": obj, "stype": stype}))

    ani_candidates.sort(key=lambda x: x[0], reverse=True)
    for _, bundle in ani_candidates:
        if len(records) >= TARGET_COUNT:
            break
        obj = bundle["obj"]
        title = obj.get("title_english") or obj.get("title_romaji") or ""
        romaji = obj.get("title_romaji") or ""
        full_title = f"{title} ({romaji})" if (title and romaji and title.lower() != romaji.lower()) else (title or romaji)
        genres = list(obj.get("genres") or [])
        extra_th = mal_themes.get(hash(str(romaji).strip().lower()), [])
        add_record(
            title=full_title,
            synopsis=obj.get("description") or "",
            source_type=bundle["stype"],
            genres=genres + extra_th,
            score=float(obj.get("averageScore") or 0.0),
            popularity=int(obj.get("popularity") or 0),
            origin=f"AniList_{obj.get('countryOfOrigin', 'JP')}",
        )

    print(f"[3/3] Total curated Novel/LN/VN/Manga Lorebook records: {len(records)}")

    # Assign stable IDs & write JSONL
    by_source: dict[str, int] = {}
    by_world: dict[str, int] = {}
    datesim_count = 0

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for idx, rec in enumerate(records, 1):
            rec["id"] = f"lore_{idx:05d}"
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            st = rec["source_type"]
            wid = rec["world_id"]
            by_source[st] = by_source.get(st, 0) + 1
            by_world[wid] = by_world.get(wid, 0) + 1
            if rec["is_datesim_romance"]:
                datesim_count += 1

    # Embed all 8,000 passages with OnnxE5Embedder (max_length=96 for fast indexing, stored as float16)
    print("Building E5 ONNX vector index for", len(records), "works (max_length=96)...")
    t_emb0 = time.perf_counter()
    embedder = OnnxE5Embedder(max_length=96)
    passages = [
        f"{r['title']} [{', '.join(r['genres'][:4])}] ({r['world_id']}): {r['premise'][:240]}"
        for r in records
    ]
    vecs = embedder.encode_passages(passages, batch_size=64)
    vecs_f16 = vecs.astype(np.float16)
    np.save(OUT_EMB, vecs_f16)
    emb_sec = round(time.perf_counter() - t_emb0, 2)

    stats = {
        "total_works": len(records),
        "datesim_and_romance_works": datesim_count,
        "by_source_type": by_source,
        "by_world_id": dict(sorted(by_world.items())),
        "embedding_shape": list(vecs_f16.shape),
        "embedding_dtype": "float16",
        "embedding_file_mb": round(OUT_EMB.stat().st_size / (1024 * 1024), 2),
        "jsonl_file_mb": round(OUT_JSONL.stat().st_size / (1024 * 1024), 2),
        "index_build_seconds": emb_sec,
        "total_build_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE! Stats:", json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
