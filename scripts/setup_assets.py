"""Download and verify local runtime assets for PersonaForge.

Usage:
    python scripts/setup_assets.py
    python scripts/setup_assets.py --check
    python scripts/setup_assets.py --skip-llm --skip-llama-bin
    python scripts/setup_assets.py --force
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Iterable

import requests

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

ROOT = Path(__file__).resolve().parent.parent

HF_E5_BASE = "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main"
HF_LLM_BASE = "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main"

LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
LLAMA_FALLBACK_ZIP_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/"
    "b12620/llama-b12620-bin-win-vulkan-x64.zip"
)

ONNX_MODEL_FILES = [
    ("models/e5-small/model.onnx", f"{HF_E5_BASE}/onnx/model_qint8_avx512_vnni.onnx"),
    ("models/e5-small/tokenizer.json", f"{HF_E5_BASE}/tokenizer.json"),
    ("models/e5-small/tokenizer_config.json", f"{HF_E5_BASE}/tokenizer_config.json"),
    ("models/e5-small/config.json", f"{HF_E5_BASE}/config.json"),
]

LLM_FILES = [
    (
        "models/llm/qwen2.5-3b-instruct-q4_k_m.gguf",
        f"{HF_LLM_BASE}/qwen2.5-3b-instruct-q4_k_m.gguf",
    ),
]

LLAMA_REQUIRED_FILES = [
    "bin/llama/llama-server.exe",
    "bin/llama/llama.dll",
    "bin/llama/ggml-vulkan.dll",
]


def _resolve_sibling_healthcare() -> Path | None:
    for cand in (ROOT.parent / "HealthCare", ROOT.parent.parent / "HealthCare"):
        if cand.exists():
            return cand
    return None


def _make_session() -> requests.Session:
    session = requests.Session()
    headers = {"User-Agent": "PersonaForge-Asset-Setup/1.0"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    session.headers.update(headers)
    return session


def _fmt_size(num_bytes: int) -> str:
    mb = num_bytes / (1024 * 1024)
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB"
    return f"{mb:.2f} MB"


def download_file(
    session: requests.Session,
    url: str,
    dest: Path,
    *,
    force: bool = False,
    retries: int = 4,
) -> None:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[skip] {dest.relative_to(ROOT)} ({_fmt_size(dest.stat().st_size)})")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(dest.name + ".part")

    for attempt in range(1, retries + 1):
        try:
            with session.get(url, stream=True, timeout=120, allow_redirects=True) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                downloaded = 0
                bar = (
                    tqdm(
                        total=total or None,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=dest.name,
                        leave=False,
                    )
                    if tqdm is not None
                    else None
                )
                try:
                    with open(tmp_path, "wb") as handle:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            handle.write(chunk)
                            downloaded += len(chunk)
                            if bar is not None:
                                bar.update(len(chunk))
                finally:
                    if bar is not None:
                        bar.close()

            if total and downloaded != total:
                raise RuntimeError(
                    f"Incomplete download for {dest.name}: {downloaded} / {total} bytes"
                )
            os.replace(tmp_path, dest)
            print(f"[ok]   {dest.relative_to(ROOT)} ({_fmt_size(downloaded)})")
            return
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt == retries:
                raise RuntimeError(f"Failed downloading {url}: {exc}") from exc
            wait_s = attempt * 1.5
            print(f"[retry {attempt}/{retries}] {dest.name}: {exc} (waiting {wait_s:.1f}s)")
            time.sleep(wait_s)


def resolve_llama_vulkan_url(session: requests.Session) -> str:
    try:
        resp = session.get(
            LLAMA_RELEASES_API,
            headers={"Accept": "application/vnd.github+json"},
            timeout=20,
        )
        resp.raise_for_status()
        for release in resp.json():
            for asset in release.get("assets", []):
                name = str(asset.get("name", "")).lower()
                if "win-vulkan-x64.zip" in name:
                    return str(asset["browser_download_url"])
    except Exception as exc:
        print(f"[warn] Could not query latest llama.cpp release ({exc}); using fallback.")
    return LLAMA_FALLBACK_ZIP_URL


def setup_llama_server(session: requests.Session, *, force: bool = False) -> None:
    required = [ROOT / rel for rel in LLAMA_REQUIRED_FILES]
    if all(p.exists() and p.stat().st_size > 0 for p in required) and not force:
        print("[skip] bin/llama/llama-server.exe and Vulkan DLLs already present")
        return

    llama_dir = ROOT / "bin" / "llama"
    llama_dir.mkdir(parents=True, exist_ok=True)
    zip_url = resolve_llama_vulkan_url(session)
    zip_path = ROOT / "bin" / "llama-vulkan-tmp.zip"

    print(f"[info] Fetching llama.cpp Vulkan binary from {zip_url}")
    try:
        download_file(session, zip_url, zip_path, force=True)
        extracted = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                base = os.path.basename(info.filename)
                if base.lower() == "llama-server.exe" or base.lower().endswith(".dll"):
                    target = llama_dir / base
                    with zf.open(info) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    extracted += 1
        print(f"[ok]   Extracted {extracted} files into bin/llama/")
    finally:
        if zip_path.exists():
            zip_path.unlink(missing_ok=True)


def iter_expected_relpaths(skip_llm: bool, skip_llama_bin: bool) -> Iterable[str]:
    for rel, _ in ONNX_MODEL_FILES:
        yield rel
    if not skip_llm:
        for rel, _ in LLM_FILES:
            yield rel
    if not skip_llama_bin:
        for rel in LLAMA_REQUIRED_FILES:
            yield rel


def check_assets(skip_llm: bool, skip_llama_bin: bool) -> int:
    hc = _resolve_sibling_healthcare()
    missing: list[str] = []
    total_bytes = 0

    for rel in iter_expected_relpaths(skip_llm=skip_llm, skip_llama_bin=skip_llama_bin):
        local_p = ROOT / rel
        sibling_p = (hc / rel) if hc else None
        found = None
        note = ""
        if local_p.exists() and local_p.stat().st_size > 0:
            found = local_p
        elif sibling_p and sibling_p.exists() and sibling_p.stat().st_size > 0:
            found = sibling_p
            note = " (via ../HealthCare)"

        if found is not None:
            size = found.stat().st_size
            total_bytes += size
            print(f"[ok]      {rel} ({_fmt_size(size)}){note}")
        else:
            missing.append(rel)
            print(f"[missing] {rel}")

    lora_p = ROOT / "models" / "personaforge-lora-f16.gguf"
    if lora_p.exists() and lora_p.stat().st_size > 0:
        print(f"[ok]      models/personaforge-lora-f16.gguf ({_fmt_size(lora_p.stat().st_size)})")
    else:
        print("[warn]    models/personaforge-lora-f16.gguf not found (will run base model)")

    if missing:
        print(f"\nMissing {len(missing)} required asset(s). Run: python scripts/setup_assets.py")
        return 1

    print(f"\nAll required runtime assets verified ({_fmt_size(total_bytes)} tracked).")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download or verify local ONNX embedder, Qwen2.5-3B GGUF, and llama-server."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that all expected local assets exist without downloading.",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip downloading/checking the Qwen2.5-3B-Instruct GGUF model.",
    )
    parser.add_argument(
        "--skip-llama-bin",
        action="store_true",
        help="Skip downloading/checking the Windows Vulkan llama-server binary.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download existing files even if already present.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.check:
        return check_assets(skip_llm=args.skip_llm, skip_llama_bin=args.skip_llama_bin)

    session = _make_session()
    print("=== Downloading ONNX e5-small embedding model ===")
    for rel, url in ONNX_MODEL_FILES:
        download_file(session, url, ROOT / rel, force=args.force)

    if not args.skip_llm:
        print("\n=== Downloading Qwen2.5-3B-Instruct GGUF model ===")
        for rel, url in LLM_FILES:
            download_file(session, url, ROOT / rel, force=args.force)

    if not args.skip_llama_bin:
        print("\n=== Setting up llama.cpp Windows Vulkan server ===")
        setup_llama_server(session, force=args.force)

    print("\n=== Final asset verification ===")
    return check_assets(skip_llm=args.skip_llm, skip_llama_bin=args.skip_llama_bin)


if __name__ == "__main__":
    sys.exit(main())
