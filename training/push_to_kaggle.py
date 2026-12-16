"""CLI helper to push PersonaForge SFT dataset & QLoRA training kernel directly to Kaggle 2xT4 GPUs."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SFT_FILE = PROJECT_ROOT / "data" / "training" / "personaforge_datesim_ln_sft.jsonl"
NB_FILE = PROJECT_ROOT / "training" / "PersonaForge_Unsloth_QLoRA_Kaggle_Colab.ipynb"
BUILD_DIR = PROJECT_ROOT / "storage" / "kaggle_bundle"


def main() -> None:
    parser = argparse.ArgumentParser(description="Push PersonaForge QLoRA job to Kaggle Free 2xT4 GPU.")
    parser.add_argument("--username", required=True, help="Your Kaggle username (from kaggle.json)")
    args = parser.parse_args()

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print(f"[!] Chưa tìm thấy API token tại {kaggle_json}.")
        print("    1. Đăng nhập https://www.kaggle.com -> Settings -> Account -> 'Create New Token'")
        print(f"    2. Đặt file kaggle.json vào {kaggle_json} rồi chạy lại lệnh này.")
        sys.exit(1)

    ds_dir = BUILD_DIR / "dataset"
    kn_dir = BUILD_DIR / "kernel"
    ds_dir.mkdir(parents=True, exist_ok=True)
    kn_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(SFT_FILE, ds_dir / SFT_FILE.name)
    ds_slug = f"{args.username}/personaforge-datesim-ln-sft"
    (ds_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "PersonaForge DateSim LN SFT",
                "id": ds_slug,
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    shutil.copy2(NB_FILE, kn_dir / NB_FILE.name)
    (kn_dir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{args.username}/personaforge-unsloth-qlora-train",
                "title": "PersonaForge Unsloth QLoRA Train",
                "code_file": NB_FILE.name,
                "language": "python",
                "kernel_type": "notebook",
                "is_private": "true",
                "enable_gpu": "true",
                "enable_internet": "true",
                "dataset_sources": [ds_slug],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("[1/2] Pushing dataset to Kaggle...")
    subprocess.run(["kaggle", "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], check=False)
    print("[2/2] Pushing & starting GPU notebook on Kaggle...")
    subprocess.run(["kaggle", "kernels", "push", "-p", str(kn_dir)], check=True)
    print(f"Done! Track GPU training at: https://www.kaggle.com/code/{args.username}/personaforge-unsloth-qlora-train")


if __name__ == "__main__":
    main()
