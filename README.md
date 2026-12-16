# PersonaForge — AI Mô phỏng Tính cách Nhân vật Game (Female Archetypes & Multi-World)

Hệ thống AI nhập vai nhân vật nữ có **trí nhớ dài hạn**, **trạng thái tâm lý có quán tính**, **5 bậc tình cảm Date-Sim**, **37 tag tính cách Manga/Anime/Manhwa**, **8 gói bối cảnh đa thời đại**, và **kho 8.000 bộ Light Novel / Visual Novel** lập chỉ mục vector ONNX (`e5-small`), chạy cục bộ trên GPU VRAM thấp (đã kiểm thử trên GTX 1650 4GB).

## Tính năng chính

- **4 Hình mẫu Nhân vật Nữ (`data/personas/`):**
  - `stoic_pragmatist`: Nữ Kiếm sĩ Trầm tĩnh (`Kuudere`, *Mikasa, Cha Hae-In, Violet Evergarden*)
  - `cunning_trickster`: Nữ Mưu sĩ Tinh quái (`Sadodere / Villainess`, *Penelope Eckhart, Medea Solon, Shinobu Kocho*)
  - `passionate_idealist`: Nữ Đồng hành Nhiệt huyết (`Genki`, *Nobara, Yona, Maka, Erza*)
  - `guarded_intellectual`: Nữ Học giả Trầm tư (`Tsundere / Dandere`, *Frieren, Maomao, Kaguya*)
- **Từ điển 37 Tag Manga/Anime (`data/tags/manga_personality_tags.json`):** Hỗ trợ phối nhiều tag cùng lúc ở chế độ Custom và gắn nhãn dữ liệu huấn luyện.
- **8 Gói Bối cảnh Đa Thời đại (`data/worlds/`):** Cổ đại Á Đông/Murim, Dark Fantasy RPG, Steampunk, Đời thường, Hậu tận thế, Cyberpunk, Interstellar/Vũ trụ, và Hunter/Hệ thống.
- **Kho 8.000 bộ Light Novel & Visual Novel (`data/novels/novel_lorebook.jsonl` + `storage/novel_lorebook_e5.npy`):** Tra cứu không khí bối cảnh trong ~2–11 ms bằng `OnnxE5Embedder`.
- **Cơ chế Dating Sim (`src/datesim.py`):** 5 bậc quan hệ (*Lạnh nhạt → Mới quen → Thân quen → Rung động → Tri kỷ*), tự động trích xuất và ghim Hồ sơ Người chơi (tên, quà tặng, lời hẹn, sở thích).
- **Lõi Streaming SSE (`src/persona_engine.py`, `src/api.py`):** Sinh đồng thời `[THOUGHT]`, `[STATE]`, `[REPLY]` trong 1 lượt gọi LLM, hỗ trợ `--lora-scaled` và Web Sandbox 3 cột (`web/`).

## Cấu trúc thư mục

```text
persona_ai/
├── data/
│   ├── personas/          # 4 hồ sơ nhân vật nữ (100% female)
│   ├── worlds/            # 8 gói bối cảnh + ma trận xưng hô nữ
│   ├── tags/              # Từ điển 37 tag Manga/Anime
│   ├── novels/            # Kho 8.000 bộ Light Novel / Visual Novel (Date-Sim)
│   └── training/          # Bộ dữ liệu ChatML JSONL (114 hội thoại tinh tuyển)
├── src/                   # FastAPI, PersonaEngine, MemoryStore, StateStore, DateSim, WorldAdapter
├── web/                   # Giao diện Web Sandbox 3 cột (Preset 4x8, Custom Multi-Tag, Brain Inspector)
├── training/              # Notebook QLoRA Kaggle/Colab & script tạo dataset
├── scripts/               # Script dựng chỉ mục 8.000 LN/VN
├── tests/                 # Bộ kiểm thử đơn vị & API (9/9 PASS)
├── results/               # Báo cáo đánh giá thực tế & kết quả benchmark
└── start_sandbox.ps1      # Script khởi chạy local trên Windows
```

## Chạy nhanh trên Windows (Tái lập 100% trên máy mới)

Yêu cầu Python 3.11+. Clone repo và chạy 3 lệnh sau để tự động tải `llama-server.exe` (Vulkan), `e5-small` ONNX và `Qwen2.5-3B-Instruct-Q4_K_M` (kèm sẵn trọng số LoRA `models/personaforge-lora-f16.gguf` trong repo):

```powershell
git clone https://github.com/tienanh2701/PersonaForge-Character-AI.git
cd PersonaForge-Character-AI
pip install -r requirements.txt
python scripts/setup_assets.py
powershell -ExecutionPolicy Bypass -File .\start_sandbox.ps1 -OpenBrowser
```

*(Nếu máy đã có sẵn `../HealthCare`, có thể chạy `python scripts/setup_assets.py --check` để kiểm tra mà không cần tải lại).*

Truy cập `http://persona.localhost:8005` (hoặc `http://127.0.0.1:8005`).

## Chạy kiểm thử

```powershell
$env:PYTHONUTF8 = "1"
python -m unittest tests/test_persona_system.py -v
```
