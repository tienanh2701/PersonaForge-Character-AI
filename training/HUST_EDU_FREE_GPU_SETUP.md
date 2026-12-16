# Hướng dẫn Mở Server GPU Miễn phí Tốt nhất với Email Sinh viên HUST (`@sis.hust.edu.vn`)

> **Lưu ý bảo mật quan trọng:** Hệ thống sandbox tự động chặn đăng nhập trực tiếp vào các cổng xác thực Microsoft Entra ID (`login.microsoftonline.com` của HUST có 2FA Authenticator) và không bao giờ lưu mật khẩu vào mã nguồn. Bạn hãy **đổi lại mật khẩu email trường** sau khi kích hoạt xong để đảm bảo an toàn tài khoản.

Email sinh viên ĐH Bách Khoa Hà Nội (`@sis.hust.edu.vn`) mở khóa **3 nguồn GPU miễn phí mạnh nhất** hiện nay (vượt xa tài khoản Gmail thông thường):

---

## 1. Lựa chọn #1 (Chạy ngay trong 3 phút, ổn định nhất): **Kaggle `2× Tesla T4 (30 GB VRAM)`**
- **Cấu hình:** **30 GB VRAM (`GPU T4 x2`)**, 30 giờ GPU miễn phí mỗi tuần, cho phép **chạy ngầm tới 12 tiếng** (*Save & Run All*) kể cả khi bạn tắt máy tính.
- **Cách chạy bộ dữ liệu 1.256 mẫu vừa tạo:**
  1. Đăng nhập `https://www.kaggle.com`, vào **Settings -> Phone Verification** xác minh SĐT 1 lần để mở khóa GPU.
  2. Bấm **Create -> New Notebook -> File -> Import Notebook** và chọn file:
     `persona_ai/training/PersonaForge_Unsloth_QLoRA_Kaggle_Colab.ipynb`
  3. Cột phải mục **Input -> Upload Dataset**: tải lên file `persona_ai/data/training/personaforge_datesim_ln_sft.jsonl` (1.256 mẫu).
  4. Mục **Session Options -> Accelerator**: chọn **`GPU T4 x2`** -> bấm **Run All** (hoặc **Save Version -> Save & Run All**).
  5. Sau ~15–20 phút, tải file `.gguf` trong thẻ **Output (`personaforge_gguf/`)** về máy!
  - *(Hoặc tự động hóa bằng CLI: tải `kaggle.json` vào `~/.kaggle/kaggle.json`, chạy `pip install kaggle` và `python training/push_to_kaggle.py --username <user>`).*

---

## 2. Lựa chọn #2 (Đặc quyền riêng của `@sis.hust.edu.vn` — Không cần thẻ Visa): **Azure for Students (\$100) + GitHub Student Pack**
1. **Microsoft Azure for Students (\$100 credit miễn phí, gia hạn mỗi năm):**
   - Vào `https://azure.microsoft.com/en-us/free/students/` -> bấm **Start Free** -> đăng nhập thẳng bằng email Microsoft 365 của trường (`@sis.hust.edu.vn` + xác nhận 2FA Microsoft Authenticator trên điện thoại).
   - Hệ thống nhận diện ngay tên miền đại học HUST mà **không yêu cầu thẻ tín dụng**.
   - Dùng \$100 credit tạo máy ảo GPU **`Standard_NC4as_T4_v3` (Tesla T4 16 GB VRAM, 4 vCPU, 28 GB RAM)** hoặc dùng **Azure Machine Learning Studio** để train model 7B–14B thoải mái.
2. **GitHub Student Developer Pack + Lightning AI Education:**
   - Vào `https://education.github.com/pack`, thêm email `@sis.hust.edu.vn` để nhận gói Student Pack (kèm DigitalOcean \$200 credit / Paperspace / Lightning AI GPU hours).

---

## 3. Cắm file `.gguf` sau khi train xong vào lại PersonaForge

Sau khi tải file `personaforge-q4_k_m.gguf` từ Kaggle/Colab/Azure về máy (ví dụ lưu tại `persona_ai/models/personaforge-q4_k_m.gguf`), bạn chỉ cần chạy:

```powershell
$env:PERSONA_LLM_MODEL_PATH = "c:\Users\Admin\Documents\Tài liệu của TAnh\2026.1\VibeApp\My game\persona_ai\models\personaforge-q4_k_m.gguf"
.\start_sandbox.ps1 -OpenBrowser
```
