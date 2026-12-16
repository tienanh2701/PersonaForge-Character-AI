# Ghi chép đánh giá thực tế hệ thống PersonaForge sau các vòng test

Tài liệu này ghi lại toàn bộ kết quả quan sát được trong quá trình xây dựng, huấn luyện thử nghiệm và chạy test thực tế hệ thống mô phỏng tính cách nhân vật nữ (`persona_ai`) trên phần cứng hiện có. Mục tiêu là nhìn thẳng vào những gì đã chạy được và những điểm còn yếu do giới hạn máy (GTX 1650 4GB VRAM) và lượng dữ liệu còn ít.

---

## 1. Cấu hình thử nghiệm và dữ liệu thực tế

- **Phần cứng chạy local:** GPU NVIDIA GTX 1650 (4GB VRAM) chạy `llama-server.exe` (backend Vulkan1) + CPU chạy `e5-small` ONNX để nhúng vector bộ nhớ và tra cứu lorebook.
- **Mô hình nền:** `Qwen2.5-3B-Instruct` lượng tử hóa `Q4_K_M` (~1.93 GB).
- **Huấn luyện LoRA trên Kaggle (`GPU T4 x2`):**
  - Chạy trong 23 phút 36 giây, loss cuối đạt `0.6444` trên 1.256 mẫu SFT định dạng ChatML (gồm 104 mẫu viết tay theo 4 tính cách / 8 bối cảnh và 1.152 mẫu sinh tổ hợp gắn với thông tin 8.000 bộ Light Novel / Visual Novel lấy từ Hugging Face).
  - Sau khi kiểm tra thấy chạy toàn bộ trọng số train (`scale = 1.0`) bị học vẹt câu mẫu, hệ thống được chỉnh sang chạy model gốc kết hợp trộn LoRA ở mức `scale = 0.20` (`models/personaforge-lora-f16.gguf`).
  - Dữ liệu SFT trên đĩa cũng đã được lọc lại còn 114 hội thoại đa lượt không lặp mẫu để dùng cho các lần train sau.

---

## 2. Diễn biến chất lượng qua 4 vòng test

### Vòng 1: Chạy model gốc với prompt bản đầu
- **Vấn đề gặp phải:** Model 3B chép nguyên văn các câu `catchphrases` có sẵn trong file cấu hình nhân vật (lặp đi lặp lại cùng một câu ở lượt 1 và lượt 3, lượt 2 và lượt 4). Do câu mẫu dùng cặp đại từ `tôi - cậu` nên dù người chơi nói theo giọng cổ trang `ta - ngươi - nàng`, nhân vật vẫn bị kéo về `tôi - cậu`. Điểm thiện cảm đứng im ở `0` suốt 4 lượt và không hiện suy nghĩ thầm. Ở lượt 4 bị đảo ngược vai (người chơi hỏi mong muốn của nhân vật nhưng nhân vật lại hỏi ngược lại như mình đang đi nhờ vả).

### Vòng 2: Rút gọn prompt, bỏ câu mẫu cứng và đồng bộ lịch sử
- **Cải thiện:** Hết hoàn toàn lỗi lặp câu mẫu; giữ được xưng hô `ta - huynh` trong bối cảnh cổ trang; thiện cảm và tin cậy tăng giảm theo đúng ngữ cảnh (`+5` lên `+17`, tin cậy `20` lên `29`). Đọc hiểu tốt hơn ở kịch bản đời thường (nhớ được tên người chơi và món đồ vừa tặng).
- **Tồn tại:** Thỉnh thoảng model 3B vẫn làm rơi thẻ đóng kiểu `[/REPLY]` hoặc bỏ trống phần suy nghĩ thầm ở một vài lượt, phải dùng biểu thức chính quy lọc lại ở tầng code.

### Vòng 3: Chạy thẳng file GGUF sau khi train Kaggle (`scale = 1.0`)
- **Cải thiện:** Model bám rất chắc cấu trúc 3 phần (suy nghĩ thầm, trạng thái, lời thoại) và biết tự chèn cử chỉ ngắn đặt trong dấu sao.
- **Vấn đề phát sinh:** Vì train 3 epoch với learning rate `2e-4` trên 1.152 mẫu sinh theo khung, model bị overfit. Khi test 6 lượt ở bối cảnh cổ trang, nhân vật tự bịa ra tên nhân vật phụ từ dữ liệu train (như gọi người chơi là "Mạc Võ Triệt") dù người chơi chưa hề giới thiệu tên, và trả lời lệch trọng tâm câu hỏi để lái về kịch bản đã học thuộc.

### Vòng 4: Trộn LoRA ở mức nhẹ (`scale = 0.20`) và test bối cảnh tự tạo
Thử nghiệm hai kịch bản dài trên giao diện web:
- **Kịch bản 1 — Nữ học giả Tsundere/Dandere trong bối cảnh Học đường (3 lượt):**
  - Lượt 1 người chơi tên Minh hỏi thăm ở câu lạc bộ sách; lượt 2 tặng trà sữa ít đường; lượt 3 rủ mai đi thư viện.
  - Phản hồi tự nhiên, đúng mạch (nhắc tên sách Murakami, cảm ơn ly trà sữa, hẹn sắp xếp chiều mai). Bộ nhớ tự động ghim tên `Minh` và món quà `ly trà sữa ít đường` (`Sim: 0.91`, độ quan trọng `10/10`). Giai đoạn quan hệ tự chuyển từ mới quen lên thân quen (`Thiện cảm +17`, `Tin cậy 44`, `Stress 1`).
  - Tốc độ trung bình: thời gian ra chữ đầu tiên (TTFT) khoảng `2.2 - 2.4 giây`, tổng thời gian `4.0 - 4.5 giây/lượt`.
- **Kịch bản 2 — Nhân vật tự tạo "Hạ Vy" (phối 4 tag Genki, Tsundere, Deredere, Protective) trong bối cảnh Hậu tận thế tự mô tả (4 lượt):**
  - Hệ thống tự khớp mô tả tự do về đúng nền `Hậu tận thế / Sinh tồn`, đưa được chi tiết đúng bối cảnh vào thoại (nhắc tới khu cách ly QZ, nước sạch chỉ đủ dùng đến sáng, mặt nạ phòng độc).
  - Giữ được mạch tâm lý ở cả 4 lượt: lúc nghe tiếng cào ngoài cửa sắt thì chuyển sang cảnh giác (`Stress 18`), khi được băng bó và chia nước sạch thì dịu lại (`Stress 13`, `Thiện cảm +15`), lúc được khen thì ngại ngùng và vẫn nhớ đúng tên người chơi (`Nam`) ở lượt cuối (`Thiện cảm +20`, `Tin cậy 43`, `Stress 1`).
  - Tốc độ: TTFT `2.0 - 3.0 giây`, tổng `4.3 - 5.5 giây/lượt`.

---

## 3. Những hạn chế thực tế vẫn còn tồn tại

1. **Lệch đại từ xưng hô khi người chơi dùng cách gọi khác mặc định:** Trong kịch bản Hậu tận thế, bảng xưng hô nền của bối cảnh đặt mặc định là `tôi - anh/cô`. Khi người chơi xưng `tớ - cậu`, nhân vật vẫn đáp `tôi - anh` ở 3 lượt đầu, đến lượt 4 lại tự chuyển sang `"tớ nhớ rõ rồi"` nhưng câu sau vẫn gọi `"anh ấy tên Nam"`. Model 3B chưa đủ linh hoạt để tự điều chỉnh đại từ khớp theo người đối diện nếu luật trong prompt nói khác.
2. **Suy nghĩ thầm đôi lúc nhảy ngôi kể:** Ở bài test Hậu tận thế, thay vì nghĩ ở ngôi thứ nhất (`Mình thấy hơi ngại...`), model 3B lại viết suy nghĩ ở ngôi thứ ba (`Hạ Vy cảm thấy ngại ngùng...`, `Cô ấy chắc chắn sẽ muốn...`), giống giọng người kể chuyện hơn là nội tâm nhân vật.
3. **Chiều sâu tính cách phức tạp chưa thật sự sắc:** Khi ghép 4 tag cùng lúc (vừa tốt bụng, vừa năng động, vừa tsundere), câu thoại ra được nét ngại ngùng nhưng câu chữ đôi lúc vẫn hơi gượng hoặc tối nghĩa (ví dụ câu *"Thôi đi anh! Anh còn trẻ hơn tôi nhiều mà!"* khi đáp lại lời khen dũng cảm).
4. **Hạn chế của kho 8.000 bộ truyện/tiểu thuyết:** Nguồn dữ liệu lấy từ Hugging Face chủ yếu là tên tác phẩm, thể loại và tóm tắt cốt truyện tiếng Anh/Trung. Hiện tại nó giúp ích cho việc nhận diện không khí bối cảnh ở bước khởi tạo, nhưng không trực tiếp cung cấp vốn câu thoại tiếng Việt tự nhiên cho model lúc nói chuyện.
5. **Độ trễ trên GTX 1650:** TTFT dao động 2–3 giây và tổng thời gian chờ một câu trả lời hoàn chỉnh khoảng 4–5.5 giây. Mức này chấp nhận được khi test trên web sandbox, nhưng nếu đưa vào game hành động nhịp độ nhanh sẽ hơi chậm nếu không có luồng hiển thị từng chữ (streaming) hoặc câu đệm.

---

## 4. Đánh giá tổng kết

- **Mức độ đạt được hiện tại:** Hệ thống hoạt động ổn định như một bản mẫu (prototype) hoàn chỉnh để thử nghiệm cơ chế NPC có trí nhớ, có trạng thái cảm xúc tích lũy qua nhiều lượt và có thể đổi qua lại giữa các bối cảnh khác nhau. Bộ nhớ vector (`e5-small` ONNX) truy xuất nhanh (1–12ms) và bắt đúng thông tin cá nhân người chơi.
- **Giới hạn cần chấp nhận với cấu hình hiện tại:** Với model 3B lượng tử hóa 4-bit và lượng dữ liệu hội thoại tiếng Việt tự nhiên còn ít, AI chưa thể giữ 100% độ tinh tế ở các tình huống tâm lý phức tạp hoặc bối cảnh có nhiều luật lệ hẹp.
- **Hướng nâng cấp thực tế nhất khi làm tiếp:** Không nên cố nhồi thêm dữ liệu sinh máy móc vào model 3B vì dễ gây học vẹt. Nếu muốn nâng cao chất lượng, cần chuyển base model lên cỡ 7B–9B trên Kaggle và dùng 300–500 đoạn hội thoại tiếng Việt tự nhiên viết sát đúng thể loại game thực tế cần làm.
