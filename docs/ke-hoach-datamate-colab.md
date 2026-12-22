# Kế hoạch sửa đổi & bổ sung: Chatbot phân tích dữ liệu doanh nghiệp DataMate trên Google Colab Pro

> Tài liệu này đánh giá kế hoạch khởi đầu [ke-hoach-chatbot-doanh-thu.md](../ke-hoach-chatbot-doanh-thu.md) đối chiếu trực tiếp với bộ dữ liệu **DataMate** trong `data/`, **Thể lệ Zalo AI Challenge 2026** (`zalo-ai-challenge-regulations-en.pdf`), và điều kiện thực thi **Google Colab Pro (450 Compute Units - CU)**.

---

## 1. Đánh giá kế hoạch cũ

### 1.1. Những điểm cốt lõi RẤT TỐT cần giữ nguyên
1. **Kiến trúc Code-as-Action**: Không để LLM tự cộng trừ hay nhớ số; model chỉ sinh code Python/Pandas/SQLite, máy chạy code lấy kết quả chính xác từng đồng.
2. **Chia tập theo `business_id` (shop)**: Tránh rò rỉ dữ liệu câu hỏi/schema cùng một cửa hàng giữa train và validation.
3. **Đo Baseline trước khi Fine-tune**: Chỉ tốn ~60–80 CU để biết lỗi thật nằm ở đâu (đọc file, rulebook, hay logic code) trước khi đốt ngân sách train.
4. **Majority Voting + Abstain (từ chối trả lời khi không đồng thuận)**: Khớp hoàn toàn với cơ chế chấm điểm phạt **+1 / 0 / −1** của DataMate.

### 1.2. 8 lỗ hổng nghiêm trọng của kế hoạch cũ so với dữ liệu thật & Colab Pro

| # | Vấn đề trong kế hoạch cũ | Thực tế trong `data/` & `Thể lệ` & `Colab Pro` | Giải pháp sửa đổi trong nền tảng mới |
|---|---|---|---|
| **1** | **Giả định 1 bảng phẳng duy nhất (`orders` gồm 7 cột)** | Mỗi business có từ **1 đến 23 file dữ liệu** (`.csv`, `.xlsx` nhiều sheet theo tháng hoặc header gộp 2 dòng như `dev_013`, `.sqlite` 17 bảng 65k dòng như `biz_123`/`dev_006`). | Thay `loader.py` cứng bằng **Schema Profiler** (`schema_profiler.py`) + **README của từng business** + **thư viện `vn_utils.py`** để model tự viết code nối bảng đúng theo schema từng shop. |
| **2** | **Bỏ sót `rulebook.md` (khác nhau theo split), `calendar.csv` & ngành mới** | `train/rulebook.md` (14,6 KB) ≠ `public_test/rulebook.md` (18,8 KB). Public test có thêm *báo cáo tiền mặt theo ca*, *topping cà phê*, *giờ cao điểm*, *khách sộp/trung thành*, và **3 ngành mới** (*Mẹ và bé*, *Sửa xe*, *Điện thoại*). Câu hỏi Tết cần tra `calendar.csv`. | Xây **Selective Rulebook Router** (`rulebook.py`) tự động đọc `rulebook.md` của đúng split đang chạy, chèn luật chung + đúng mục ngành (kể cả ngành mới ở private test) + helper `get_tet_range()` tra `calendar.csv`. |
| **3** | **Tràn/cắt cụt Context (`max_length=2048` / `4096`)** | `public_test/rulebook.md` (~5.5k–7k token) + `README.md` (tới 8.5k ký tự) + schema vượt quá 2048 token -> model bị cắt cụt đầu/đuôi mất hết luật. | Dùng **Selective Rulebook Router** + **Compact Schema Card** (gom sheet theo tháng). Tăng `max_seq_length_infer=8192` trên vLLM và `max_seq_length_train=4096` với `train_on_responses_only=True`. |
| **4** | **Sai Format & Metric chấm điểm** | Rulebook §9 quy định **9 kiểu trả lời** (`number`, `percent`, `date`, `boolean`, `string`, `list`, `table`, `unanswerable`, `abstain`). Sai format bị **−1**, `percent` là `12.4` chứ không phải `0.124`, làm tròn nửa đồng lên (`ROUND_HALF_UP`), `table` không xét thứ tự dòng, `string`/`list`/`table` hỗ trợ `alias`. | Viết bộ **Local Evaluator chuẩn §9** (`metrics.py`) + validator format + hàm `round_half_up` / `round_half_up_int` dùng `Decimal` + kiểm chứng trên toàn bộ 3.000 câu train. |
| **5** | **9 file mojibake trùng lặp nằm trên đĩa** | `biz_112`, `biz_115`, `biz_118`, `biz_130`, `dev_001` có 9 file tên lỗi encoding (`Danh sĂ¡ch...xlsx`) trùng MD5 với file UTF-8 chuẩn. Nếu code model đọc `glob("*.xlsx")` sẽ **nhân đôi số liệu**! | Giữ nguyên `data/` gốc; `paths.py` tự lọc bỏ file mojibake trùng MD5 qua `CLEAN_FILES`; `pack_for_colab.py` đóng gói bản sạch lên Drive. |
| **6** | **Dữ liệu bẩn kiểu Việt Nam & Tự sinh câu hỏi giả** | Dữ liệu thật có `"79k"`, `"50.000đ"`, `"129 000"`, `"1 thg 6 2025"`, Excel serial `"45689"`, `"2 xe 4m3"`, ô trống kế thừa theo đơn, dòng trùng trong đơn. Kế hoạch cũ dùng `make_shop()` giả quá đơn giản, lệch phân phối. | Thay `make_shop()` bằng **Rejection Sampling (RFT)** trực tiếp trên **2.369 câu của 24 shop Train thật** (chỉ train từ các trajectory chạy ra kết quả khớp `+1` với `answers.jsonl`), hợp lệ theo Mục 4.2 Thể lệ. |
| **7** | **Tối ưu Google Colab Pro (450 CU) chưa đạt** | Đọc 100+ file Excel qua Google Drive FUSE cực chậm; gọi `model.generate(..., num_return_sequences=5)` không có vLLM prefix caching sẽ đốt CU gấp 5–10 lần; gọi `FastModel.for_inference(model)` lặp lại trong hàm `answer()`; `batch_size=2` ở `max_length=4096` dễ OOM trên L4 24GB. | (1) Giải nén `datamate_clean_data.tar.gz` xuống **SSD cục bộ `/content/work/data`**; (2) Suy luận bằng **vLLM (`enable_prefix_caching=True`)** & **gom câu hỏi theo `business_id`**; (3) `batch_size=1, grad_accum=8, bf16=True` + `train_on_responses_only=True`; (4) Append-only JSONL + checkpoint Drive mỗi 50 step. |
| **8** | **Lỗi kỹ thuật trong `runner.py` và `voting.py` cũ** | `runner.py` truyền `env={"PYTHONIOENCODING": "utf-8"}` làm mất `PATH`/`SYSTEMROOT`; `Counter(results)` so sánh chuỗi thô nên `[100]` và `[100.0]` hoặc bảng đổi thứ tự dòng bị chia phiếu. | `runner.py` kế thừa `os.environ`, chèn `PYTHONPATH` + giới hạn RAM/CPU (`resource.setrlimit` trên Linux); `voting.py` dùng `canonicalize_for_voting()` trước khi đếm phiếu. |

---

## 2. Kế hoạch 4 tuần đã sửa đổi cho Google Colab Pro (450 CU)

### Tuần 1: Nền tảng & Dữ liệu (Chạy CPU Local — 0–10 CU)
- **Bước 1.1 — Tuân thủ Thể lệ & Vệ sinh dữ liệu**: Chạy `scripts/check_data_hygiene.py`, xác nhận 30 shop train / 14 shop public_test, lọc 9 file mojibake trùng, kiểm tra PII & thiết lập `.gitignore`.
- **Bước 1.2 — Bộ tiện ích & Evaluator chuẩn §9**: Hoàn thiện `vn_utils.py`, `metrics.py`, `rulebook.py`, `schema_profiler.py`, `runner.py`, `voting.py`. Chạy toàn bộ unit test (`tests/`).
- **Bước 1.3 — Chia tập & Smoke set**: Chạy `scripts/make_splits.py` tách 30 shop train thành **24 Train (2.369 câu)** / **6 Val (631 câu)** phủ đủ ngành, đủ kiểu file (CSV, XLSX nhiều sheet, SQLite, mojibake) và đủ 8 kiểu đáp án; rút ra **60 câu `val_smoke`** để test nhanh.
- **Bước 1.4 — Profile & Đóng gói lên Colab**: Chạy `scripts/profile_businesses.py --split all` tạo sẵn 44 Compact Schema Card, sau đó chạy `scripts/pack_for_colab.py` tạo `datamate_clean_data.tar.gz` và `datamate_code.tar.gz` upload lên Google Drive.
- **Mốc hoàn thành Tuần 1**: Unit tests pass 100%, `metrics.py` đạt +1.0000 khi tự chấm `answers.jsonl`, sẵn sàng 2 file bundle trên Drive.

### Tuần 2: Baseline & Phân loại lỗi trên Colab L4 (60–80 CU)
- **Bước 2.1 — Khởi tạo môi trường Colab (`notebooks/00_colab_setup_and_eda.ipynb`)**: Mount Drive, copy & bung data xuống `/content/work/data` (SSD cục bộ), cài `requirements-colab.txt`, ghi lại `requirements-colab.lock.txt` về Drive.
- **Bước 2.2 — Smoke test 60 câu (`notebooks/01_baseline_eval_colab.ipynb`)**: Nạp `unsloth/Qwen3.5-9B` (hoặc fallback `Qwen/Qwen3-8B` / `Qwen2.5-Coder-7B-Instruct`) bằng **vLLM (`enable_prefix_caching=True`, `max_model_len=8192`)**, chạy 60 câu `val_smoke` (~5–10 phút). Kiểm tra format đầu ra & tỷ lệ thực thi code thành công.
- **Bước 2.3 — Chạy Baseline toàn bộ Val (631 câu)**: Gom nhóm theo `business_id` để tận dụng prefix caching (giảm ~60–70% thời gian prefill), bật `max_repair=1` (cho phép tự sửa 1 lần khi code lỗi traceback/format), lưu append-only JSONL lên Drive.
- **Bước 2.4 — Phân tích lỗi**: Thống kê breakdown điểm theo `type` và `business_id`. Phân nhóm lỗi: (a) parse dữ liệu bẩn -> bổ sung helper `vn_utils.py`, (b) hiểu sai luật -> chỉnh `rulebook.py` & `prompts.py`, (c) suy luận/code pandas yếu -> mục tiêu của Tuần 3.
- **Mốc hoàn thành Tuần 2**: Có điểm Baseline chính thức trên 631 câu Val và bảng thống kê lỗi theo từng loại.

### Tuần 3: Rejection Sampling & QLoRA Fine-tune trên Colab (180–220 CU)
- **Bước 3.1 — Rejection Sampling (RFT) trên 24 shop Train (`notebooks/02_rft_and_finetune_colab.ipynb`)**:
  - Chạy vLLM sinh `k=4` lời giải cho 2.369 câu thuộc 24 shop Train (tuân thủ Mục 4.2 Thể lệ).
  - Thực thi & chấm điểm từng lời giải bằng `metrics.py`: giữ lại tối đa 1–2 trajectory sạch nhất đạt `+1` cho mỗi câu (cả trajectory đúng ngay lần 1 và trajectory sửa lỗi thành công ở lần 2, cùng mẫu `unanswerable` chuẩn).
  - Lọc trùng, kiểm tra độ dài token ≤ 4096, lưu `sft_train.jsonl` lên Drive (mục tiêu 1.500–2.500 mẫu chất lượng cao).
- **Bước 3.2 — Smoke Fine-tune 200 mẫu (L4)**: Dùng Unsloth QLoRA (`r=16, lora_alpha=16, bf16=True, batch_size=1, grad_accum=8, max_seq_length=4096`) kèm `train_on_responses_only` để chỉ tính loss trên phần code assistant. Đo tốc độ mỗi step để ước tính chính xác CU tiêu thụ.
- **Bước 3.3 — Train chính & Checkpoint Drive**: Chạy full dataset (`num_train_epochs=2`), `save_steps=50`, `save_total_limit=3` lưu trực tiếp vào Drive; dùng `resume_from_checkpoint=True` nếu Colab ngắt phiên.
- **Bước 3.4 — Đánh giá đối chứng**: Chạy đúng bộ 631 câu Val bằng adapter vừa train; chỉ giữ adapter nếu điểm chuẩn hóa trên Val vượt Baseline.
- **Mốc hoàn thành Tuần 3**: Có bảng so sánh Baseline vs SFT trên 631 câu Val.

### Tuần 4: Voting, Hiệu chỉnh Abstain, Suy luận Public Test & Đóng gói (70–90 CU)
- **Bước 4.1 — Canonical Voting & Calibration (`notebooks/03_voting_and_public_test_colab.ipynb`)**:
  - Sinh `n=5` ứng viên (`temperature=0.6`) trên 631 câu Val (dùng vLLM + LoRA + prefix caching).
  - Quét ngưỡng đồng thuận `min_agreement ∈ {2, 3, 4, 5}` trên Val để tối ưu điểm phạt (+1 / 0 / −1).
- **Bước 4.2 — Suy luận `public_test` (14 business, 1.000 câu)**:
  - Đọc đúng `data/public_test/rulebook.md` (bản có thêm 3 ngành mới và luật trả hàng sau kỳ).
  - Lưu kết quả từng business vào Drive để resume an toàn.
  - Chạy `scripts/validate_submission.py` xác nhận 100% dòng hợp lệ theo §9, tạo `submission_public_test.jsonl`.
- **Bước 4.3 — Đóng gói & Tuân thủ Thể lệ**:
  - Cập nhật `README.md`, `requirements-colab.lock.txt`, và `THIRD_PARTY_NOTICES` (theo Mục 4.5).
  - Rà soát tuyệt đối không đưa `data/`, PII, hay file thi lên GitHub; ghi nguồn `challenge.zalo.ai` (Mục 4.1); sẵn sàng xóa Personal Data khi hoàn tất (Mục 4.1 & 4.3).

---

## 3. Phân bổ ngân sách Colab Pro (450 CU) & Quản trị rủi ro

| Giai đoạn | Phần cứng khuyến nghị | Ngân sách dự kiến | Mẹo tiết kiệm CU |
|---|---|---|---|
| Tuần 1 (Code, Profiler, Tests) | CPU Local / Colab CPU | 0–10 CU | Làm toàn bộ ở máy local, không bật GPU. |
| Tuần 2 (Baseline 60 smoke + 631 Val) | L4 24GB (~1.5–2 CU/h) | 60–80 CU | Dùng vLLM `enable_prefix_caching=True` + gom theo `business_id`. |
| Tuần 3 (RFT 24 shop + QLoRA SFT) | L4 24GB (hoặc A100 40GB cho train chính) | 180–220 CU | Dùng `train_on_responses_only`, smoke 200 mẫu đo thời gian/step trước khi train full; ngắt runtime ngay khi xong. |
| Tuần 4 (Voting Val + 1.000 Public Test) | L4 24GB | 70–90 CU | Re-use kết quả 631 câu Val, lưu checkpoint theo từng `business_id`. |
| **Dự phòng** | L4 / A100 | **60–100 CU** | Dùng khi cần chạy lại 1 lượt RFT/SFT hoặc thử model fallback. |
| **Tổng cộng** | | **450 CU** | |
