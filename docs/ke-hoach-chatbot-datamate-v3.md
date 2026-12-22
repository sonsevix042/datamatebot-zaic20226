# Kế hoạch v3 (Hướng A — Fuho-aligned): DataMate Engine & Chatbot Phân tích Dữ liệu Doanh nghiệp trên Google Colab Pro (450 CU)

> **Trạng thái:** Kế hoạch hiệu lực hiện tại (cập nhật 22/12/2026), thay thế [ke-hoach-chatbot-datamate-v2.md](ke-hoach-chatbot-datamate-v2.md).
>
> **Định hướng cốt lõi (Hướng A — Thuần Fuho):** Tham khảo giải pháp Giải Nhất ZAIC’26 DataMate của Fuho ([zaic26-datamate-summary.md](../zaic26-datamate-summary.md)), **giữ nguyên base model `Qwen/Qwen3.5-9B` (không fine-tune trọng số gốc / không chạy RFT + QLoRA SFT)**. Toàn bộ nỗ lực kỹ thuật và ngân sách GPU tập trung vào:
> 1. **Tiền xử lý bảo toàn dữ liệu (Lossless Parquet + `catalog.md`)** và **Behavioral Label Alignment**.
> 2. **Persistent Python/DuckDB Kernel** (giữ nguyên trạng thái biến, `20.000` ký tự output, auto-quoting SQL tiếng Việt).
> 3. **Multi-turn Tool-Calling Agent Loop** (Thinking Mode có trần token + cache-safe compaction).
> 4. **Coverage-first Anytime Voting + Abstain Calibration** để tối ưu trực tiếp thang điểm phạt nặng `+1 / 0 / −1`.
> 5. **Vòng lặp Unsupervised Disagreement Audit → Sửa bẫy dữ liệu tổng quát** (không hardcode theo shop, ID câu hay đáp án).
> 6. **Sản phẩm Chatbot Streamlit** nối trực tiếp với `harness/` và vận hành 0 CU sau cuộc thi qua Ollama/API trên dữ liệu sạch (`demo_data/`).

---

## 1. Vì sao chuyển từ v2 (RFT + QLoRA SFT) sang v3 (Hướng A — Fuho-aligned)?

| Khía cạnh | Kế hoạch v2 (cũ) | Kế hoạch v3 (Hướng A — hiện tại) |
|---|---|---|
| **Base Model & Thinking** | `Qwen/Qwen3-8B`, tắt Thinking Mode (`enable_thinking=False`), single-shot + `max_repair=2`. | **`Qwen/Qwen3.5-9B`** nguyên bản, bật Thinking Mode (`enable_thinking=True`) có trần `max_output_tokens_per_turn=6144` + auto-resume. |
| **Fine-tuning (RFT/SFT)** | Tốn 130–180 CU chạy `02_rft_generate_colab.ipynb` + `03_qlora_sft_and_export.ipynb`, dễ làm giảm chất lượng suy luận/tool-calling và gây Catastrophic Forgetting. | **Bỏ qua SFT model gốc.** Giữ nguyên base model mạnh nhất; không có rủi ro Catastrophic Forgetting ở Tầng trả lời Chatbot. |
| **Xử lý dữ liệu bẩn** | Đọc raw Excel/CSV/SQLite lúc suy luận + `schema_profiler.py`. | **Lossless Parquet Preprocessing (`preprocess.py`)** chạy 1 lần ở local (0 CU) + `catalog.md` + cảnh báo dòng trùng/liên bảng/grain + **Behavioral Alignment (`align.py`)**. |
| **Môi trường thực thi** | Chạy subprocess mới mỗi lượt (`core/runner.py`). | **Persistent Kernel (`harness/kernel.py`)** luân phiên **Pandas** và **DuckDB SQL**, giữ biến xuyên lượt, `20.000` ký tự output, kiểm chứng `submit_answer` chuẩn §9. |
| **Cơ chế bỏ phiếu** | Sinh cố định `n=5` mẫu song song. | **Coverage-first Anytime Voting (`voting_scheduler.py`)**: phủ đều mọi câu trước, dừng sớm khi dẫn đầu `≥ 2` phiếu và cách biệt `≥ 2`, ghi đè `submission.jsonl` liên tục, resume checkpoint. |
| **Cách tăng điểm PA** | Fine-tune model từ trajectory đúng. | **Disagreement Audit** (soi câu bất đồng để sửa bẫy dữ liệu tổng quát) + **Abstain Calibration** + nâng `max_votes` (`6 → 8`) để giảm `wrong_rate` (`−1` điểm/câu). |

> **Lưu ý về tài sản legacy v2:** Thư mục `src/datamate/core/` cùng 2 notebook `notebooks/02_rft_generate_colab.ipynb` và `notebooks/03_qlora_sft_and_export.ipynb` được giữ lại ở trạng thái **lưu trữ (legacy)** để bảo toàn khả năng tương thích ngược và bộ test hiện có, **không sử dụng trong luồng Hướng A**.

---

## 2. Kiến trúc hệ thống v3 (Fuho-aligned)

```mermaid
flowchart TD
    RAW["Dữ liệu cửa hàng (CSV / XLSX / SQLite + README.md)"] --> PREP["Lossless Preprocessing (harness/preprocess.py, 0 CU)"]
    PREP --> PQ["Parquet sạch + *_excluded.parquet + catalog.md"]
    PQ --> ALIGN["Behavioral Label Alignment (harness/align.py -> aligned_catalog.md)"]

    ALIGN --> SCHED["Coverage-first Anytime Voting Scheduler (harness/voting_scheduler.py)"]
    Q["Câu hỏi + as_of_date + rulebook.md"] --> SCHED

    SCHED -->|"Wave chẵn: Pandas | Wave lẻ: DuckDB"| LOOP["Multi-turn Agent Loop (harness/agent_loop.py, max_turns=16)"]
    LOOP <-->|"Tool: python / submit_answer"| KERN["Persistent Kernel (harness/kernel.py: 20k chars, SQL auto-quote, §9 guard)"]
    LOOP <-->|"OpenAI-compatible vLLM (FP8 L4 / BF16 A100 + Prefix Cache)"| LLM["Qwen/Qwen3.5-9B (Base, Thinking ON)"]

    LOOP --> STORE["RunStore (attempts.jsonl + atomic submission.jsonl + Drive sync)"]
    STORE -->|"Offline 0 CU"| AUDIT["Disagreement Audit & Offline Eval (audit_disagreements.py, metrics.py)"]
    STORE -->|"Chatbot Mode"| UI["Streamlit Web App (app/main.py + demo_data/ + Ollama/vLLM/API)"]
```

---

## 3. Hiện trạng & Mốc kết quả đã ghi nhận (tính đến 22/12/2026)

| Mốc chạy | Cấu hình | Số câu | Đúng | Bỏ trống | Sai | Accuracy | PA Score |
|---|---|---:|---:|---:|---:|---:|---:|
| `smoke_qwen35_9b_v1` (trước vá v1) | L4 FP8, `max_votes=4` | 60 | 32 | 17 | 11 | 53.33% | **+0.3500** |
| `val_full_qwen35_9b_v1` (sau vá v1) | A100 BF16, `max_votes=6` | 631 | 457 | 46 | 128 | 72.42% | **+0.5214** |
| `public_test_qwen35_9b_v1` (trước vá public) | A100 BF16, `max_votes=6` | 1.000 | 398 | 112 | 490 | 39.80% | **−0.0920** |

- **Vòng vá local ngày 22/12/2026 (0 CU):** Đã điều tra 6 shop sai nhiều nhất trên public (`dev_003`, `dev_004`, `dev_007`, `dev_008`, `dev_013`, `dev_014` chiếm 340/490 câu sai), sửa tổng quát các lỗi khóa đơn/trùng lặp, tiếp nối/dòng tổng, đối chiếu nhãn trạng thái/ghi chú, doanh thu/công nợ và bỏ phiếu bảng.
- **Mốc kiểm thử local hiện tại:** **52/52 tests pass** (`pytest`), tiền xử lý lại toàn bộ 30 shop `train` + 14 shop `public_test` + 2 shop `demo` (`failures=0, warn_businesses=0`), đã đóng gói sẵn 2 bundle Colab đã kiểm chứng SHA-256 (`artifacts/colab_bundle/datamate_code.tar.gz` và `datamate_parquet_data.tar.gz`).
- **Chưa thực hiện:** Chưa upload bundle mới lên Drive và chưa chạy mô hình đo lại PA sau vá (chờ chủ dự án duyệt phạm vi & GPU).

---

## 4. Lộ trình thực thi 4 giai đoạn (Hướng A)

### Giai đoạn 1: Nền tảng Lossless Harness & Kiểm thử Local (`0 CU`) — *Đã hoàn thành*
- Hoàn thiện toàn bộ `src/datamate/harness/` (`preprocess.py`, `align.py`, `kernel.py`, `agent_loop.py`, `voting_scheduler.py`, `dates.py`, `prompts.py`, `llm_client.py`).
- Chia tập cố định theo `business_id` (`scripts/make_splits.py`): **24 shop Train (2.369 câu)** / **6 shop Val (631 câu)** / **`val_smoke` (60 câu)**.
- Chạy `scripts/preprocess_all.py --split all`, xác minh toàn bộ unit/integration tests (`pytest tests/ -q`), đóng gói bundle bằng `scripts/pack_for_colab.py --with-parquet`.

### Giai đoạn 2: Kiểm chứng Bản vá 22/12 trên Colab GPU (`~25–55 CU`, chỉ chạy khi chủ dự án duyệt)
1. **Upload & giải nén sạch:** Đưa 2 gói đã kiểm chứng SHA-256 lên `MyDrive/datamate-bot/`, giải nén vào `/content/work` sạch, dùng `run_id` mới (không dùng lại cache phiếu/nhãn v1).
2. **Smoke kiểm tra không hồi quy (`val_smoke`, 60 câu, L4 FP8, `max_votes=4`):**
   - Đối chiếu với mốc cũ `+0.3500`; kiểm tra lỗi kernel, lỗi format §9, tỷ lệ abstain và chất lượng `aligned_catalog.md`.
3. **Public thu nhỏ (tùy chọn khi được duyệt, ~100–120 câu):**
   - Lọc theo danh sách ID gồm 6 shop lỗi nhiều + nhóm đối chứng (`dev_001`, `dev_002`, `dev_005`, `dev_006`, `dev_009`, `dev_012`), so trực tiếp v1 vs v2 trên cùng tập ID trước khi chạy full.
4. **Đánh giá Full (`val` 631 câu & `public_test` 1.000 câu, A100 BF16, `max_votes=6`):**
   - Lưu đầy đủ `attempts.jsonl`, `submission.jsonl`, `report.json` và `aligned_catalog.md` về Drive rồi dừng GPU ngay.
   - Chấm offline bằng `evaluate_predictions` trong `src/datamate/benchmark/metrics.py`, báo cáo PA / đúng / sai / bỏ trống theo từng shop và từng kiểu đáp án.

### Giai đoạn 3: Tối ưu Thuần Fuho không Fine-tune (`~40–90 CU`)
> Thực hiện sau khi có đủ kết quả & trace của Giai đoạn 2 (theo từng quyết định của chủ dự án):
1. **Vòng lặp Unsupervised Disagreement Audit:**
   - Chạy `scripts/audit_disagreements.py` trên `attempts.jsonl` để phát hiện các mẫu bất đồng mới giữa các lần thử (Pandas vs DuckDB).
   - Sửa các bẫy cấu trúc tổng quát ở `preprocess.py` / `align.py` / `kernel.py` / `prompts.py`, thêm ca hồi quy vào `tests/`, rồi kiểm chứng lại bằng `pytest`.
2. **Abstain Calibration & Tăng độ sâu bỏ phiếu (`max_votes: 6 → 8`):**
   - Vì mỗi câu sai bị trừ `−1` trong khi bỏ trống là `0`, tinh chỉnh điều kiện chấp nhận phiếu (VD yêu cầu `lead_margin`, ngưỡng đồng thuận giữa Pandas & DuckDB, hoặc nâng `max_votes=8` cho các câu khó trong quỹ thời gian) để kéo `wrong_rate` xuống dưới `10%`.
3. **Tối ưu Serving & Độ ổn định:**
   - Giữ `enable_prefix_caching=True`, sắp xếp câu hỏi theo `business_id` ở các wave đầu, ưu tiên `l4_fp8` cho các vòng thử nghiệm nhanh và `a100_bf16` cho các lần chạy chốt.
   - Đánh giá thêm tính ổn định lặp lại (chênh lệch PA giữa các lần chạy).

### Giai đoạn 4: Hoàn thiện Chatbot Sản phẩm, Demo sạch & Portfolio (`~15–30 CU` + Local)
1. **Nâng cấp `app/main.py` (Streamlit) dùng chung `harness/`:**
   - Upload file `.csv`, `.xlsx`, `.sqlite` tự do → tự chạy `preprocess_business()` tạo Parquet + `catalog.md` → giải bằng `PersistentKernel` + `Qwen/Qwen3.5-9B`.
   - Hỗ trợ multi-turn (`conversation.py`), hiển thị code & kết quả minh bạch, tự vẽ biểu đồ Plotly (`chart_helper.py`), chế độ **Nhanh (`n=1`) / Kiểm chứng kỹ (`n=3`)**.
   - Vận hành 0 CU hậu 450 CU qua **Local Ollama** (chạy trực tiếp base model `Qwen3.5-9B` hoặc `Qwen3-8B` Q4/Q5, không cần train & export LoRA riêng) hoặc API fallback cho dữ liệu upload/demo (vẫn khóa cứng không gửi `data/` ra API ngoài).
2. **Đóng gói & Portfolio:**
   - Hoàn thiện `app/sandbox.Dockerfile` (`--network=none --read-only`), giữ `demo_data/` sạch 100% (0% PII, 0% dữ liệu cuộc thi).
   - Cập nhật bảng tiến triển Ablation (`smoke v1` → `val v1` → `val/public v2` → `v2 + Calibration/8-vote`) vào [README.md](../README.md) và kiểm tra tuân thủ [compliance_checklist.md](compliance_checklist.md).

---

## 5. Phân bổ ngân sách Google Colab Pro (450 CU — Hướng A)

| Giai đoạn | Phần cứng chính | Dự toán CU | Ghi chú |
|---|---|---:|---|
| **GĐ 1:** Harness, Preprocess, Audit & Tests Local | Local CPU | **0 CU** | Toàn bộ phát triển, tiền xử lý và 52 tests chạy local. |
| **GĐ 2:** Đánh giá v1 + Kiểm chứng bản vá v2 (`smoke`, `val`, `public`) | L4 FP8 / A100 BF16 | **80–130 CU** | L4 (~5 CU/h) cho smoke/thử nhỏ; A100 (~11–13 CU/h) cho full run. |
| **GĐ 3:** Audit vòng tiếp theo + Abstain Calibration + `max_votes=8` | L4 FP8 / A100 BF16 | **60–100 CU** | Không tốn 180 CU cho RFT/SFT; chỉ chạy GPU sau khi test local pass. |
| **GĐ 4:** Test Chatbot vLLM + Demo | Local + L4 FP8 | **15–30 CU** | Dev UI local bằng Mock/Ollama; chỉ bật L4 khi kiểm thử tích hợp/quay demo. |
| **Quỹ dự phòng** | L4 / A100 | **190–295 CU** | Dư dả để chạy thêm vòng đối chứng hoặc thử model mở ≤15B khác. |
| **Tổng cộng** | | **≤ 450 CU** | Kế hoạch chính dùng ~155–260 CU (an toàn cao). |

---

## 6. Quy tắc kỷ luật & An toàn dữ liệu

1. **Không rẽ nhánh theo dữ liệu thi:** Mọi bản sửa chỉ dựa trên cấu trúc dữ liệu, `README.md` của cửa hàng và `rulebook.md`; không hardcode shop, ID câu, tên sản phẩm hay đáp án.
2. **Cách ly tuyệt đối đáp án đối chiếu:** Không đưa file đáp án vào prompt, mã giải, gói Colab hay dịch vụ ngoài; chỉ dùng để chấm offline sau khi đã lưu dự đoán.
3. **Không sửa bug trên GPU:** Mọi sửa đổi trong `src/datamate/` phải pass `.venv\Scripts\python.exe -X utf8 -m pytest tests/ -q` ở local trước khi đóng gói upload.
4. **Dừng GPU ngay khi xong:** Luôn kiểm tra artifact đã lưu về Drive/local rồi giải phóng runtime Colab để tránh cháy CU.
5. **Tuân thủ thể lệ ZAIC’26:** Không push `data/`, `ans/`, hay dữ liệu có PII lên GitHub; ghi nguồn benchmark `challenge.zalo.ai`.
