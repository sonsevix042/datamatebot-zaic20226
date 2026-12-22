# DataMate Engine & Analyst Chatbot — Phân tích Dữ liệu Doanh nghiệp Tiếng Việt (v3 · Fuho-aligned)

Hệ thống kết hợp **DataMate Harness (chuẩn Zalo AI Challenge 2026 theo hướng Fuho — Hướng A)** và **Ứng dụng Web Chatbot tương tác (Streamlit)** theo kiến trúc **Code-as-Action**: tiền xử lý bảo toàn dữ liệu sang Parquet, để base model **`Qwen/Qwen3.5-9B`** (nguyên bản, **không fine-tune trọng số gốc**, bật Thinking Mode có trần token) tự viết và chạy mã Python/Pandas/DuckDB trong persistent sandbox kernel, sau đó bỏ phiếu nối tiếp (**Anytime Voting**) để tối ưu thang điểm phạt nặng `+1 / 0 / −1`.

> **Nguồn dữ liệu & Tuân thủ:** Bộ dữ liệu benchmark DataMate thuộc Zalo AI Challenge 2026 ([challenge.zalo.ai](https://challenge.zalo.ai)), chỉ dùng phi thương mại/học thuật theo [Thể lệ](zalo-ai-challenge-regulations-en.pdf) và [Checklist tuân thủ](docs/compliance_checklist.md). Tuyệt đối không đưa `data/`, `ans/` hay dữ liệu cá nhân lên GitHub hoặc gửi qua API bên thứ ba (`assert_safe_for_external_api` tự động chặn). Dự án kèm sẵn bộ `demo_data/` giả lập sạch 100% (0% PII) để chạy thử ngay.

Xem lộ trình và thiết kế chi tiết tại **[docs/ke-hoach-chatbot-datamate-v3.md](docs/ke-hoach-chatbot-datamate-v3.md)** *(bản lưu trữ lịch sử: [v2](docs/ke-hoach-chatbot-datamate-v2.md))*.

## Kiến trúc nổi bật (v3 — Hướng A)
- **Không fine-tune model gốc (`Qwen/Qwen3.5-9B` Base + Thinking Mode):** Tập trung 100% vào harness, tiền xử lý dữ liệu và chiến lược bỏ phiếu theo tinh thần giải pháp Giải Nhất Fuho ([zaic26-datamate-summary.md](zaic26-datamate-summary.md)) — vừa tối ưu điểm PA, tiết kiệm CU, vừa tránh hoàn toàn rủi ro Catastrophic Forgetting cho Chatbot.
- **Lossless Parquet Preprocessing & `catalog.md` (`src/datamate/harness/preprocess.py`):** Chạy 0 CU tại local. Giữ nguyên dữ liệu gốc, tách dòng tổng/tiêu đề lặp/ghi chú cuối trang sang `*__excluded.parquet`, bổ sung cột sạch song song (`<col>__number`, `<col>__unit`, `<col>__filled`, `<col>__base`, `__continuation_line`, `__repeat_of_earlier_row`), tự động cảnh báo độ chi tiết bảng (grain) và đối chiếu liên bảng doanh thu vs công nợ.
- **Behavioral Label Alignment (`src/datamate/harness/align.py`):** Đối chiếu nhãn trạng thái/thanh toán/ghi chú thực tế của từng cửa hàng với `rulebook.md` một lần duy nhất và lưu vào `aligned_catalog.md`.
- **Persistent Python / DuckDB Kernel (`src/datamate/harness/kernel.py`):** Giữ nguyên trạng thái biến xuyên các lượt gọi, trả tối đa `20.000` ký tự output, tự động bọc ngoặc kép `"..."` cho cột tiếng Việt/backtick trong DuckDB SQL, kiểm chứng format §9 qua `submit_answer`.
- **Multi-turn Agent Loop & Coverage-first Anytime Voting (`agent_loop.py`, `voting_scheduler.py`):** Đếm token chính xác (`TokenCounter`), nén ngữ cảnh an toàn cho prefix cache (`tool_choice="none"`), luân phiên Pandas/DuckDB giữa các wave, dừng sớm khi dẫn đầu `≥ 2` phiếu và cách biệt `≥ 2`, ghi đè `submission.jsonl` nguyên tử và hỗ trợ resume checkpoint.
- **Unsupervised Disagreement Audit (`scripts/audit_disagreements.py`):** Soi các câu có nhiều đáp án bất đồng giữa các lần thử để phát hiện và sửa tổng quát bẫy dữ liệu mà không cần nhìn đáp án.
- **Ứng dụng Web Chatbot (`app/main.py`):** Giao diện Streamlit hỗ trợ upload file `.csv`/`.xlsx`/`.sqlite`, hội thoại nhiều lượt, bảng & biểu đồ Plotly, chạy local 0 CU qua Mock Demo / Local Ollama / API fallback (cho dữ liệu upload/demo).

## Cấu trúc thư mục

```text
.
├── app/
│   ├── main.py                      # Giao diện Chatbot Streamlit (upload đa file, bảng, Plotly, xem code)
│   └── sandbox.Dockerfile           # Container cô lập không mạng (--network=none) cho bản deploy
├── configs/default.yaml             # Cấu hình chung (Qwen/Qwen3.5-9B, profile l4_fp8 & a100_bf16, harness)
├── demo_data/                       # Dữ liệu giả lập sạch 0% PII (được phép push GitHub)
├── docs/
│   ├── ke-hoach-chatbot-datamate-v3.md  # Kế hoạch hiệu lực (Hướng A — Fuho-aligned)
│   ├── ke-hoach-chatbot-datamate-v2.md  # Lưu trữ lịch sử (v2 RFT/QLoRA SFT)
│   └── compliance_checklist.md
├── notebooks/
│   ├── 01_vllm_eval_colab.ipynb     # Notebook tham chiếu chạy vLLM Eval trên Colab
│   ├── 02_rft_generate_colab.ipynb  # [Legacy v2 — không dùng trong Hướng A]
│   └── 03_qlora_sft_and_export.ipynb# [Legacy v2 — không dùng trong Hướng A]
├── scripts/
│   ├── preprocess_all.py            # Tiền xử lý bảo toàn dữ liệu -> Parquet + catalog.md (0 CU)
│   ├── colab_serve.py               # Khởi chạy vLLM server trên Colab (l4_fp8 / a100_bf16)
│   ├── colab_eval.py                # Chạy Align -> Anytime Voting -> Metrics -> Drive sync
│   ├── audit_disagreements.py       # Unsupervised Disagreement Audit từ attempts.jsonl
│   ├── pack_for_colab.py            # Đóng gói datamate_code.tar.gz & datamate_parquet_data.tar.gz
│   ├── local_colab_ops.py           # Tiện ích đồng bộ / vận hành Colab từ máy local
│   ├── check_data_hygiene.py        # Kiểm tra 30 shop train / 14 shop public_test, mojibake, PII
│   ├── make_splits.py               # 24 Train / 6 Val (631 câu) + 60 val_smoke cân bằng
│   ├── generate_demo_data.py        # Tạo demo_data/cafe_saigon_demo & minimart_hanoi_demo
│   └── validate_submission.py       # Kiểm tra 100% chuẩn Rulebook §9
├── src/datamate/
│   ├── harness/                     # Lõi v3 Fuho-style: preprocess, align, kernel, agent_loop, voting_scheduler, dates, prompts, llm_client
│   ├── benchmark/                   # metrics (§9), error_analysis, rft_filter (legacy)
│   ├── chatbot/                     # conversation (multi-turn), chart_helper (Plotly)
│   └── core/                        # hygiene, vn_utils, rulebook, runner, legacy v2 modules
└── tests/                           # Bộ test hồi quy & tích hợp (pytest)
```

## Hướng dẫn chạy nhanh

### 1. Chạy kiểm thử, tiền xử lý & đóng gói tại Local (`0 CU`, Windows PowerShell)
Luôn đặt `PYTHONPATH="src;."`, `PYTHONIOENCODING="utf-8"` và dùng `.venv\Scripts\python.exe -X utf8`:

```powershell
$env:PYTHONPATH = "src;."
$env:PYTHONIOENCODING = "utf-8"

# Chạy toàn bộ test suite
.venv\Scripts\python.exe -X utf8 -m pytest tests/ -q

# Tiền xử lý bảo toàn dữ liệu sang Parquet + catalog.md
.venv\Scripts\python.exe -X utf8 scripts/preprocess_all.py --split all

# Đóng gói bundle cho Colab (mã nguồn + Parquet/catalog)
.venv\Scripts\python.exe -X utf8 scripts/pack_for_colab.py --with-parquet
```

### 2. Chạy Chatbot Web UI tại Local (`Streamlit`)
```powershell
$env:PYTHONPATH = "src;."
$env:PYTHONIOENCODING = "utf-8"
.venv\Scripts\python.exe -m streamlit run app/main.py
```
- Chọn **Mock Demo** để trải nghiệm ngay với `demo_data/`, hoặc chuyển sang **Local Ollama** / **Colab vLLM Endpoint** / **API Fallback** (chỉ cho dữ liệu upload/demo).

### 3. Đánh giá trên Google Colab Pro (`L4 FP8` hoặc `A100 BF16`)
Upload `artifacts/colab_bundle/datamate_code.tar.gz` và `datamate_parquet_data.tar.gz` lên `MyDrive/datamate-bot/`, giải nén vào `/content/work` sạch, sau đó chạy trong terminal Colab:

```bash
export PYTHONPATH=src:.

# 1. Khởi chạy vLLM server (l4_fp8 cho smoke/thử nhỏ; a100_bf16 cho full eval)
python3 scripts/colab_serve.py --profile l4_fp8

# 2. Chạy đánh giá (ví dụ smoke 60 câu val, 4 phiếu)
python3 scripts/colab_eval.py --split val_smoke --profile l4_fp8 --max-votes 4 --run-id smoke_qwen35_9b_v2

# Hoặc chạy full val (631 câu) / public_test (1.000 câu) trên A100 BF16:
# python3 scripts/colab_eval.py --split val --profile a100_bf16 --max-votes 6 --run-id val_full_qwen35_9b_v2
# python3 scripts/colab_eval.py --split public_test --profile a100_bf16 --max-votes 6 --run-id public_test_qwen35_9b_v2
```

- Sau khi có `attempts.jsonl`, chạy kiểm toán bất đồng (0 CU) bằng:
  `python3 scripts/audit_disagreements.py --attempts runs/<run_id>/attempts.jsonl`
- Kiểm tra file nộp chuẩn §9 bằng `scripts/validate_submission.py`.
