# Kế hoạch v2: Chatbot Phân tích Dữ liệu Doanh nghiệp (DataMate Engine) cho Project Cá nhân trên Google Colab Pro (450 CU)

> [!NOTE]
> **Tài liệu lưu trữ (Legacy v2):** Từ 22/12/2026, dự án đã chuyển sang **[Kế hoạch v3 (Hướng A — Fuho-aligned)](ke-hoach-chatbot-datamate-v3.md)** — giữ nguyên base model `Qwen/Qwen3.5-9B` (không chạy RFT + QLoRA SFT) và tập trung vào Lossless Parquet Preprocessing, Behavioral Alignment, Persistent Pandas/DuckDB Kernel, Anytime Voting và Disagreement Audit. Tài liệu v2 này chỉ giữ lại để tham khảo lịch sử.

> **Phạm vi & mục tiêu:** Tài liệu này tổng hợp và tái cấu trúc toàn bộ kế hoạch xây dựng chatbot phân tích dữ liệu doanh nghiệp tiếng Việt, kết hợp **nền tảng kỹ thuật dữ liệu & ML chuẩn benchmark (DataMate)** với **sản phẩm Chatbot tương tác hoàn chỉnh** cho project cá nhân/portfolio, đồng thời tối ưu chặt chẽ theo **tỷ giá thực tế của Google Colab Pro (450 Compute Units)**.
>
> **Ghi chú chốt thiết kế triển khai trong repo:**
> - **Cấu trúc package:** Giữ `src/datamate/` làm root package với 3 subpackage `core/`, `benchmark/`, `chatbot/` (+ shim tương thích ở `src/datamate/`) và `app/` cho Web UI & Docker sandbox.
> - **Giao diện Web:** Dùng **Streamlit** (`app/main.py`).
> - **Base Model & Public Test:** Mặc định **`Qwen/Qwen3-8B`** (quantization `FP8`, so sánh với `Qwen2.5-Coder-7B-Instruct` và `unsloth/Qwen3.5-9B`) và vẫn giữ tùy chọn chạy `public_test` + `scripts/validate_submission.py`.
> - **An toàn dữ liệu & kỹ thuật:** Schema Card không cắt danh sách bảng/cột và tự loại PII khỏi Top-15 unique values; sandbox dùng whitelist env theo HĐH; `assert len(df) > 0` chỉ kiểm tra lúc đọc bảng gốc; Ollama tách 2 model (Coder GGUF + Chat GGUF); API bên thứ ba bị khóa cứng với `data/`.

---

## 1. Định vị dự án: Kiến trúc mục tiêu kép

Thay vì xây một pipeline chạy batch offline chỉ để xuất file `submission.jsonl`, hệ thống được thiết kế theo **2 lớp tách bạch**:

1. **Lớp Benchmark & Fine-tuning (DataMate Engine):** Sử dụng bộ dữ liệu DataMate (đa file CSV/XLSX/SQLite, dữ liệu bẩn tiếng Việt, nhiều ngành nghề) làm tập huấn luyện RFT và thước đo khoa học để có **bảng Ablation Study** rõ ràng cho portfolio (Base vs Prompt/Repair vs QLoRA SFT vs Voting), tuân thủ tuyệt đối quy định không công khai dữ liệu gốc/PII.
2. **Lớp Sản phẩm Chatbot (Personal Project & Live Demo):** Một ứng dụng web chatbot thực thụ cho phép người dùng upload file dữ liệu bất kỳ (không cần `README.md` hay `rulebook.md`), hỏi đáp nhiều lượt (multi-turn), xem code Python đã thực thi, xem bảng/biểu đồ tự động, và **vẫn chạy được miễn phí sau khi hết 450 CU** (GGUF trên Ollama hoặc fallback API).

---

## 2. Kiến trúc hệ thống đề xuất

```mermaid
flowchart TD
    U["Người dùng / Chủ shop"] --> UI["Chatbot Web UI (Chainlit / Streamlit)"]
    UI --> MODE{"Chế độ chạy"}
    MODE -->|Benchmark Mode| BM["DataMate Split + rulebook.md + README + calendar.csv"]
    MODE -->|Chatbot Mode| CM["File Upload tự do (CSV/XLSX/SQLite) + Conversation Manager"]

    BM --> HYG["Data Hygiene (Lọc mojibake trùng MD5, Read-Only)"]
    CM --> HYG

    HYG --> PROF["Enhanced Schema Profiler (Schema + Mẫu dòng + Top-15 Unique Values)"]
    PROF --> PROMPT["Prompt Composer (Prefix-Cache Layout: Luật chung -> Shop/Schema -> Câu hỏi)"]

    PROMPT --> GEN["Tầng 1: Code Generator (vLLM + Analyst LoRA ON, Thinking tắt/khóa)"]
    GEN --> SBX["Hardened Sandbox Runner (Whitelist Env, Read-Only, Timeout, vn_utils.py)"]

    SBX -->|Lỗi traceback / Assert fail| REP{"Self-Repair (max_repair = 2)"}
    REP -->|Còn lượt sửa| GEN
    REP -->|Hết lượt sửa| VOTE["Adaptive Voting (n=1 mặc định; n=3 khi lỗi/kiểm chứng; n=5 khi benchmark)"]

    SBX -->|Thực thi thành công| VOTE
    VOTE -->|Benchmark Mode| EVAL["Local Evaluator chuẩn §9 (Metrics +1 / 0 / -1)"]
    VOTE -->|Chatbot Mode| SYNTH["Tầng 2: Response Synthesizer (vLLM Base Model — LoRA OFF, 0 MB VRAM thêm)"]
    SYNTH --> OUT["Trả lời tiếng Việt tự nhiên + Code minh bạch + Bảng / Biểu đồ Plotly"]
    OUT --> UI
```

### Nguyên tắc kiến trúc quan trọng nhất: **vLLM LoRA Hot-Swapping**
- **Vấn đề:** Nếu fine-tune model chỉ để xuất code và đáp án ngắn gọn theo chuẩn §9 (`12.4`, `abstain`, `unanswerable`), model sẽ bị **Catastrophic Forgetting** (cộc lốc, mất khả năng giao tiếp tự nhiên như chatbot).
- **Giải pháp:** Trên cùng một instance `vLLM` đang nạp sẵn Base Model trong VRAM:
  - **Bước sinh code phân tích:** Gắn `lora_request=analyst_lora` (đã fine-tune RFT) để tối đa hóa độ chính xác logic Pandas/SQLite.
  - **Bước trả lời người dùng:** Đặt `lora_request=None` (dùng Base Model gốc) nhận câu hỏi + code + kết quả sandbox để diễn giải tự nhiên bằng tiếng Việt, giải thích cách tính và gợi ý câu hỏi tiếp theo. **Chi phí VRAM phát sinh: 0 MB.**

---

## 3. Tổng hợp 10 điểm sửa đổi trọng tâm so với kế hoạch cũ

| # | Hạng mục | Kế hoạch cũ | Thiết kế mới trong Kế hoạch v2 |
|---|---|---|---|
| **1** | **Đầu ra sản phẩm** | Dừng ở `submission_public_test.jsonl` (batch offline). | Đủ cả **Benchmark Report (Ablation Study)** lẫn **Chatbot Web App** (multi-turn, upload file bất kỳ, biểu đồ, xem code). |
| **2** | **Ước tính CU của GPU L4** | Tính sai `L4 ~1.5–2 CU/h` (thấp hơn thực tế 2,5–3 lần). | Tính đúng tỷ giá thực tế: **L4 24GB ≈ 4.8–5.4 CU/h** (T4 ≈ 2 CU/h, A100 ≈ 11–13+ CU/h). 450 CU ≈ **80–90 giờ L4**. |
| **3** | **Tránh cháy CU do debug & xung đột gói** | Cài chung `unsloth` + `vllm` trên cùng notebook GPU; dễ lỗi dependency & đốt CU khi sửa bug. | Test **100% logic ở local bằng Mock LLM** trước; **tách riêng 2 notebook** (`vllm` riêng, `unsloth` riêng) + cài bằng `uv pip install`. |
| **4** | **VRAM L4 24GB & Thinking Mode** | Chạy `9B bf16` trên L4 (~18GB) gây nghẽn KV cache; chưa kiểm soát `<think>` của Qwen3/3.5. | Inference dùng **7B–8B hoặc 9B bản FP8/AWQ** (~9–10GB VRAM, thừa KV cache cho prefix caching). **Khóa/tắt Thinking Mode** đồng nhất xuyên suốt Baseline → RFT → SFT → Inference. |
| **5** | **Lệch `max_seq_length` Train vs Infer** | Train `4096`, Infer `8192` → bước lọc RFT vứt bỏ đúng các shop nhiều bảng & mẫu repair dài. | Nén prompt gọn + bật `use_gradient_checkpointing="unsloth"` để train ở **`max_seq_length=6144`** (QLoRA 4-bit, `batch_size=1` vẫn vừa L4 24GB). |
| **6** | **Thứ tự ghép Prompt & Rulebook Router** | Chưa cố định thứ tự ghép prompt cho prefix caching; cắt `rulebook.md` quá tay dễ sót luật giao thoa. | Cố định thứ tự `[Luật chung] → [Luật ngành + README + Schema] → [Câu hỏi]` để tối đa hóa cache hit; **giữ nguyên phần luật chung**, chỉ lọc mục ngành khác. |
| **7** | **Silent Bugs & RFT False Positives** | Schema Card thiếu giá trị phân loại; câu `boolean`/`unanswerable`/số nhỏ dễ đúng ngẫu nhiên khi tạo RFT. | Thêm **Top-15 `unique values`** cho cột categorical vào Schema Card; tăng `max_repair=2`; thêm bộ lọc kiểm tra code thực sự truy vấn đúng bảng/cột cho mẫu `boolean`/`unanswerable`. |
| **8** | **Bảo mật Sandbox (`runner.py`)** | Kế thừa toàn bộ `os.environ` (nguy cơ lộ API key/HF token, ghi đè Drive); `setrlimit` không chạy trên Windows. | Chỉ truyền **whitelist `env` tối thiểu** (`PATH`, `PYTHONIOENCODING`, `PYTHONPATH`, `LANG`), dữ liệu **read-only**, `cwd` tạm, timeout cứng 10–15s; đóng gói **Docker không mạng** khi deploy demo. |
| **9** | **Độ trễ Voting trên Chatbot** | Chạy `n=5` cố định cho mọi câu (latency 15–40s, trải nghiệm chat kém). | **Adaptive Voting:** Mặc định `n=1` (2–5s); tự bật `n=3` khi lượt 1 phải repair hoặc người dùng bật nút *"Kiểm chứng kỹ"* (`n=5` chỉ dùng cho Benchmark Mode). |
| **10** | **Vận hành hậu 450 CU & Bản quyền** | Hết 450 CU là ngừng chạy; dữ liệu DataMate không được đưa lên GitHub. | Export **GGUF (`Q4_K_M`/`Q5_K_M`)** chạy local miễn phí bằng Ollama + abstraction hỗ trợ API fallback; tạo **Synthetic Shop Dataset sạch** để công khai trên GitHub & Live Demo. |

---

## 4. Cấu trúc mã nguồn đề xuất

```text
datamate-analyst-chatbot/
├── core/
│   ├── hygiene.py              # Lọc file mojibake trùng MD5, quản lý đường dẫn sạch
│   ├── schema_profiler.py      # Sinh Compact Schema Card + Top-15 unique values
│   ├── vn_utils.py             # Parse tiền/ngày VN, Decimal ROUND_HALF_UP, get_tet_range()
│   ├── rulebook.py             # Selective Rulebook Router (giữ luật chung + lọc đúng ngành)
│   ├── prompts.py              # Prefix-cache prompt builder (Benchmark Mode & Zero-README Mode)
│   ├── runner.py               # Hardened Sandbox (whitelist env, read-only, timeout, Windows/Linux)
│   ├── voting.py               # canonicalize_for_voting() + Adaptive Voting + Abstain
│   ├── conversation.py         # Quản lý lịch sử multi-turn & ngữ cảnh hội thoại
│   └── llm_provider.py         # Abstraction: vLLM (LoRA hot-swap) | Ollama GGUF | API Fallback
├── benchmark/
│   ├── metrics.py              # Local Evaluator chuẩn §9 (+1 / 0 / -1, alias, table order-free)
│   ├── rft_filter.py           # Lọc trajectory +1 & chống False Positive (boolean/unanswerable)
│   └── error_analysis.py       # Thống kê breakdown lỗi theo type, business_id, nhóm nguyên nhân
├── app/
│   ├── main.py                 # Giao diện Chatbot (Chainlit hoặc Streamlit)
│   ├── chart_helper.py         # Tự động render bảng & biểu đồ Plotly từ output sandbox
│   └── sandbox.Dockerfile      # Container thực thi code cô lập (no-network, read-only) khi deploy
├── scripts/
│   ├── check_data_hygiene.py   # Kiểm tra 30 shop train / 14 shop public_test, PII, mojibake
│   ├── make_splits.py          # Group split theo business_id (24 Train / 6 Val + 60 val_smoke)
│   ├── profile_businesses.py   # Pre-compute Compact Schema Cards
│   ├── pack_for_colab.py       # Đóng gói datamate_clean_data.tar.gz & datamate_code.tar.gz
│   └── generate_demo_data.py   # Tạo bộ dữ liệu shop giả lập sạch (không PII) cho GitHub & Demo
├── notebooks/
│   ├── 01_vllm_eval_colab.ipynb        # Môi trường chỉ cài vLLM: Baseline + Ablation + Val Eval
│   ├── 02_rft_generate_colab.ipynb     # Môi trường chỉ cài vLLM: Sinh RFT trên 24 shop Train
│   └── 03_qlora_sft_and_export.ipynb   # Môi trường chỉ cài Unsloth: QLoRA SFT + Export GGUF/HF
├── demo_data/                  # Dữ liệu shop giả lập sạch (ĐƯỢC push GitHub)
├── data/                       # Dữ liệu DataMate gốc (BẮT BUỘC nằm trong .gitignore)
├── tests/                      # Unit tests (vn_utils, metrics, profiler, runner, mock E2E)
└── README.md
```

---

## 5. Lộ trình thực thi 4 tuần (Kèm cổng kiểm soát Go/No-Go)

### Tuần 1: Lõi Data Engine, Sandbox an toàn & Test 100% ở Local (`0 CU`)
> [!IMPORTANT]
> **Nguyên tắc Tuần 1:** Tuyệt đối **không bật GPU Colab** trong suốt Tuần 1. Mọi lỗi đọc file, lỗi format, lỗi sandbox phải được bắt và sửa hết trên máy local bằng unit test và Mock LLM.

- **Bước 1.1 — Vệ sinh dữ liệu & Bảo vệ repo:** Chạy `scripts/check_data_hygiene.py`, xác nhận 30 shop train / 14 shop public_test, lọc 9 file mojibake trùng MD5 qua `CLEAN_FILES`, thiết lập `.gitignore` khóa chặt `data/`, `.env`, và file có thể chứa PII.
- **Bước 1.2 — Hoàn thiện thư viện lõi (`core/` & `benchmark/`):**
  - `vn_utils.py`: Parse `"79k"`, `"50.000đ"`, `"129 000"`, `"1 thg 6 2025"`, Excel serial `"45689"`, `Decimal` với `ROUND_HALF_UP`, `get_tet_range()` đọc `calendar.csv`.
  - `schema_profiler.py`: Gom sheet theo tháng, nhận diện header gộp 2 dòng, xuất **Top-15 `unique values`** cho cột categorical.
  - `rulebook.py` & `prompts.py`: Cố định thứ tự ghép prompt cho prefix caching; hỗ trợ cả **Benchmark Mode** lẫn **Zero-README Mode** (cho file upload tự do).
  - `runner.py`: Whitelist `env`, `cwd` thư mục tạm, dữ liệu read-only, timeout 10–15s, tự động kiểm tra `assert len(df) > 0` trong template code.
  - `metrics.py` & `voting.py`: Evaluator chuẩn §9 (9 kiểu dữ liệu, `percent` dạng `12.4`, `alias`, không xét thứ tự dòng bảng) + `canonicalize_for_voting()`.
- **Bước 1.3 — Chia tập & Test End-to-End bằng Mock LLM:**
  - Chạy `scripts/make_splits.py` tách theo `business_id`: **24 shop Train (2.369 câu)** / **6 shop Val (631 câu)** + **`val_smoke` (60 câu)** phủ đủ ngành, kiểu file và kiểu đáp án.
  - Chạy toàn bộ unit test (`tests/`) và test pipeline End-to-End ở local bằng Mock LLM (hoặc vài câu qua API miễn phí).
- **Bước 1.4 — Đóng gói lên Drive:** Chạy `scripts/profile_businesses.py` và `scripts/pack_for_colab.py` tạo `datamate_clean_data.tar.gz` + `datamate_code.tar.gz` đưa lên Google Drive.
- **Mốc hoàn thành Tuần 1:** Unit tests pass 100%, `metrics.py` đạt `+1.0000` khi tự chấm `answers.jsonl`, pipeline chạy trơn tru với Mock LLM, 2 gói `.tar.gz` đã có trên Drive.

---

### Tuần 2: Baseline, So sánh Model & Tối ưu không cần Train (`30–45 CU` ≈ 6–8h L4)
- **Bước 2.1 — Khởi tạo Notebook Inference chuyên biệt (`01_vllm_eval_colab.ipynb`):**
  - Chỉ cài `vllm` bằng `uv pip install` (không cài `unsloth` chung để tránh vỡ dependency), lưu `requirements-vllm.lock.txt` về Drive.
  - Giải nén data xuống `/content/work/data` (SSD cục bộ).
- **Bước 2.2 — Smoke Test 60 câu & Chốt Base Model:**
  - Chạy nhanh 60 câu `val_smoke` với `enable_prefix_caching=True`, `max_model_len=8192`, gom nhóm theo `business_id`.
  - So sánh 2 ứng viên phù hợp L4 24GB: ví dụ **`Qwen2.5-Coder-7B-Instruct`** vs **`Qwen3-8B` (hoặc `Qwen3.5-9B`) bản FP8/AWQ với Thinking Mode tắt/khóa ngân sách token**.
  - Kiểm tra thực tế: VRAM tiêu thụ, tỷ lệ prefix cache hit, thời gian/câu, tỷ lệ code chạy không lỗi.
- **Bước 2.3 — Chạy Baseline toàn bộ Val (631 câu):**
  - Chạy với `max_repair=2` (tự sửa lỗi traceback/format tối đa 2 lần), lưu kết quả append-only JSONL về Drive sau từng `business_id`.
- **Bước 2.4 — Phân tích lỗi & Vòng vá nhanh (Prompt/Schema Iteration):**
  - Chạy `benchmark/error_analysis.py` tách lỗi thành 3 nhóm: (a) dữ liệu bẩn → bổ sung `vn_utils.py`, (b) đọc nhầm tên cột/giá trị → cải thiện `schema_profiler.py`, (c) hiểu sai luật/logic Pandas yếu → chỉnh prompt hoặc dành cho Tuần 3.
  - Chạy lại 1 lượt xác nhận điểm **Baseline Tối ưu (Optimized Baseline)**.

> [!CAUTION]
> **Cổng kiểm soát Go / No-Go trước khi sang Tuần 3:**
> - **Nếu lỗi logic code vẫn cao (>15–20% trên các câu trả lời được):** Tiến hành **Tuần 3 Full (130–180 CU)** để chạy RFT + QLoRA SFT.
> - **Nếu Optimized Baseline đã rất mạnh** (lỗi chủ yếu là câu mơ hồ/thiếu dữ liệu): Chỉ chạy **Tuần 3 Rút gọn (~90–110 CU)** trên tập con đại diện để lấy kinh nghiệm fine-tune + số liệu so sánh cho portfolio, dồn ngân sách còn lại cho Tuần 4 và tính năng chatbot nâng cao.

---

### Tuần 3: Rejection Sampling (RFT), QLoRA Fine-tuning & Export (`130–180 CU` ≈ 25–35h L4)
- **Bước 3.1 — Sinh dữ liệu RFT trên 24 shop Train (`02_rft_generate_colab.ipynb` — chỉ `vLLM`):**
  - Chạy `k=4`, `temperature=0.6`, `max_repair=2` trên 2.369 câu của 24 shop Train (gom nhóm theo `business_id`, lưu checkpoint JSONL theo từng shop lên Drive).
  - Chấm điểm bằng `metrics.py`, giữ tối đa 1–2 trajectory đạt `+1` sạch nhất mỗi câu (gồm cả mẫu đúng ngay lần 1, mẫu sửa lỗi thành công, và mẫu `unanswerable` chuẩn).
  - **Lọc chống False Positive (`benchmark/rft_filter.py`):**
    - Với nhóm `boolean`, `unanswerable`, và số nguyên nhỏ (`0`, `1`, `2`): kiểm tra thêm AST/heuristic đảm bảo code thực sự đọc đúng file/bảng, không hardcode đáp án và không tính từ DataFrame rỗng.
    - Kiểm tra phân bổ độ dài token để **không làm rơi mất các shop SQLite/nhiều bảng dài**.
  - Lưu `sft_train.jsonl` lên Drive (mục tiêu 1.500–2.500 mẫu chất lượng cao).
- **Bước 3.2 — QLoRA Fine-tuning (`03_qlora_sft_and_export.ipynb` — chỉ `Unsloth`):**
  - Cài riêng môi trường `unsloth` bằng `uv`.
  - **Smoke Train 200 mẫu trên L4:** Cấu hình `r=16`, `lora_alpha=16`, `bf16=True`, `batch_size=1`, `grad_accum=8`, `use_gradient_checkpointing="unsloth"`, **`max_seq_length=6144`**, `train_on_responses_only=True`. Đo chính xác giây/step và dự phóng tổng CU trước khi bấm train full.
  - **Train Full:** `num_train_epochs=2`, `save_steps=50`, `save_total_limit=3` lưu trực tiếp về Drive; bật `resume_from_checkpoint=True` để phục hồi ngay nếu Colab ngắt phiên.
- **Bước 3.3 — Đánh giá đối chứng (Ablation Study) & Export hậu 450 CU:**
  - Chạy lại đúng 631 câu Val trên `01_vllm_eval_colab.ipynb` với LoRA vừa train. Ghi nhận bảng so sánh 4 mốc:
    1. Base Model (`n=1`, `repair=0`)
    2. Optimized Base (`n=1`, `repair=2` + Enhanced Schema)
    3. QLoRA SFT (`n=1`, `repair=2`)
    4. QLoRA SFT + Adaptive Voting (`n=3` / `n=5`) + Abstain Calibration
  - Chỉ giữ LoRA nếu điểm Val vượt rõ rệt Optimized Base.
  - **Export đa nền tảng:** Đẩy LoRA adapter lên Hugging Face Hub + merge & lượng tử hóa sang **GGUF (`Q4_K_M` và `Q5_K_M`)** lưu về Drive/máy local để dùng lâu dài với Ollama mà không cần thuê GPU.

---

### Tuần 4: Hoàn thiện Chatbot, Demo sạch & Đóng gói Portfolio (`50–75 CU` ≈ 10–15h L4 + Local)
- **Bước 4.1 — Hoàn thiện các tính năng Chatbot thực thụ (`core/`):**
  - **Multi-turn Conversation (`conversation.py`):** Cho phép hỏi nối tiếp dựa trên ngữ cảnh trước (ví dụ lọc tiếp theo tháng, nhóm sản phẩm, chi nhánh).
  - **LoRA Hot-Swapping (`llm_provider.py`):** Bật Analyst LoRA để sinh code phân tích, tắt LoRA để Base Model giải thích tự nhiên bằng tiếng Việt kèm công thức tính.
  - **Zero-README & Interactive Clarification:** Khi người dùng upload file Excel/CSV lạ và phát hiện cột/định nghĩa mơ hồ (ví dụ doanh thu trước hay sau chiết khấu), chatbot chủ động hỏi lại người dùng 1 câu ngắn trước khi tính.
  - **Adaptive Voting:** Mặc định `n=1` phản hồi nhanh; tự nâng lên `n=3` khi có repair hoặc khi bật chế độ *"Kiểm chứng kỹ"*.
  - **Tự động vẽ biểu đồ (`chart_helper.py`):** Khi câu hỏi yêu cầu xu hướng/so sánh/phân bổ, code xuất thêm file JSON Plotly hoặc ảnh PNG để hiển thị trực tiếp trong khung chat.
- **Bước 4.2 — Dựng Giao diện Web & Đóng gói triển khai (`app/`):**
  - Xây ứng dụng bằng **Chainlit hoặc Streamlit** với các thành phần:
    - Khu vực kéo-thả upload file `.csv`, `.xlsx`, `.sqlite` (tự động hiển thị Schema Card tóm tắt ngay khi upload).
    - Khung chat hiển thị: Câu trả lời tự nhiên + hộp gập *"Xem code Python & kết quả thực thi"* + bảng/biểu đồ tương tác.
    - Thanh bên (Sidebar) chọn chế độ **Nhanh (`n=1`) / Kiểm chứng kỹ (`n=3`)** và chuyển đổi backend LLM (`Colab vLLM` / `Local Ollama GGUF` / `API Fallback`).
  - Viết `app/sandbox.Dockerfile` chạy không có mạng (`--network=none`) và mount dữ liệu chỉ đọc cho bản deploy thật.
- **Bước 4.3 — Bộ dữ liệu Demo sạch & Tài liệu Portfolio:**
  - Chạy `scripts/generate_demo_data.py` tạo 1–2 bộ dữ liệu cửa hàng giả lập (bán lẻ/cà phê) có sẵn các lỗi dữ liệu bẩn kiểu Việt Nam, **0% dữ liệu DataMate và 0% PII**, đặt trong `demo_data/` để bất kỳ ai clone repo cũng chạy thử được ngay.
  - Hoàn thiện `README.md` (sơ đồ kiến trúc, bảng & biểu đồ Ablation Study đo trên DataMate, GIF/video demo tương tác, hướng dẫn chạy local bằng Ollama + Docker).
  - Rà soát pháp lý/thể lệ: tuyệt đối không đưa `data/` hay file thi lên GitHub, ghi nguồn benchmark `challenge.zalo.ai`, dọn dẹp dữ liệu nhạy cảm sau khi hoàn tất đánh giá.

---

## 6. Phân bổ ngân sách Google Colab Pro (450 CU) & Quy tắc tiết kiệm

Tính toán dựa trên tỷ giá thực tế **L4 24GB ≈ 4.8–5.4 CU/giờ** (lấy mức trung bình **5 CU/giờ** để dự trù an toàn):

| Giai đoạn | Phần cứng | Thời gian GPU ước tính | Dự toán CU | Ghi chú tiết kiệm |
|---|---|---:|---:|---|
| **Tuần 1:** Data Engine, Sandbox, Tests | Máy Local (CPU) | 0h | **0 CU** | Test 100% logic với Mock LLM ở local. |
| **Tuần 2:** Baseline (60 smoke + 631 Val) | Colab L4 24GB | 6–8h | **30–45 CU** | Dùng vLLM FP8/AWQ + Prefix Caching + khóa Thinking Mode. |
| **Tuần 3:** RFT (24 shop) + QLoRA SFT + Export | Colab L4 24GB | 25–35h | **130–180 CU** | Tách 2 notebook (`vllm` & `unsloth`), smoke 200 mẫu trước khi train full. |
| **Tuần 4:** Test Chatbot + Ablation + Demo | Local + Colab L4 | 10–15h | **50–75 CU** | Dev UI ở local qua Ollama/API; chỉ mở L4 khi test vLLM hot-swap & quay demo. |
| **Quỹ dự phòng & mở rộng** | Colab L4 / A100 | 30–48h | **150–240 CU** | Dự phòng chạy lại 1 vòng RFT/SFT, thử thêm model hoặc giữ để demo sau này. |
| **Tổng cộng** | | **~70–90h L4** | **≤ 450 CU** | Kế hoạch chính chỉ dùng ~210–300 CU (an toàn cao). |

### 6 quy tắc vàng chống cháy CU trên Colab Pro
1. **Không sửa bug trên GPU:** Mọi thay đổi code trong `core/` hay `benchmark/` phải pass `pytest` ở máy local trước khi đồng bộ lên Colab.
2. **Tự động tắt máy ngay khi chạy xong:** Đặt lệnh `from google.colab import runtime; runtime.unassign()` ở cell cuối các batch chạy dài (RFT, SFT, Eval qua đêm) để không bị treo GPU ăn CU lúc bạn đi ngủ.
3. **Không cài chung `unsloth` và `vllm`:** Dùng 2 notebook tách biệt, cài bằng `uv pip install` để rút ngắn thời gian setup từ ~12 phút xuống ~2 phút.
4. **Luôn Smoke Test trước mọi lệnh chạy lớn:** 60 câu cho Eval, 100 câu cho RFT, 200 mẫu cho SFT — kiểm tra tốc độ thực tế và format output rồi mới chạy toàn tập.
5. **Gom câu hỏi theo `business_id` + cố định thứ tự Prompt:** Đảm bảo tỷ lệ hit của `enable_prefix_caching=True` đạt tối đa.
6. **Chặn tràn token từ Thinking Mode:** Không để model Qwen3/3.5 sinh chuỗi suy luận không giới hạn; luôn cấu hình `max_tokens` hợp lý cho mỗi lượt sinh code.

---

## 7. Quản trị rủi ro kỹ thuật

| Rủi ro | Mức độ | Dấu hiệu nhận biết | Biện pháp phòng ngừa & ứng phó |
|---|---|---|---|
| **OOM trên L4 24GB khi chạy vLLM 8192 + LoRA** | Cao | Crash CUDA OOM ngay lúc khởi tạo KV cache. | Chuyển từ `bf16` sang **FP8/AWQ**, chỉnh `gpu_memory_utilization=0.90`, hạ `max_num_seqs` xuống 8–16, hoặc dùng model 7B–8B. |
| **Colab ngắt phiên giữa lúc RFT hoặc Train SFT** | Cao | Mất kết nối sau 4–12h chạy liên tục. | RFT ghi append-only JSONL từng shop về Drive (tự skip câu đã làm); SFT bật `save_steps=50` về Drive + `resume_from_checkpoint=True`. |
| **Model sau SFT mất khả năng chat tự nhiên** | Trung bình | Câu trả lời chatbot cụt lủn, chỉ in số trần trụi. | Áp dụng **LoRA Hot-Swapping** (tắt LoRA ở tầng tổng hợp câu trả lời) — không trộn trực tiếp output §9 ra giao diện người dùng. |
| **Lệch kết quả âm thầm (Silent Bugs) ở dữ liệu VN** | Cao | Code chạy không lỗi nhưng ra `0` hoặc `NaN` vì filter sai chuỗi/khoảng trắng. | Bổ sung **Top-15 `unique values`** vào Schema Card + nhắc model chuẩn hóa chuỗi `.str.strip().str.lower()` và `assert len(df) > 0`. |
| **Code LLM đọc trộm key hoặc làm hỏng file Drive** | Cao | Code thực thi truy cập `os.environ` hoặc đường dẫn ngoài workspace. | `runner.py` chỉ truyền **whitelist `env`**, copy dữ liệu sang `/content/work` dạng read-only; dùng Docker `--network=none` khi mở web demo. |
| **Không chạy tiếp được demo sau khi hết 450 CU** | Trung bình | Hết CU trên Colab, không thể bật server vLLM. | Export sẵn **GGUF (`Q4_K_M`)** chạy local miễn phí bằng Ollama + giữ `llm_provider.py` hỗ trợ chuyển nhanh sang API miễn phí/giá rẻ khi demo online. |
