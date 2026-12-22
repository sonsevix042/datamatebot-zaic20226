# Checklist Tuân thủ Thể lệ Zalo AI Challenge 2026

> Tóm tắt các nghĩa vụ bắt buộc rút từ [zalo-ai-challenge-regulations-en.pdf](../zalo-ai-challenge-regulations-en.pdf) cho bài toán DataMate.

## 1. Dữ liệu cuộc thi & Dữ liệu cá nhân (Mục 4.1, 4.3, 10)
- **Mục đích sử dụng**: Chỉ sử dụng `Competition Data` (`data/train`, `data/public_test`, `data/private_test`) cho mục đích phi thương mại, tham gia cuộc thi hoặc nghiên cứu/học thuật.
- **Ghi nguồn bắt buộc**: Mọi báo cáo, tài liệu, mã nguồn nghiên cứu liên quan đến dữ liệu phải ghi nguồn **`challenge.zalo.ai`**.
- **Bảo mật & Chống phát tán**:
  - Không commit `data/`, file `.xlsx`/`.csv`/`.sqlite` hoặc file trung gian chứa dữ liệu thi lên Git/GitHub (đã chặn trong `.gitignore`; chỉ cho phép `demo_data/` giả lập sạch 0% PII qua ngoại lệ `!demo_data/**`).
  - Không gửi `Competition Data` hoặc `Personal Data` trong `data/` tới bất kỳ API LLM bên thứ ba nào (OpenAI, Gemini, Groq...): `datamate.core.hygiene.assert_safe_for_external_api` tự động chặn cứng khi dùng API ngoài.
  - Không chia sẻ link Google Drive chứa dữ liệu cuộc thi ra ngoài nhóm/bên thứ ba; không bật `gradio share=True` khi chạy trên dữ liệu thi. Nếu đẩy LoRA/GGUF lên Hugging Face Hub, đặt `private=True` và kiểm tra kỹ không lẫn dữ liệu gốc.
  - Dữ liệu chứa thông tin cá nhân (`Personal Data` như `cccd`, `SoDienThoai`, `email`, `ngay_sinh`, `DiaChiLienHe` trong các bảng `khach_hang`, `nhan_vien`, `nha_cung_cap`). `schema_profiler.py` tự động loại trừ các cột PII khi trích Top-15 unique values và che mẫu PII thành `<PII>`.
- **Xóa dữ liệu sau khi kết thúc**: Theo Mục 4.1, khi giai đoạn cuộc thi/nghiên cứu kết thúc, phải xóa hoặc hủy toàn bộ dữ liệu cá nhân (`Personal Data`) có trong bộ dữ liệu theo quy định pháp luật bảo vệ dữ liệu cá nhân.

## 2. Gán nhãn bổ sung & Dữ liệu ngoài (Mục 4.2, 4.4)
- **Tập Train (`data/train`)**: Được phép sinh thêm sub-label / trajectory code chuẩn / annotation tự động (ví dụ Rejection Sampling trên 24 shop train).
- **Tập Validation / Test (`public_test`, `private_test`)**: **TUYỆT ĐỐI KHÔNG** gán nhãn tay, sửa tay hay đưa dự đoán thủ công của con người vào kết quả suy luận/nộp bài.

## 3. Mã nguồn mở & Giấy phép (Mục 4.5, 8.2)
- Chỉ sử dụng model và thư viện theo giấy phép OSI được công nhận, không hạn chế thương mại và không phát sinh nghĩa vụ bắt buộc công khai/chuyển nhượng quyền sở hữu mã nguồn (ưu tiên `Apache-2.0`, `MIT`, `BSD-3-Clause`).
- Nếu sử dụng giải pháp cho mục đích nộp thi chính thức, cần chuẩn bị danh mục nguồn gốc và giấy phép của các thành phần mã nguồn mở:

| Thành phần | Vai trò | Giấy phép dự kiến | Nguồn |
|---|---|---|---|
| `unsloth/Qwen3.5-9B` (hoặc `Qwen/Qwen3-8B`, `Qwen2.5-Coder-7B-Instruct`) | Base LLM | Apache-2.0 | Hugging Face |
| `unsloth` | QLoRA Fine-tuning | Apache-2.0 | GitHub `unslothai/unsloth` |
| `vllm` | Inference & Prefix Caching | Apache-2.0 | GitHub `vllm-project/vllm` |
| `transformers`, `trl`, `peft`, `datasets`, `accelerate` | Training stack | Apache-2.0 | Hugging Face |
| `pandas`, `pyarrow`, `openpyxl`, `pyyaml` | Xử lý dữ liệu | BSD-3-Clause / MIT | PyPI |
| `bitsandbytes` | 4-bit quantization | MIT | GitHub `bitsandbytes-foundation/bitsandbytes` |

> **Lưu ý kiểm tra cuối**: Trước khi đóng gói nộp bất kỳ sản phẩm nào, chạy `pip list --format=json` trên môi trường đích và đối chiếu lại giấy phép thực tế của toàn bộ các gói đã cài (loại trừ gói GPL/AGPL nếu không có ngoại lệ bằng văn bản).
