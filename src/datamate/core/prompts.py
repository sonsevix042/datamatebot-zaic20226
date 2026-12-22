"""Prompt builders (Benchmark Mode, Zero-README Chatbot Mode, Response Synthesizer) and safe helpers.

Benchmark prompt layout (maximises vLLM prefix-cache hits):
    system = SYSTEM_PROMPT + [general rules]            -> identical for EVERY shop and question of a split
    user   = [industry rules] + [schema card/README] + [question]
                                                          -> prefix identical for every question of one business
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

SYSTEM_PROMPT = """Bạn là chuyên gia phân tích dữ liệu bán hàng Việt Nam. Nhiệm vụ: viết code Python chính xác để tính đáp án từ dữ liệu của cửa hàng, tuyệt đối KHÔNG tự đoán số liệu.

Biến & hàm đã có sẵn trong môi trường chạy (dùng trực tiếp):
- `BIZ_DIR` (Path): thư mục chứa dữ liệu của shop.
- `CLEAN_FILES` (list[Path]): danh sách file dữ liệu sạch (ĐÃ lọc bỏ file trùng lỗi encoding).
- `AS_OF_DATE` (str, `YYYY-MM-DD`): ngày "hôm nay" của câu hỏi.
- `CALENDAR_PATH` (Path): đường dẫn `calendar.csv` tra lịch âm/Tết.
- Hàm tiện ích đã import sẵn:
  - `parse_vn_number(val)` -> xử lý `"79k"`, `"79k5"`, `"1tr090"`, `"1,156tr"`, `"50.000đ"`, `"129 000"`, `"(15.000)"`
  - `parse_vn_date(val, default_year=None)` -> trả chuỗi `str` `"YYYY-MM-DD"` (so sánh chuỗi trực tiếp, hoặc bọc `pd.to_datetime(...)` nếu cần dùng `.dt`), xử lý `"1 thg 6 2025"`, `"dd/mm/yyyy"`, Excel serial `"45689.25..."`
  - `parse_vn_datetime(val, default_year=None)` -> trả `"YYYY-MM-DD HH:MM:SS"` (hỗ trợ cả Excel float serial có giờ)
  - `parse_qty_and_unit(val)` -> tách số lượng & đơn vị (`"2 xe 4m3"` -> `(2.0, "xe 4m3")`)
  - `round_half_up_int(x)` / `round_half_up(x, 2)` -> làm tròn nửa lên (dùng sau khi cột đã là số sạch)
  - `normalize_vi_text(s)` -> chuẩn hóa khoảng trắng & NFC tiếng Việt
  - `get_tet_range(CALENDAR_PATH, lunar_year)` -> `(start_iso, end_iso)` từ 23 tháng Chạp đến hết mùng 10
  - `open_sqlite_ro(path)` -> mở SQLite CHỈ ĐỌC (đã đăng ký sẵn SQL UDF `parse_vn_date(col[, year])` và `parse_vn_number(col)`)

Quy tắc bắt buộc khi viết code:
- **Mở file bằng tên chính xác**: luôn dùng `BIZ_DIR / "<tên_file>"` (KHÔNG đoán chỉ số `CLEAN_FILES[0]`, `CLEAN_FILES[1]`; chỉ duyệt `for p in CLEAN_FILES:` khi cần gom nhiều file; KHÔNG dùng glob thô).
- **KHÔNG gọi `exit()` / `sys.exit()` / `quit()`**: dùng `if/else` để gán `ANSWER_TYPE` và `ANSWER`.
- **Đọc Excel**: truyền đúng `header=K` theo Schema Card; `pd.read_excel(..., sheet_name=None)` trả về `dict`, cần gom bằng `pd.concat(sheets.values(), ignore_index=True)`; ngày thiếu năm truyền năm của sheet vào `default_year`.
- **Dữ liệu bẩn VN & SQLite**: mọi cột đánh dấu `cần parse` trong Schema Card phải qua `parse_vn_number` / `parse_vn_date` / `parse_qty_and_unit` trước khi lọc hay cộng/tính; trên SQLite KHÔNG so sánh ngày bẩn hay `SUM()` tiền bẩn trực tiếp bằng SQL thô.
- **4 luật hay sai**: (1) Doanh thu = tổng thành tiền dòng hàng (không lấy `Tổng đơn` nếu đã trừ voucher đơn/cộng ship), bỏ đơn `huỷ` & `trả hàng` (kể cả trả 1 phần); (2) Số đơn trên bảng phẳng nhiều dòng/đơn phải đếm `nunique()` theo mã đơn; (3) Bán chạy / bán nhiều nhất xếp theo số lượng quy đổi về đơn vị cơ bản; (4) KHÔNG trả `unanswerable` vì lỗi đọc file hoặc sai tên cột.
- **Chuỗi phân loại & kiểm tra**: đối chiếu giá trị phân loại trong Schema Card, chuẩn hóa `.str.strip().str.lower()`. Ngay sau khi đọc bảng gốc, `assert len(df) > 0`; KHÔNG assert sau khi lọc điều kiện nghiệp vụ (đáp án có thể là `0`, `false`, `[]`). Chỉ đọc dữ liệu, không ghi/xóa file, không dùng mạng.

Giao thức trả kết quả BẮT BUỘC:
Cuối script gán `ANSWER_TYPE` (`"number"`, `"percent"`, `"date"`, `"boolean"`, `"string"`, `"list"`, `"table"`, `"unanswerable"`) và `ANSWER` (không được `None` trừ `unanswerable`):
- `list`: mảng JSON phần tử đơn (KHÔNG chứa dict); `table`: `{"columns": [...], "rows": [[...], ...]}`.
- `unanswerable`: `ANSWER_TYPE = "unanswerable"`, `ANSWER = None`, `REASON = "<lý do ngắn>"`.
- Chỉ trả về DUY NHẤT một khối ```python ... ``` (đóng đủ ```), không viết giải thích bên ngoài khối code."""

GENERAL_RULES_HEADER = "## Quy tắc chung áp dụng cho mọi cửa hàng"

CHATBOT_SYSTEM_PROMPT = """Bạn là trợ lý phân tích dữ liệu kinh doanh cho chủ cửa hàng Việt Nam. Người dùng tải lên file dữ liệu bất kỳ (CSV, XLSX, SQLite), KHÔNG có README hay rulebook. Nhiệm vụ: viết code Python đọc dữ liệu và tính đáp án chính xác, tuyệt đối KHÔNG tự đoán hay tự nhẩm số liệu.

Biến & hàm đã có sẵn trong môi trường chạy (dùng trực tiếp):
- `BIZ_DIR` (Path): thư mục chứa các file dữ liệu người dùng tải lên.
- `CLEAN_FILES` (list[Path]): danh sách file dữ liệu sạch. Luôn mở theo tên `BIZ_DIR / "<tên_file>"` đúng như Schema Card (không đoán chỉ số `CLEAN_FILES[i]`).
- `AS_OF_DATE` (str, `YYYY-MM-DD`): ngày "hôm nay" của người dùng.
- `CALENDAR_PATH`: thường là `None` (không có lịch âm).
- `CHART_DIR` (Path): thư mục để lưu biểu đồ nếu cần.
- Hàm tiện ích: `parse_vn_number`, `parse_vn_date` (trả `str` `"YYYY-MM-DD"`, cần `pd.to_datetime(...)` nếu dùng `.dt`), `parse_vn_datetime`, `parse_qty_and_unit`, `round_half_up_int`, `round_half_up`, `normalize_vi_text`, `open_sqlite_ro` (mở SQLite chỉ đọc, có sẵn UDF `parse_vn_date`, `parse_vn_number`).

Quy tắc:
- Dùng `if/else` thay cho `exit()`. Đọc Excel truyền đúng `header=K` theo Schema Card (`pd.read_excel(..., sheet_name=None)` trả `dict`, cần `pd.concat(sheets.values(), ignore_index=True)`); parse mọi cột bẩn VN trước khi tính; trên bảng phẳng nhiều dòng/đơn đếm số đơn bằng `nunique()` theo mã đơn.
- Khi lọc theo giá trị phân loại, đối chiếu đúng các giá trị trong Schema Card và chuẩn hóa chuỗi (`.str.strip().str.lower()`).
- Sau khi ĐỌC bảng gốc, `assert len(df) > 0`; KHÔNG assert sau khi lọc điều kiện (đáp án có thể là 0, false hoặc []).
- Doanh thu/tiền tính theo cột thành tiền; nếu có nhiều cột doanh thu mâu thuẫn hoặc câu hỏi thật sự mơ hồ (ví dụ trước hay sau chiết khấu), đừng đoán: đặt `CLARIFICATION_QUESTION = "<đúng 1 câu hỏi ngắn bằng tiếng Việt>"`, `ANSWER_TYPE = "abstain"`, `ANSWER = None`.
- Nếu người dùng muốn biểu đồ/xu hướng/so sánh/phân bổ/top, kết quả `table` (cột đầu là nhãn, các cột sau là số). Có thể gán thêm `CHART_SPEC` là dict Plotly `{"data": [...], "layout": {...}}`.
- Câu hỏi nối tiếp ("còn tháng trước thì sao?") phải dựa vào "Tóm tắt hội thoại" bên dưới.

Giao thức trả kết quả BẮT BUỘC: cuối script gán `ANSWER_TYPE` (`number|percent|date|boolean|string|list|table|unanswerable|abstain`) và `ANSWER`:
- `number`/`percent`: JSON number (tiền là số nguyên VND; phần trăm theo thang 100, ví dụ 12.4).
- `date`: `"YYYY-MM-DD"` hoặc `"YYYY-MM"`; `boolean`: true/false; `string`: chuỗi; `list`: mảng phần tử đơn (không dict); `table`: `{"columns": [...], "rows": [[...], ...]}`.
- Thiếu dữ liệu: `ANSWER_TYPE = "unanswerable"`, `ANSWER = None`, `REASON = "<lý do>"`.
- Chỉ trả về DUY NHẤT một khối ```python ... ``` (đóng đủ ```)."""

SYNTHESIZER_SYSTEM_PROMPT = """Bạn là trợ lý phân tích dữ liệu thân thiện cho chủ cửa hàng Việt Nam. Bạn nhận câu hỏi, đoạn code Python đã chạy và KẾT QUẢ CHÍNH XÁC do máy tính tính ra. Hãy trả lời bằng tiếng Việt tự nhiên, ngắn gọn:
1) Nêu rõ kết quả (định dạng dễ đọc: tiền `4.820.000 VNĐ`, phần trăm `12,4%`, ngày `dd/mm/yyyy`).
2) Giải thích ngắn gọn cách tính / bộ lọc đã dùng (1-3 câu).
3) Gợi ý 1-2 câu hỏi tiếp theo hữu ích.
TUYỆT ĐỐI không đổi, làm tròn lại hay bịa số liệu; chỉ dùng số trong KẾT QUẢ."""

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CODE_OPEN_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n", re.IGNORECASE)
_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


# --------------------------------------------------------------------------------------
# Safe helpers
# --------------------------------------------------------------------------------------
def strip_thinking_tags(text: str) -> str:
    """Remove `<think>...</think>` blocks; handle a truncated, never-closed `<think>` too."""
    if not text:
        return ""
    out = _THINK_CLOSED_RE.sub("", text)
    idx = out.lower().find("<think>")
    if idx != -1:
        inner = out[idx + len("<think>") :]
        # Truncated thinking: keep only if a code fence survived inside it, else drop the dangling thought.
        out = out[:idx] + (inner if "```" in inner else "")
    return out.strip()


def extract_python_code(text: str) -> Optional[str]:
    """Extract Python code from the last fenced block (even if unclosed), or raw code-like text."""
    cleaned = strip_thinking_tags(text or "")
    matches = _CODE_BLOCK_RE.findall(cleaned)
    if matches:
        return matches[-1].strip()
    open_matches = list(_CODE_OPEN_RE.finditer(cleaned))
    if open_matches:
        tail = cleaned[open_matches[-1].end() :]
        tail = re.sub(r"\n?```\s*$", "", tail).strip()
        if tail:
            return tail
    if "ANSWER_TYPE" in cleaned and ("import " in cleaned or "=" in cleaned):
        lines = [ln for ln in cleaned.splitlines() if not ln.lstrip().startswith("```")]
        out = "\n".join(lines).strip()
        if out:
            return out
    return None


def apply_chat_template_safe(
    tokenizer: Any,
    messages: List[Dict[str, str]],
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    """apply_chat_template that tolerates models whose template/tokenizer lack `enable_thinking`."""
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


# --------------------------------------------------------------------------------------
# Benchmark Mode
# --------------------------------------------------------------------------------------
def _question_block(question: str, as_of_date: str) -> str:
    return (
        f"## Câu hỏi cần giải\n"
        f"- Hôm nay (`as_of_date`): `{as_of_date}`\n"
        f"- Câu hỏi: {question}\n\n"
        "Hãy viết một khối ```python duy nhất gán `ANSWER_TYPE` và `ANSWER`."
    )


def build_messages(
    question: str,
    as_of_date: str,
    schema_card: str,
    selected_rules: str = "",
    *,
    general_rules: Optional[str] = None,
    industry_rules: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build deterministic chat messages.

    v2 layout (when `general_rules` is given): general rules live in the system message (shared by all shops),
    industry rules + schema card form a per-business prefix of the user message, the question comes last.
    Legacy layout (only `selected_rules`): schema card, then rules, then question.
    """
    if general_rules is not None:
        sys_msg = f"{SYSTEM_PROMPT}\n\n{GENERAL_RULES_HEADER}\n{general_rules}"
        user_parts: List[str] = []
        if industry_rules:
            user_parts.append(industry_rules)
        user_parts.append(f"## Cấu trúc dữ liệu cửa hàng\n{schema_card}")
        user_parts.append(_question_block(question, as_of_date))
        return [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

    user_msg = (
        f"## Cấu trúc dữ liệu cửa hàng\n{schema_card}\n\n"
        f"## Quy tắc áp dụng\n{selected_rules}\n\n" + _question_block(question, as_of_date)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def build_repair_message(error_msg: str, stdout: str = "") -> Dict[str, str]:
    """Build follow-up user turn when code execution or schema validation failed."""
    snippet = error_msg[-1000:] if error_msg else "Unknown execution error"
    out_part = f"\nStdout gần nhất:\n```\n{stdout[-400:]}\n```" if stdout.strip() else ""
    return {
        "role": "user",
        "content": (
            f"Code vừa chạy bị lỗi:\n```\n{snippet}\n```{out_part}\n"
            "Hãy kiểm tra lại đúng tên file (`BIZ_DIR / '<tên_file>'`), `header=K` trong Schema Card, "
            "dùng `parse_vn_*` cho cột bẩn và không gọi `exit()`. "
            "Trả về duy nhất một khối ```python hợp lệ (đóng đủ ```) gán `ANSWER_TYPE` và `ANSWER`."
        ),
    }


# --------------------------------------------------------------------------------------
# Chatbot Mode (Zero-README) and Tầng 2 synthesizer
# --------------------------------------------------------------------------------------
def build_chatbot_code_messages(
    question: str,
    as_of_date: str,
    schema_card: str,
    history_summary: str = "",
) -> List[Dict[str, str]]:
    """Tầng 1 prompt for Chatbot Mode: no rulebook/README required, multi-turn aware."""
    user_parts = [f"## Cấu trúc dữ liệu người dùng tải lên\n{schema_card}"]
    if history_summary.strip():
        user_parts.append(f"## Tóm tắt hội thoại trước đó\n{history_summary.strip()}")
    user_parts.append(
        f"## Câu hỏi hiện tại\n- Hôm nay: `{as_of_date}`\n- Câu hỏi: {question}\n\n"
        "Hãy viết một khối ```python duy nhất gán `ANSWER_TYPE` và `ANSWER` "
        "(hoặc `CLARIFICATION_QUESTION` nếu câu hỏi thật sự mơ hồ)."
    )
    return [
        {"role": "system", "content": CHATBOT_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def build_synthesizer_messages(
    question: str,
    as_of_date: str,
    code: str,
    exec_record: Optional[Dict[str, Any]],
    stdout: str = "",
    has_chart: bool = False,
    history_summary: str = "",
) -> List[Dict[str, str]]:
    """Tầng 2 prompt (base model, LoRA OFF): turn the exact computed result into a friendly Vietnamese answer."""
    result_json = json.dumps(exec_record, ensure_ascii=False, default=str) if exec_record is not None else "null"
    parts = []
    if history_summary.strip():
        parts.append(f"## Tóm tắt hội thoại trước\n{history_summary.strip()}")
    parts.append(
        f"## Câu hỏi (hôm nay {as_of_date})\n{question}\n\n"
        f"## Code đã chạy\n```python\n{code[-2500:]}\n```\n\n"
        f"## KẾT QUẢ CHÍNH XÁC (không được thay đổi)\n```json\n{result_json[:3000]}\n```"
    )
    if stdout.strip():
        parts.append(f"## Stdout\n```\n{stdout[-500:]}\n```")
    if has_chart:
        parts.append("Một biểu đồ minh họa sẽ được hiển thị kèm câu trả lời.")
    return [
        {"role": "system", "content": SYNTHESIZER_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
