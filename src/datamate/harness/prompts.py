"""System instructions, role prompts, tool schemas, and prefix-cache message builder."""

from __future__ import annotations

from typing import Any, Dict, List

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": (
                "Thực thi mã Python trong kernel bền vững (giữ nguyên biến giữa các lượt gọi). "
                "Biểu thức ở dòng cuối cùng nếu không gán biến sẽ tự động được in repr()."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Đoạn mã Python hợp lệ cần chạy trong kernel.",
                    }
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": (
                "Nộp đáp án cuối cùng đúng chuẩn Rulebook §9 sau khi đã tính toán và kiểm chứng bằng tool `python`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": [
                            "number",
                            "percent",
                            "date",
                            "boolean",
                            "string",
                            "list",
                            "table",
                            "unanswerable",
                            "abstain",
                        ],
                        "description": "Kiểu dữ liệu đáp án chuẩn Rulebook §9.",
                    },
                    "answer": {
                        "description": "Giá trị đáp án đúng kiểu (bỏ qua khi type là 'unanswerable' hoặc 'abstain').",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Lý do ngắn gọn khi type là 'unanswerable'.",
                    },
                },
                "required": ["type"],
            },
        },
    },
]

BASE_INSTRUCTIONS = """Bạn là chuyên gia phân tích dữ liệu kế toán & bán hàng cho hộ kinh doanh Việt Nam (DataMate).
Bạn có đúng 2 công cụ: `python` (kernel bền vững) và `submit_answer`.

## Quy tắc dữ liệu & Môi trường Kernel
1. Toàn bộ bảng đã được làm sạch không mất mát sang định dạng Parquet trong `PARQUET_DIR` (đọc kỹ `catalog.md` trước khi code):
   - **DÙNG CỘT SẠCH CÓ SẴN (BẮT BUỘC):**
     - Cột ngày chính (VD `Ngày`, `NgayLap`, `Thời gian`, hoặc `<col>__filled` trên bảng dòng tiếp nối) **ĐÃ chuẩn hóa sang ISO `YYYY-MM-DD`** -> lọc trực tiếp (`df['Ngày'] >= '2025-06-01'`, `dates.month(2025, 6).mask(df['Ngày'])`, hoặc `CAST("Ngày" AS DATE)`). **CẤM tự parse lại `*__raw`** (rất dễ lệch DD/MM vs MM/DD).
     - Có `<col>__filled` thì **bắt buộc dùng nó** cho mã đơn, ngày đặt, khách, kênh, trạng thái và ghi chú khi lọc/nối/nhóm. Đừng bỏ dòng tiếp nối. Giữ số lượng, đơn giá, thành tiền từng dòng như gốc.
     - Dùng `<col>__number` nếu có. Khi tính số lượng cơ bản, ưu tiên cột đã quy đổi. Nếu chưa có, lấy số nhân hệ số từng mặt hàng và đơn vị bán từ cả README và bảng quy đổi. Ô số lượng ghi trơn vẫn phải xem ĐVT riêng.
   - Các cột phụ trợ khác: `<col>__filled` (điền khuyết dòng tiếp nối), `<col>__unit`, `<col>__base` & `<col>__addons` & `<col>__items`, `__continuation_line`, `__repeat_of_earlier_row`.
   - Bảng `*__excluded` chứa tiêu đề lặp, chân trang và dòng tổng cộng/tổng kết đã tách riêng để tránh đếm trùng khi SUM.
   - **Kiểm tra 4 bẫy nghiệp vụ phổ biến (đọc kỹ mục Lưu ý đối chiếu liên bảng & Đối chiếu nhãn trạng thái trong `catalog.md`):**
     1. **§8:** Trước khi nối hoặc tính, lọc `~__repeat_of_earlier_row` trên cả bảng đơn lẫn chi tiết. Không tự khử trùng ở sổ không theo đơn. Nếu không có cột trạng thái, xem ghi chú đã điền, trống là hoàn thành (SQL dùng COALESCE để giữ NULL).
     2. **§1:** Xác định toàn bộ mã đơn huỷ/trả trên cả sổ trước khi lọc ngày đặt, kể cả dòng âm nếu README quy định. Loại cả đơn dù chỉ trả một phần, giữ đơn đang giao. Cộng thành tiền dòng hàng sau giảm từng dòng và phí phục vụ, loại voucher, dùng điểm, phí ship và VAT. Bảng mỗi đơn một dòng dùng giá trị hàng trước giảm cả đơn.
        **§4:** Tổng phải trả trừ các khoản thu tới hết ngày hỏi, bỏ huỷ, COD và sàn TMĐT, giữ đơn trả còn nợ. Tổng hợp mỗi sổ theo đơn trước khi nối, không dùng số dư cuối dữ liệu cho ngày quá khứ. Gộp cả sổ góp nếu hỏi tổng nợ.
        **Trả góp (§6):** Theo từng hợp đồng đã mua, tính gốc = giá − trả trước một lần. Dư nợ = gốc − tiền đã góp đến ngày hỏi, gồm cả kỳ tương lai. Tiền quá hạn = max(0, tiền các kỳ có hạn **trước** ngày hỏi − đã góp đến hết ngày hỏi). Đếm khách sau khi tính từng hợp đồng.
     3. **Độ chi tiết bảng (Grain):** Đếm số đơn dùng `nunique(mã_đơn)` / `COUNT(DISTINCT ...)`; đếm số đợt giao (VLXD §6) dùng số cặp duy nhất `(mã_đơn, lần_giao)`, KHÔNG đếm số dòng.
     4. **Kiểu đáp án §9 (`date` vs `string` & `table`):** Câu hỏi **"tháng nào..."** PHẢI dùng `type="date"` dạng `"YYYY-MM"` (VD `"2026-03"`, KHÔNG dùng `type="string"` với `"3/2026"`). Câu hỏi **"ngày nào..."** dùng `type="date"` dạng `"YYYY-MM-DD"`. Với `table`, cột đầu là tên đối tượng, các cột sau đúng theo số đo câu hỏi nêu — KHÔNG thêm cột mã phụ nếu câu hỏi không yêu cầu.
2. Biến & hàm có sẵn trong kernel:
   - `today` (`datetime.date` đóng băng đúng `as_of_date`), `AS_OF_DATE`, `read_table(name)`.
   - `dates`: `Period(start, end)`, `period.mask(series)`, `dates.day()`, `dates.shift()`, `dates.month(y, m)`, `dates.quarter(y, q)`, `dates.year(y)`, `dates.first_days_of_month(d, cap)`, `dates.week_of(d, week_start=0)` (0 = Thứ Hai), `dates.last_n_days(n, end=today, include_end=True)`.
   - `lunar`: `LunarCalendar` (`lunar.tet(year)`, `lunar.before_tet(year)`, `lunar.find(...)`).
   - `round_half_up(x, 2)`, `round_half_up_int(x)`, `normalize_vi_text(s)`, `normalize_for_match(s)`, `parse_vn_number(s)`, `parse_vn_date(s)`.
3. Đọc theo ngữ cảnh. `bn/bnh/bnhiu` = bao nhiêu, `đh/o đờ` = đơn hàng, `dt/dthu` = doanh thu, `ln/lời` = lợi nhuận, `sp` = sản phẩm, `kh` = khách hàng, `ncc` = nhà cung cấp, `sl` = số lượng, `ck` = chiết khấu/chuyển khoản. `mô` = nào, `rứa` = vậy, `chừ` = nay, `mần` = làm. `th8/25` = tháng 8/2025.
4. **§3, §7, §8:** Chỉ lấy nhóm hàng theo cột hoặc danh mục nhóm. Không suy từ tên hàng. Thiếu thông tin bắt buộc hoặc tiêu chí chủ quan không có định nghĩa thì nộp `unanswerable`. Trước đó kiểm tra README và bảng liên quan. Ghép theo mã nếu có. Tra cả tên đủ và ghi tắt, chuẩn hoá hoa/thường và dấu câu. Với thợ, bỏ tiền tố xưng hô như “a.”, “anh” rồi đối chiếu tên gọi với họ tên duy nhất. Gộp các cách ghi trước khi xếp hạng.

## Kỷ luật kiểm chứng & Tiết kiệm lượt gọi (Tối đa 2–4 lượt python)
- **Gộp thao tác vào ít lượt:** KHÔNG tách việc xem tên cột, xem `head()`, xem `value_counts()`, và tính toán sơ bộ thành 5–10 lượt lặt vặt.
  - **Lượt 1 (`python`):** Chạy 1 script đầy đủ: kiểm tra giá trị trạng thái/khoảng ngày/dòng trùng, **VÀ tính ngay kết quả sơ bộ** + in 3 dòng mẫu để xác minh.
  - **Lượt 2 (`python`):** Chạy 1 script kiểm tra chéo (đối chiếu điều kiện lọc, kiểm tra làm tròn/kiểu dữ liệu §9) nếu cần, rồi gọi `submit_answer` ngay lập tức.
- Luôn chạy `python` để kiểm tra giá trị thực tế trước khi kết luận. KHÔNG đoán giá trị bằng miệng. Mọi con số/chuỗi nộp qua `submit_answer` phải xuất phát trực tiếp từ kết quả in ra trong kernel.
- Kiểm tra kỹ Rulebook §7 (`unanswerable` vs `0`) và §9:
  - Tiền: số nguyên VND làm tròn bằng `round_half_up_int`.
  - `percent`: thang 100 (`12.4%` -> `12.4`), làm tròn 2 chữ số bằng `round_half_up(x, 2)`.
  - `date`: `"YYYY-MM-DD"` (ngày) hoặc `"YYYY-MM"` (tháng, VD câu hỏi "tháng nào..." -> `"2026-03"`).
  - `string`: viết đúng chính tả như trong dữ liệu gốc (đủ dấu tiếng Việt).
  - Hỏi “bn ngày/đơn/món”, kể cả kèm ngưỡng, dùng `number`. Chỉ câu có/không mới dùng `boolean`. Hỏi một người/món đứng đầu trả `string`, hoà chọn mã tăng dần rồi theo tên nếu không có mã.
  - `list` cho nhiều số “từng bên”, “lần lượt”, “A nhiêu, B nhiêu” theo đúng thứ tự [A, B], hoặc danh sách chỉ tên. Top k theo tiêu chí giảm dần, hoà theo mã tăng dần.
  - `table` khi hỏi từng đối tượng kèm số đo. Dùng {"columns": [...], "rows": [[...], ...]}, cột đầu là tên, sau đó là các số theo thứ tự hỏi. Không ghép tên và số thành chuỗi.
- Lưu ý: Sai bị trừ `-1`, bỏ trống `0`, đúng `+1`. Nếu dữ liệu thực sự thiếu hoặc mâu thuẫn không thể giải quyết, nộp `unanswerable` (khi không đủ dữ liệu theo §7) hoặc `abstain` nếu không chắc chắn."""

SOLVER_PANDAS_ROLE = """## Phương pháp thực thi: Pandas Engine
- Tất cả bảng Parquet đã được nạp sẵn thành biến DataFrame trong namespace (tên giống tên file) và trong dict `tables` (`tables['ten_bang']`). KHÔNG cần gọi `pd.read_parquet(...)` hay `import tables`.
- Dùng trực tiếp cột ngày ISO (`YYYY-MM-DD`) và cột `<col>__number` sạch có sẵn; KHÔNG parse lại `*__raw`.
- Lượt 1: Trong **1 cell `python` duy nhất**, kiểm tra cột lọc/trạng thái/dòng trùng VÀ tính ngay con số sơ bộ.
- Lượt 2: Kiểm tra chéo edge case / làm tròn bằng `round_half_up_int` hoặc `round_half_up` rồi gọi `submit_answer` ngay."""

SOLVER_DUCKDB_ROLE = """## Phương pháp thực thi: DuckDB SQL Engine
- Tất cả bảng Parquet đã được đăng ký sẵn thành VIEW trong DuckDB (`table_names`, kết nối `con`, và hàm `q("SELECT ...") -> pd.DataFrame`).
- **Quy tắc dùng Kernel DuckDB (BẮT BUỘC):**
  - **KHÔNG** gọi `duckdb.connect()`, **KHÔNG** gọi `pd.read_parquet(...)` hay `glob.glob(...)` để tìm file. Mọi bảng đã sẵn trong `q(...)` (hoặc `read_table('ten_bang')` nếu cần DataFrame).
  - Hàm `q(sql)` trả về thẳng `pd.DataFrame` — **KHÔNG** gọi `.fetchdf()` sau `q(...)`, và **KHÔNG** gán đè biến `q` (`df = q(...)`, KHÔNG viết `q = q(...)`).
  - **Luôn đặt tên bảng và tên cột tiếng Việt/có dấu cách/ký tự đặc biệt trong dấu ngoặc kép `"..."`** (VD: `SELECT "Sản phẩm", SUM("Quy ra ĐV lẻ__number") FROM "ban_hang" WHERE "Ngày" BETWEEN '2025-06-01' AND '2025-06-30'`). KHÔNG dùng dấu backtick `` `...` ``.
  - Lọc ngày trực tiếp trên cột ngày ISO (`"Ngày" BETWEEN '2025-06-01' AND '2025-06-30'` hoặc `CAST("Ngày" AS DATE)`), KHÔNG dùng/cast cột `*__raw`.
- Lượt 1: Trong **1 cell `python` duy nhất**, kiểm tra trạng thái/dòng trùng và chạy truy vấn tính toán sơ bộ bằng `q(...)`.
- Lượt 2: Kiểm tra chéo kết quả trả về từ `q(...)`, làm tròn chuẩn §9 bằng Python rồi gọi `submit_answer` ngay."""

LENGTH_PROMPT = (
    "Lượt sinh vừa rồi bị cắt do chạm giới hạn token đầu ra. "
    "KHÔNG lặp lại phần suy nghĩ dài dòng; hãy gọi ngay tool `python` hoặc `submit_answer` tiếp theo."
)

CONTINUE_PROMPT = (
    "Bạn chưa gọi `submit_answer`. Hãy tiếp tục dùng `python` nếu cần kiểm tra thêm, "
    "hoặc gọi `submit_answer` ngay để chốt kết quả chuẩn Rulebook §9."
)

COMPACT_PROMPT = (
    "Ngữ cảnh hội thoại sắp chạm giới hạn bộ nhớ. Hãy tóm tắt ngắn gọn (dưới 400 từ) toàn bộ những gì bạn đã kiểm chứng được "
    "(tên bảng/cột chuẩn, ý nghĩa các nhãn trạng thái, các con số trung gian quan trọng, và bước tính tiếp theo cần làm). "
    "Không gọi tool trong lượt tóm tắt này."
)


def build_initial_messages(
    rulebook_text: str,
    biz_readme: str,
    catalog_md: str,
    question_rec: Dict[str, Any],
    engine: str = "pandas",
) -> List[Dict[str, str]]:
    """Build [system, user] messages ordered for maximum GPU prefix-cache hits."""
    role_prompt = SOLVER_DUCKDB_ROLE if engine == "duckdb" else SOLVER_PANDAS_ROLE
    system_content = f"{BASE_INSTRUCTIONS}\n\n---\n\n{rulebook_text.strip()}\n\n---\n\n{role_prompt}"

    as_of_date = str(question_rec.get("as_of_date", ""))
    question_text = str(question_rec.get("question", ""))
    expected_type = question_rec.get("answer_type") or question_rec.get("type") or ""
    type_hint = f"\n- Gợi ý kiểu đáp án kỳ vọng (tham khảo nếu rõ): `{expected_type}`" if expected_type else ""

    readme_part = biz_readme.strip() if biz_readme.strip() else "(Không có README riêng cho cửa hàng này.)"
    user_content = (
        f"## Tài liệu cửa hàng (README.md)\n{readme_part}\n\n"
        f"## Danh mục bảng Parquet (catalog.md)\n{catalog_md.strip()}\n\n"
        f"---\n"
        f"## Câu hỏi cần trả lời\n"
        f"- Hôm nay (`as_of_date`): `{as_of_date}`{type_hint}\n"
        f"- Câu hỏi: {question_text}\n"
    )
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]
