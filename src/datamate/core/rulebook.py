"""Selective Rulebook parser and router for DataMate splits (train / public / private)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

_H2_RE = re.compile(r"^##\s+(\d+)\.\s+(.+?)\s*$")
_H3_RE = re.compile(r"^###\s+(.+?)\s*$")

COMPACT_FORMAT_SPEC = """## 9. Đáp án & Format tóm tắt (BẮT BUỘC)
- Chỉ trả về giá trị thuần, không kèm đơn vị hay ký hiệu %:
  - `number`: JSON int/float (tiền làm tròn về đồng bằng `round_half_up_int`, không dấu chấm/phẩy nghìn).
  - `percent`: JSON int/float theo thang 100 (12.4% -> `12.4`, KHÔNG dùng `0.124`, làm tròn 2 chữ số thập phân bằng `round_half_up`).
  - `date`: `"YYYY-MM-DD"` hoặc `"YYYY-MM"` nếu câu hỏi theo tháng.
  - `boolean`: `true` / `false`.
  - `string`: tên chính xác như trong dữ liệu (đủ dấu tiếng Việt).
  - `list`: mảng JSON có thứ tự (`["A"]` hoặc `[3, 10]`). Bằng nhau xếp theo mã tăng dần (không có mã thì theo tên).
  - `table`: `{"columns": [...], "rows": [[...], ...]}` (cột đầu là tên đối tượng, các cột sau theo đúng thứ tự câu hỏi nêu, ô số là JSON number).
  - `unanswerable`: nếu thiếu dữ liệu hoặc kỳ nằm hoàn toàn ngoài khoảng ngày của shop (`ANSWER_TYPE = "unanswerable"`, `ANSWER = None`, `REASON = "..."`).
"""


# Strong industry signals matched at BUSINESS level against README + file/table/column names.
# (Generic words such as "ly", "đá", "lô" are deliberately excluded to avoid false positives.)
STRONG_INDUSTRY_HINTS: Dict[str, List[str]] = {
    "Cà phê": ["cà phê", "ca phe", "cafe", "coffee", "trà sữa", "tra sua", "topping", "(m)", "(l)"],
    "Nhà thuốc": ["nhà thuốc", "nha thuoc", "hoạt chất", "hoat chat", "kê đơn", "ke don", "hạn dùng", "han dung", "thong_tin_thuoc", "thuốc"],
    "Vật liệu xây dựng": ["vật liệu xây dựng", "vlxd", "xi măng", "xi mang", "gạch", "đợt giao", "giao nhiều đợt", "dot giao"],
    "Mẹ và bé": ["mẹ và bé", "me va be", "bỉm", "tã ", "voucher", "điểm thành viên", "tên bé", "ten be", "ngày đăng ký"],
    "Sửa xe": ["sửa xe", "sua xe", "biển số", "bien so", "lượt xe", "phiếu bảo hành", "thợ", "dòng xe"],
    "Cửa hàng điện thoại": ["điện thoại", "dien thoai", "imei", "thu máy cũ", "máy cũ", "trả góp", "tra gop", "dòng máy"],
}

GENERAL_SECTION_IDS = ("1", "2", "3", "4", "5", "7", "8", "10")


@dataclass
class RulebookIndex:
    """Structured representation of a split's rulebook.md."""

    source_path: Path
    preamble: str
    sections: Dict[str, str] = field(default_factory=dict)
    section_titles: Dict[str, str] = field(default_factory=dict)
    industry_sections: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: Path) -> "RulebookIndex":
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()

        preamble_lines: List[str] = []
        sections_lines: Dict[str, List[str]] = {}
        section_titles: Dict[str, str] = {}
        industry_lines: Dict[str, List[str]] = {}

        current_sec: str | None = None
        current_ind: str | None = None

        for line in lines:
            m2 = _H2_RE.match(line)
            if m2:
                current_sec = m2.group(1)
                section_titles[current_sec] = m2.group(2).strip()
                sections_lines[current_sec] = [line]
                current_ind = None
                continue

            if current_sec == "6":
                m3 = _H3_RE.match(line)
                if m3:
                    current_ind = m3.group(1).strip()
                    industry_lines[current_ind] = [line]
                    continue

            if current_sec is None:
                preamble_lines.append(line)
            elif current_sec == "6" and current_ind is not None:
                industry_lines[current_ind].append(line)
            else:
                sections_lines[current_sec].append(line)

        return cls(
            source_path=path,
            preamble="\n".join(preamble_lines).strip(),
            sections={k: "\n".join(v).strip() for k, v in sections_lines.items()},
            section_titles=section_titles,
            industry_sections={k: "\n".join(v).strip() for k, v in industry_lines.items()},
        )

    def _match_industries(self, combined_text: str) -> List[str]:
        low = combined_text.lower()
        hints: Dict[str, List[str]] = {
            "Cà phê": ["cà phê", "ca phe", "trà sữa", "tra sua", "size m", "size l", "topping", "ly", "quán"],
            "Nhà thuốc": ["nhà thuốc", "nha thuoc", "thuốc", "hoạt chất", "kê đơn", "hạn dùng", "hết hạn", "lô", "danh mục thuốc"],
            "Vật liệu xây dựng": ["vật liệu xây dựng", "vlxd", "xi măng", "gạch", "đợt giao", "giao nhiều đợt", "cát", "đá"],
            "Mẹ và bé": ["mẹ và bé", "me va be", "bỉm", "tã", "sữa", "size bỉm", "voucher", "điểm thành viên", "khách thành viên"],
            "Sửa xe": ["sửa xe", "sua xe", "lượt xe", "thợ", "biển số", "bảo hành", "nhớt", "ruột", "sửa điện", "dòng xe"],
            "Cửa hàng điện thoại": ["điện thoại", "dien thoai", "thu máy cũ", "máy cũ", "trả góp", "imei", "gb", "iphone", "dòng máy", "bảo hành"],
        }
        matched: List[str] = []
        for ind_name in self.industry_sections:
            ind_low = ind_name.lower()
            words = [w for w in re.findall(r"\w+", ind_low) if len(w) >= 2]
            extra = hints.get(ind_name, [])
            if ind_low in low or any(kw in low for kw in extra) or (words and all(w in low for w in words)):
                matched.append(ind_name)
        return matched

    # ------------------------------------------------------------------
    # Prefix-cache optimised API (plan v2): [general rules] -> [industry + schema] -> [question]
    # ------------------------------------------------------------------
    def get_general_rules(self, include_format_spec: bool = True) -> str:
        """Preamble + ALL general sections + compact §9. Identical for every business/question of a split."""
        parts: List[str] = []
        if self.preamble:
            parts.append(self.preamble)
        for sec_id in GENERAL_SECTION_IDS:
            if sec_id in self.sections:
                parts.append(self.sections[sec_id])
        if include_format_spec:
            parts.append(COMPACT_FORMAT_SPEC.strip())
        return "\n\n".join(parts)

    def get_business_industry_rules(self, readme_text: str = "", schema_text: str = "") -> str:
        """Industry subsections of §6 selected once per business (constant across its questions)."""
        haystack = f"{readme_text}\n{schema_text}".lower()
        matched: List[str] = []
        for ind_name in self.industry_sections:
            ind_low = ind_name.lower()
            hints = STRONG_INDUSTRY_HINTS.get(ind_name, [])
            if ind_low in haystack or any(h in haystack for h in hints):
                matched.append(ind_name)
        if not matched:
            return ""
        block = ["## 6. Luật theo ngành (áp dụng cho shop này; khác luật chung thì theo luật ngành)"]
        for ind_name in matched:
            block.append(self.industry_sections[ind_name])
        return "\n".join(block)

    def select_relevant_rules(
        self,
        question: str,
        readme_text: str = "",
        max_chars: int = 7500,
    ) -> str:
        """Select core rules + task-specific sections + matching industry rules within budget."""
        combined = f"{question}\n{readme_text}".lower()
        chosen_parts: List[str] = []

        if self.preamble:
            chosen_parts.append(self.preamble)

        # Always include 1 (Orders/Revenue), 2 (Time), 7 (Unanswerable), 8 (File conventions)
        for sec_id in ("1", "2"):
            if sec_id in self.sections:
                chosen_parts.append(self.sections[sec_id])

        # Conditionally include 3 (Ranking), 4 (Debt), 5 (Inventory/Import/COGS)
        if any(w in combined for w in ["chạy", "nhiều nhất", "top", "xếp hạng", "khách", "nhân viên", "thợ", "trung bình", "cao điểm", "đắt khách", "ưa chuộng", "giỏi nhất", "sộp", "trung thành", "đổi ý", "mặt hàng", "nhóm hàng", "ưa thích"]):
            if "3" in self.sections:
                chosen_parts.append(self.sections["3"])

        if any(w in combined for w in ["nợ", "no ", "công nợ", "thu nợ", "trả nợ", "tuổi nợ", "trả góp", "quá hạn", "mua chịu", "chưa trả"]):
            if "4" in self.sections:
                chosen_parts.append(self.sections["4"])

        if any(w in combined for w in ["tồn", "kho", "nhập", "ncc", "nhà cung cấp", "lãi", "giá vốn", "lời", "chi phí", "ế", "hết hàng", "cháy hàng", "tăng giá", "giá bán", "đơn vị lớn", "lẻ"]):
            if "5" in self.sections:
                chosen_parts.append(self.sections["5"])

        # Industry rules (section 6)
        matched_inds = self._match_industries(f"{question}\n{readme_text}")
        if matched_inds:
            ind_block = ["## 6. Theo ngành (áp dụng cho shop này)"]
            for ind_name in matched_inds:
                ind_block.append(self.industry_sections[ind_name])
            chosen_parts.append("\n".join(ind_block))

        for sec_id in ("7", "8", "10"):
            if sec_id in self.sections:
                chosen_parts.append(self.sections[sec_id])

        chosen_parts.append(COMPACT_FORMAT_SPEC.strip())

        out = "\n\n".join(chosen_parts)
        if len(out) <= max_chars:
            return out

        # Trim non-critical verbose sections if slightly over budget, keeping format & preamble
        return out[: max_chars - 30].rstrip() + "\n...[truncated]..."
