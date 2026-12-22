"""Generate 100% synthetic, PII-free Vietnamese business demo datasets in `demo_data/`.

Contains 0% DataMate competition data and 0% real personal data, so it can safely
be committed to GitHub and used with live Chatbot demos / external APIs.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import random
import sqlite3
from pathlib import Path

_CAFE_PRODUCTS = [
    ("Cà phê sữa (M)", "Cà phê", 35000),
    ("Cà phê sữa (L)", "Cà phê", 42000),
    ("Cà phê đen (M)", "Cà phê", 29000),
    ("Trà đào cam sả (M)", "Trà", 45000),
    ("Trà sữa ô long (L)", "Trà sữa", 55000),
    ("Bánh mì pate", "Đồ ăn", 25000),
]
_PAY_METHODS = ["Tiền mặt", "Chuyển khoản", "Ví điện tử"]
_CHANNELS = ["Tại quán", "Mang về", "App giao hàng"]
_STATUSES = ["Hoàn thành", "Hoàn thành", "Hoàn thành", "Hoàn thành", "Hoàn thành", "Đã hủy", "Trả hàng"]


def _fmt_messy_price(rng: random.Random, val: int) -> str:
    style = rng.randrange(4)
    if style == 0 and val % 1000 == 0:
        return f"{val // 1000}k"
    if style == 1:
        return f"{val:,}".replace(",", ".") + "đ"
    if style == 2:
        return f"{val:,}".replace(",", " ")
    return str(val)


def _fmt_messy_date(rng: random.Random, d: dt.date) -> str:
    style = rng.randrange(3)
    if style == 0:
        return d.strftime("%d/%m/%Y")
    if style == 1:
        return f"{d.day} thg {d.month} {d.year}"
    return d.isoformat()


def build_cafe_saigon_demo(out_dir: Path, seed: int = 2026) -> None:
    rng = random.Random(seed)
    cafe_dir = out_dir / "cafe_saigon_demo"
    cafe_dir.mkdir(parents=True, exist_ok=True)

    sales_path = cafe_dir / "ban_hang_2026.csv"
    start = dt.date(2026, 1, 1)
    with sales_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Mã đơn",
                "Ngày",
                "Sản phẩm",
                "Nhóm hàng",
                "Số lượng",
                "Đơn giá",
                "Giảm giá",
                "Thành tiền",
                "Hình thức TT",
                "Kênh",
                "Trạng thái",
                "Khách hàng",
            ]
        )
        for i in range(1, 361):
            d = start + dt.timedelta(days=rng.randrange(240))
            prod, cat, unit_price = rng.choice(_CAFE_PRODUCTS)
            qty = rng.randint(1, 4)
            disc = rng.choice([0, 0, 0, 5000, 10000])
            total = max(0, qty * unit_price - disc)
            status = rng.choice(_STATUSES)
            pay = rng.choice(_PAY_METHODS)
            chan = rng.choice(_CHANNELS)
            cust = rng.choice(["Khách lẻ", "Khách lẻ", "Khách thành viên A", "Khách thành viên B", "Khách doanh nghiệp X"])
            w.writerow(
                [
                    f"CF{i:04d}",
                    _fmt_messy_date(rng, d),
                    prod,
                    cat,
                    qty,
                    _fmt_messy_price(rng, unit_price),
                    _fmt_messy_price(rng, disc) if disc else "0",
                    _fmt_messy_price(rng, total),
                    pay,
                    chan,
                    status,
                    cust,
                ]
            )

    exp_path = cafe_dir / "chi_phi_2026.csv"
    with exp_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Tháng", "Hạng mục", "Số tiền", "Ghi chú"])
        for month in range(1, 9):
            w.writerow([f"2026-{month:02d}", "Mặt bằng", _fmt_messy_price(rng, 18000000), "Tiền thuê quán"])
            w.writerow([f"2026-{month:02d}", "Nguyên liệu", _fmt_messy_price(rng, rng.randint(12, 18) * 1000000), "Cà phê, sữa, trà"])
            w.writerow([f"2026-{month:02d}", "Điện nước", _fmt_messy_price(rng, rng.randint(25, 38) * 100000), "Hóa đơn tháng"])

    (cafe_dir / "README.md").write_text(
        "# Dữ liệu demo: Quán Cà phê Sài Gòn (Synthetic — 0% PII)\n\n"
        "- `ban_hang_2026.csv`: sổ bán hàng từ 01/2026 đến 08/2026, chứa định dạng số/ngày kiểu Việt Nam (`55k`, `45.000đ`, `1 thg 6 2026`).\n"
        "- `chi_phi_2026.csv`: chi phí cố định và biến đổi theo tháng.\n"
        "- Quy ước: doanh thu chỉ tính đơn có `Trạng thái == 'Hoàn thành'`.\n",
        encoding="utf-8",
    )


def build_minimart_hanoi_demo(out_dir: Path, seed: int = 2026) -> None:
    rng = random.Random(seed + 1)
    mm_dir = out_dir / "minimart_hanoi_demo"
    mm_dir.mkdir(parents=True, exist_ok=True)
    db_path = mm_dir / "store_pos.sqlite"
    if db_path.exists():
        db_path.unlink()

    con = sqlite3.connect(db_path)
    try:
        con.executescript(
            """
            CREATE TABLE san_pham (
                ma_sp TEXT PRIMARY KEY,
                ten_sp TEXT NOT NULL,
                nhom_hang TEXT NOT NULL,
                don_vi TEXT NOT NULL,
                gia_ban INTEGER NOT NULL,
                gia_von INTEGER NOT NULL
            );
            CREATE TABLE don_hang (
                ma_don TEXT PRIMARY KEY,
                ngay_dat TEXT NOT NULL,
                kenh TEXT NOT NULL,
                phuong_thuc_tt TEXT NOT NULL,
                trang_thai TEXT NOT NULL,
                tong_thanh_toan INTEGER NOT NULL
            );
            CREATE TABLE chi_tiet_don (
                ma_don TEXT NOT NULL,
                ma_sp TEXT NOT NULL,
                so_luong INTEGER NOT NULL,
                don_gia INTEGER NOT NULL,
                thanh_tien INTEGER NOT NULL,
                gia_von INTEGER NOT NULL
            );
            CREATE TABLE chi_phi (
                thang TEXT NOT NULL,
                loai_chi_phi TEXT NOT NULL,
                so_tien INTEGER NOT NULL
            );
            """
        )

        products = [
            ("SP01", "Sữa tươi Vinamilk 1L", "Sữa & Đồ uống", "hộp", 34000, 27000),
            ("SP02", "Nước suối Lavie 500ml", "Sữa & Đồ uống", "chai", 6000, 4000),
            ("SP03", "Mì Hảo Hảo tôm chua cay", "Thực phẩm khô", "gói", 4500, 3400),
            ("SP04", "Dầu ăn Neptune 1L", "Gia vị", "chai", 58000, 46000),
            ("SP05", "Gạo ST25 túi 5kg", "Lương thực", "túi", 175000, 145000),
            ("SP06", "Nước giặt OMO 3.6kg", "Hóa phẩm", "túi", 185000, 148000),
        ]
        con.executemany("INSERT INTO san_pham VALUES (?,?,?,?,?,?)", products)

        start = dt.date(2026, 1, 1)
        orders = []
        details = []
        for idx in range(1, 301):
            oid = f"MM{idx:04d}"
            d = (start + dt.timedelta(days=rng.randrange(240))).isoformat()
            kenh = rng.choice(["Tại quầy", "Zalo", "App"])
            pay = rng.choice(["Tiền mặt", "Chuyển khoản", "Ví điện tử"])
            status = rng.choice(_STATUSES)
            n_lines = rng.randint(1, 3)
            chosen_prods = rng.sample(products, n_lines)
            order_total = 0
            for sp_id, _nm, _nh, _dv, price, cost in chosen_prods:
                qty = rng.randint(1, 4)
                line_total = qty * price
                order_total += line_total
                details.append((oid, sp_id, qty, price, line_total, cost))
            orders.append((oid, d, kenh, pay, status, order_total))

        con.executemany("INSERT INTO don_hang VALUES (?,?,?,?,?,?)", orders)
        con.executemany("INSERT INTO chi_tiet_don VALUES (?,?,?,?,?,?)", details)

        expenses = []
        for m in range(1, 9):
            ym = f"2026-{m:02d}"
            expenses.append((ym, "Thuê cửa hàng", 15000000))
            expenses.append((ym, "Nhân sự", 22000000))
            expenses.append((ym, "Điện nước & vận hành", rng.randint(30, 45) * 100000))
        con.executemany("INSERT INTO chi_phi VALUES (?,?,?)", expenses)
        con.commit()
    finally:
        con.close()

    (mm_dir / "README.md").write_text(
        "# Dữ liệu demo: Minimart Hà Nội (Synthetic SQLite — 0% PII)\n\n"
        "- `store_pos.sqlite`: 4 bảng chuẩn hóa `san_pham`, `don_hang`, `chi_tiet_don`, `chi_phi` (01/2026–08/2026).\n"
        "- Quy ước: doanh thu tính trên `don_hang` có `trang_thai = 'Hoàn thành'`.\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate clean synthetic Vietnamese demo datasets.")
    parser.add_argument("--out-dir", type=Path, default=Path("demo_data"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    build_cafe_saigon_demo(args.out_dir, seed=args.seed)
    build_minimart_hanoi_demo(args.out_dir, seed=args.seed)
    print(f"Generated clean synthetic demo datasets in {args.out_dir}")


if __name__ == "__main__":
    main()
