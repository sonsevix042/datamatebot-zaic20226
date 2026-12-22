"""Unit & regression tests for Fuho-style lossless Parquet preprocessing."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import openpyxl
import pandas as pd

from datamate.harness.preprocess import preprocess_business


def test_preprocess_messy_xlsx_subtotals_continuation_and_43q_bool_regression(tmp_path: Path) -> None:
    biz_dir = tmp_path / "biz_test"
    biz_dir.mkdir()
    out_dir = tmp_path / "out_pq"

    # Workbook with 2 monthly sheets:
    # - Sheet1 ("T03-2025") has title row, merged-like header, Excel serial dates,
    #   dd/mm without year, continuation blank lines, arithmetic subtotal row,
    #   Vietnamese numbers ("25k", "22,000"), repeated order-level amount, and NO duplicate flag column.
    # - Sheet2 ("T04-2025") has identical schema + same order-key duplicate row -> exercises __repeat_of_earlier_row.
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "T03-2025"
    ws1.append(["SỔ BÁN HÀNG THÁNG 3"])
    ws1.append(["Mã đơn", "Ngày", "Khách hàng", "Trạng thái", "Sản phẩm", "Số lượng", "Thành tiền", "Tổng đơn"])
    ws1.append(["ORD001", 45717, "Chị Lan", "Đã hoàn thành", "Cà phê sữa + Trân châu (7.000đ)", "2 ly", "50k", "100,000"])
    ws1.append([None, None, None, None, "Bánh mì", "1 cái", "50,000", "100,000"])
    ws1.append(["ORD002", "02/03", "Anh Minh", "Đã hoàn thành", "ca phe sua", "1 ly", "22,000", "22,000"])
    # Arithmetic subtotal row (50000 + 50000 + 22000 = 122000) with blank date
    ws1.append([None, None, None, None, "Tổng cộng", None, "122,000", None])
    # Non-item fee line
    ws1.append(["ORD003", "03/03/2025", "Chị Hoa", "Đã hoàn thành", "Phí giao hàng", "1", "15,000", "15,000"])

    ws2 = wb.create_sheet("T04-2025")
    ws2.append(["Mã đơn", "Ngày", "Khách hàng", "Trạng thái", "Sản phẩm", "Số lượng", "Thành tiền", "Tổng đơn"])
    ws2.append(["ORD004", "01/04/2025", "Anh Nam", "Đã hoàn thành", "Cà phê sữa", "1 ly", "25,000", "25,000"])
    # Exact duplicate row within same order key ORD004
    ws2.append(["ORD004", "01/04/2025", "Anh Nam", "Đã hoàn thành", "Cà phê sữa", "1 ly", "25,000", "25,000"])
    # Repeated header mid-sheet
    ws2.append(["Mã đơn", "Ngày", "Khách hàng", "Trạng thái", "Sản phẩm", "Số lượng", "Thành tiền", "Tổng đơn"])

    xlsx_path = biz_dir / "SoBanHang.xlsx"
    wb.save(xlsx_path)

    # Also test a second CSV with mixed explicit boolean strings/bools across rows (Fuho 43-question bug guard)
    csv_path = biz_dir / "flags.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "flag_col"])
        w.writerow(["1", "True"])
        w.writerow(["2", ""])
        w.writerow(["3", "False"])

    # Also test a CSV with 30k-70k VND prices (must NEVER be misclassified as Excel serial dates!)
    price_csv = biz_dir / "menu_prices.csv"
    with price_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ten_mon", "Giá đơn vị", "muc_khac"])
        w.writerow(["Cà phê", "45000", "35000"])
        w.writerow(["Trà sữa", "55000", "25000"])
        w.writerow(["Nước ép", "65000", "75000"])

    rep = preprocess_business(biz_dir, out_dir)
    assert rep.catalog_path.is_file()
    assert rep.manifest_path.is_file()
    catalog_txt = rep.catalog_path.read_text(encoding="utf-8")

    # Main table & excluded table
    main_pq = out_dir / "sobanhang.parquet"
    excl_pq = out_dir / "sobanhang__excluded.parquet"
    assert main_pq.is_file()
    assert excl_pq.is_file()

    df = pd.read_parquet(main_pq)
    excl = pd.read_parquet(excl_pq)

    # 6 valid rows (4 in T03 incl. continuation line, 2 in T04); subtotal + repeated header moved to __excluded
    assert len(df) == 6
    assert len(excl) == 2

    # Check companion columns & lossless raw preservation
    assert "Ngày__raw" in df.columns
    assert df["Ngày"].tolist()[:3] == ["2025-03-01", None, "2025-03-02"]
    assert df["Ngày__filled"].tolist()[:3] == ["2025-03-01", "2025-03-01", "2025-03-02"]
    assert "Mã đơn__filled" in df.columns
    assert df["Mã đơn__filled"].iloc[1] == "ORD001"
    assert bool(df["__continuation_line"].iloc[1]) is True
    assert df["Thành tiền__number"].iloc[0] == 50000
    assert df["Số lượng__number"].iloc[0] == 2
    assert df["Số lượng__unit"].iloc[0] == "ly"
    assert df["Sản phẩm__addons"].iloc[0] == "Trân châu (7.000đ)"
    # Accent variant 'ca phe sua' unified to 'Cà phê sữa'
    assert df["Sản phẩm__base"].iloc[2] == "Cà phê sữa"
    # Duplicate row inside ORD004 flagged as strict bool
    assert df["__repeat_of_earlier_row"].dtype == bool
    assert int(df["__repeat_of_earlier_row"].sum()) == 1

    # Mixed boolean CSV must coerce to strict bool (not 'FalseFalse...')
    flags_df = pd.read_parquet(out_dir / "flags.parquet")
    assert flags_df["flag_col"].dtype == bool
    assert int(flags_df["flag_col"].sum()) == 1

    # 30k-70k VND prices must remain numeric and NOT get converted to dates or excluded
    prices_df = pd.read_parquet(out_dir / "menu_prices.parquet")
    assert len(prices_df) == 3
    assert "Giá đơn vị__raw" not in prices_df.columns
    assert prices_df["Giá đơn vị__number"].tolist() == [45000, 55000, 65000]
    assert prices_df["muc_khac__number"].tolist() == [35000, 25000, 75000]

    # PII column 'Khách hàng' must NOT expose customer names in catalog categoricals
    assert "Chị Lan" not in catalog_txt
    assert "Anh Minh" not in catalog_txt
    # Fee/order-level warnings should appear in catalog.md
    assert "Phí giao hàng" in catalog_txt
    assert "CẢNH BÁO" in catalog_txt
    # Clean ISO date & numeric column annotations must appear in catalog.md
    assert "ISO YYYY-MM-DD" in catalog_txt
    assert "KHÔNG parse `Ngày__raw`" in catalog_txt
    assert "cột số sạch" in catalog_txt


def test_preprocess_no_false_continuation_grain_and_cross_table_traps(tmp_path: Path) -> None:
    biz_dir = tmp_path / "biz_accounting"
    biz_dir.mkdir()
    out_dir = tmp_path / "out_pq"

    # 1. don_hang: every row has unique Mã chứng từ, nullable Customer ID (walk-ins), order-level discount vs line sum
    with (biz_dir / "don_hang.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Mã chứng từ", "Ngày", "Customer ID", "Tình trạng", "Trả bằng", "Tổng đơn", "Khách trả", "Còn nợ"])
        w.writerow(["ORD001", "01/05/2026", "KH01", "completed", "cash", "90000", "90000", "0"])
        w.writerow(["ORD002", "02/05/2026", "", "completed", "cash", "200000", "200000", "0"])
        w.writerow(["ORD003", "03/05/2026", "KH02", "completed", "debt", "150000", "50000", "100000"])
        w.writerow(["ORD004", "04/05/2026", "", "completed", "transfer", "80000", "80000", "0"])

    # 2. chi_tiet_don: multiple lines per order, 1 exact repeat row, line sum != Tổng đơn due to order discount
    with (biz_dir / "chi_tiet_don.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Mã đơn hàng", "No.", "Mã mặt hàng", "SoLuong", "Amount"])
        w.writerow(["ORD001", "1", "SP01", "1", "60000"])
        w.writerow(["ORD001", "2", "SP02", "1", "40000"])  # sum=100k vs Tổng đơn=90k
        w.writerow(["ORD001", "2", "SP02", "1", "40000"])  # exact repeat row
        w.writerow(["ORD002", "1", "SP01", "2", "120000"])
        w.writerow(["ORD002", "2", "SP03", "1", "90000"])  # sum=210k vs Tổng đơn=200k
        w.writerow(["ORD003", "1", "SP02", "3", "150000"])
        w.writerow(["ORD004", "1", "SP01", "1", "80000"])

    # 3. thanh_toan: payment ledger by date
    with (biz_dir / "thanh_toan.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Số CT", "Ngày thu", "Mã GD", "Giá trị", "HTTT"])
        w.writerow(["ORD001", "01/05/2026", "PAY1", "90000", "cash"])
        w.writerow(["ORD003", "05/05/2026", "PAY2", "50000", "transfer"])

    # 4. VLXD delivery batch table: 6 item rows across 3 unique (Mã đơn hàng, Lần giao) batches
    with (biz_dir / "bang_ke_giao_hang.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Ngày giao hàng", "Mã đơn hàng", "Lần giao", "Tên hàng hóa", "Số lượng giao"])
        w.writerow(["01/05/2026", "ORD001", "1", "Xi măng", "10"])
        w.writerow(["01/05/2026", "ORD001", "1", "Cát xây", "2"])
        w.writerow(["02/05/2026", "ORD001", "2", "Gạch ống", "500"])
        w.writerow(["02/05/2026", "ORD001", "2", "Đá 1x2", "3"])
        w.writerow(["03/05/2026", "ORD002", "1", "Thép phi 10", "20"])
        w.writerow(["03/05/2026", "ORD002", "1", "Kẽm buộc", "5"])

    # 5. Genuine continuation-line table where walk-in order 2 has blank customer on line 1 (must NOT leak order 1 customer!)
    with (biz_dir / "don_tiep_noi.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Mã đơn hàng", "Ngày", "Tên khách hàng", "Sản phẩm", "Thành tiền"])
        w.writerow(["D1", "01/05/2026", "Chị Lan", "Món A", "50000"])
        w.writerow(["", "", "", "Món B", "30000"])
        w.writerow(["D2", "02/05/2026", "", "Món C", "40000"])
        w.writerow(["", "", "", "Món D", "20000"])

    rep = preprocess_business(biz_dir, out_dir)
    catalog_txt = rep.catalog_path.read_text(encoding="utf-8")

    # No false continuation lines on don_hang!
    dh = pd.read_parquet(out_dir / "don_hang.parquet")
    assert int(dh["__continuation_line"].sum()) == 0
    assert "Customer ID__filled" not in dh.columns

    # Genuine continuation lines fill within order group only (walk-in D2 must stay None, not leak Chị Lan!)
    dt_df = pd.read_parquet(out_dir / "don_tiep_noi.parquet")
    assert dt_df["__continuation_line"].tolist() == [False, True, False, True]
    assert dt_df["Mã đơn hàng__filled"].tolist() == ["D1", "D1", "D2", "D2"]
    assert dt_df["Tên khách hàng__filled"].iloc[0] == "Chị Lan"
    assert dt_df["Tên khách hàng__filled"].iloc[1] == "Chị Lan"
    assert pd.isna(dt_df["Tên khách hàng__filled"].iloc[2])
    assert pd.isna(dt_df["Tên khách hàng__filled"].iloc[3])

    # Cross-table reconciliation, historical debt, repeat-row, and delivery-batch grain warnings in catalog.md
    assert "CẢNH BÁO ĐỐI CHIẾU DOANH THU" in catalog_txt
    assert "CẢNH BÁO CÔNG NỢ TẠI NGÀY QUÁ KHỨ" in catalog_txt
    assert "CẢNH BÁO DÒNG TRÙNG LỖI XUẤT FILE" in catalog_txt
    assert "CẢNH BÁO ĐỘ CHI TIẾT ĐỢT GIAO (GRAIN)" in catalog_txt
    assert "3 đợt giao duy nhất" in catalog_txt



def _process_rows(tmp_path, columns, rows):
    src = tmp_path / "src"
    src.mkdir()
    with (src / "sales.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)
    out = tmp_path / "out"
    report = preprocess_business(src, out)
    assert not report.warnings
    return pd.read_parquet(out / "sales.parquet"), report.catalog_path.read_text(encoding="utf-8")


def test_order_key_aliases_are_exact_and_stt_requires_group_evidence():
    from datamate.harness.preprocess import _detect_order_key_col

    decoys = ["Mã đơn vị", "Ngày HĐ", "Trạng thái HĐĐT", "Giảm giá bill", "Tổng số đơn", "STT"]
    df = pd.DataFrame({c: ["1", "1", "2"] for c in decoys})
    assert _detect_order_key_col(df, df.columns) is None
    for key in ["Đơn số", "Mã bill", "Bill", "HĐ", "Số đơn", "Số phiếu", "Invoice ID", "Mã hóa đơn"]:
        candidate = df.assign(**{key: ["A", "A", "B"]})
        assert _detect_order_key_col(candidate, candidate.columns) == key
    ledger = df.assign(Hàng=["B", "C", "D"], Ngày=["D", "D", "D"],
                       **{"Khách trả": [20, 20, 35], "Thành tiền": [10, 10, 35]})
    assert _detect_order_key_col(ledger, ledger.columns) == "STT"
    ledger["Khách"] = ["Anh Lộc", "ANH LOC", "Chị Hà"]
    ledger["Khách trả"] = ["20k", "20.000đ", "35k"]
    assert _detect_order_key_col(ledger, ledger.columns) == "STT"
    ledger.loc[1, "Ngày"] = "E"
    assert _detect_order_key_col(ledger, ledger.columns) is None


def test_no_id_no_dedup_or_catalog_fill(tmp_path):
    df, _ = _process_rows(tmp_path, ["Tên hàng", "ĐVT", "Số / Size", "Hãng"],
                          [["A", "kg", 1, "AB"], ["B", "kg", "", ""], ["B", "kg", "", ""]])
    assert not df["__repeat_of_earlier_row"].any()
    assert not df["__continuation_line"].any()
    assert not any(c.endswith("__filled") for c in df)


def test_repeated_id_voucher_inherits_only_order_fields(tmp_path):
    sale = ["X", "02/04/2026", "Online", "Huỷ", "A", 2, 25, "cái", 50]
    df, catalog = _process_rows(
        tmp_path, ["HĐ", "Ngày", "Kênh", "Ghi chú", "Tên hàng", "SL", "ĐG", "ĐVT", "TT"],
        [sale, sale, ["X", "", "", "", "Voucher", "", "", "", -10],
         ["Y", "03/04/2026", "Offline", "", "B", 1, 30, "kg", 30],
         ["Y", "", "", "", "Dùng 10 điểm", "", "", "", -5],
         ["", "", "", "", "", "", "", "Ghi chú: ghi tay", ""],
         ["Tong cong", "", "", "", "", "", "", "", 65]],
    )
    assert df["__repeat_of_earlier_row"].tolist() == [False, True, False, False, False]
    assert df["__continuation_line"].tolist() == [False, False, True, False, True]
    assert df.loc[2, "Ghi chú__filled"] == "Huỷ"
    assert df.loc[2, "Ngày__filled"] == "2026-04-02"
    assert pd.isna(df.loc[4, "Ghi chú__filled"])
    assert not {f"{c}__filled" for c in ("SL", "ĐG", "ĐVT", "TT", "Tên hàng")} & set(df)
    assert df.loc[2, "TT__number"] == -10 and pd.isna(df.loc[2, "SL__number"])
    assert "TRẠNG THÁI TRONG GHI CHÚ" in catalog and "Voucher" in catalog and "Dùng 10 điểm" in catalog
    assert "note_footer" in catalog and "summary_keyword_row" in catalog


def test_sparse_status_conflicts_and_sheet_boundaries():
    from datamate.harness.preprocess import _add_continuation_and_fill_columns

    data = pd.DataFrame({
        "Bill": ["A", None, "A", "B", None, None, "C", None],
        "Ghi chú": ["Huỷ", None, "xong", "cancel", None, None, None, None],
        "Tên hàng": list("abcdefgh"),
        "__source_file": ["a"] * 8, "__source_sheet": ["x"] * 5 + ["y"] * 3,
    })
    result, _ = _add_continuation_and_fill_columns(data, ["Bill", "Ghi chú", "Tên hàng"], [])
    assert pd.isna(result.loc[1, "Ghi chú__filled"])
    assert result.loc[4, "Ghi chú__filled"] == "cancel"
    assert pd.isna(result.loc[5, "Bill__filled"]) and not result.loc[5, "__continuation_line"]
    assert pd.isna(result.loc[7, "Ghi chú__filled"])


def test_header_amounts_after_dedup(tmp_path):
    df, catalog = _process_rows(
        tmp_path, ["Mã bill", "Ngày", "Giá trị hàng", "TongTien"],
        [["X", "01/01/2026", 120, 99], ["X", "01/01/2026", 120, 99], ["Y", "02/01/2026", 100, 100]],
    )
    assert int(df["__repeat_of_earlier_row"].sum()) == 1
    assert "DOANH THU VS TỔNG THANH TOÁN" in catalog and "1/2 đơn" in catalog
    assert "Giá trị hàng__number" in catalog and "TongTien__number" in catalog


def test_same_order_different_payment_times_are_not_duplicates(tmp_path):
    df, _ = _process_rows(
        tmp_path, ["Mã đơn", "Ngày thu", "Số tiền"],
        [["A", "2026-01-01 09:00", 20], ["A", "2026-01-01 10:00", 20]],
    )
    assert not df["__repeat_of_earlier_row"].any()


def test_installments_keep_payment_dates_separate(tmp_path):
    df, catalog = _process_rows(
        tmp_path, ["STT", "Ngày", "Giá", "Trả trước", "Số kỳ", "Ngày góp", "Đã góp"],
        [[1, "01/01/2026", 600, 100, 2, "02/02/2026", 250],
         [1, "", "", "", "", "02/03/2026", 250], [2, "01/03/2026", 400, 100, 3, "", ""]],
    )
    assert df.loc[1, "Ngày__filled"] == "2026-01-01"
    assert "Ngày góp__filled" not in df and "Đã góp__filled" not in df and "Giá__filled" not in df
    assert "TRẢ GÓP" in catalog
