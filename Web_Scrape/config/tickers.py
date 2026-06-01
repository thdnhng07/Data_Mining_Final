"""
config/tickers.py — VN30 ticker whitelist + company aliases.

Scope: VN30 only (30 most liquid HOSE stocks).
All entries are HOSE-listed. No HNX/UPCOM coverage by design.

Aliases are used for substring matching when the ticker symbol itself
doesn't appear in the article text (e.g. "Vietcombank" → VCB).

To update: edit this file manually. VN30 composition changes ~2×/year
(HOSE reviews in January and July). Check the current basket at:
  https://www.hsx.vn/Modules/Listed/Web/StockIndex
"""

# Type alias
TickerWhitelist = dict[str, dict]

TICKERS: TickerWhitelist = {
    "VCB": {"exchange": "HOSE", "aliases": ["Vietcombank", "Ngân hàng Ngoại thương"]},
    "BID": {"exchange": "HOSE", "aliases": ["BIDV", "Ngân hàng Đầu tư và Phát triển"]},
    "CTG": {"exchange": "HOSE", "aliases": ["VietinBank", "Ngân hàng Công thương"]},
    "VIC": {"exchange": "HOSE", "aliases": ["Vingroup", "Tập đoàn Vingroup"]},
    "VHM": {"exchange": "HOSE", "aliases": ["Vinhomes"]},
    "VNM": {"exchange": "HOSE", "aliases": ["Vinamilk", "Công ty sữa Việt Nam"]},
    "HPG": {"exchange": "HOSE", "aliases": ["Hòa Phát", "Hoa Phat", "Tập đoàn Hòa Phát"]},
    "TCB": {"exchange": "HOSE", "aliases": ["Techcombank", "Ngân hàng Kỹ thương"]},
    "VPB": {"exchange": "HOSE", "aliases": ["VPBank", "Ngân hàng Việt Nam Thịnh Vượng"]},
    "MBB": {"exchange": "HOSE", "aliases": ["MB Bank", "MBBank", "Ngân hàng Quân đội"]},
    "MSN": {"exchange": "HOSE", "aliases": ["Masan", "Tập đoàn Masan"]},
    "MWG": {"exchange": "HOSE", "aliases": ["Thế Giới Di Động", "The Gioi Di Dong"]},
    "FPT": {"exchange": "HOSE", "aliases": ["FPT Corp", "Tập đoàn FPT"]},
    "GVR": {"exchange": "HOSE", "aliases": ["Cao su Việt Nam", "VRG"]},
    "SAB": {"exchange": "HOSE", "aliases": ["Sabeco", "Bia Sài Gòn", "Tổng công ty Bia Sài Gòn"]},
    "VRE": {"exchange": "HOSE", "aliases": ["Vincom Retail"]},
    "BCM": {"exchange": "HOSE", "aliases": ["Becamex", "Bình Dương"]},
    "SSI": {"exchange": "HOSE", "aliases": ["Chứng khoán SSI", "SSI Securities"]},
    "HDB": {"exchange": "HOSE", "aliases": ["HDBank", "Ngân hàng Phát triển TP.HCM"]},
    "VIB": {"exchange": "HOSE", "aliases": ["Ngân hàng Quốc tế", "VIB Bank"]},
    "PDR": {"exchange": "HOSE", "aliases": ["Phát Đạt", "Bất động sản Phát Đạt"]},
    "SHB": {"exchange": "HOSE", "aliases": ["Ngân hàng Sài Gòn - Hà Nội", "SHB Bank"]},
    "STB": {"exchange": "HOSE", "aliases": ["Sacombank", "Ngân hàng Sài Gòn Thương Tín"]},
    "EIB": {"exchange": "HOSE", "aliases": ["Eximbank", "Ngân hàng Xuất Nhập khẩu"]},
    "KDH": {"exchange": "HOSE", "aliases": ["Khang Điền", "Nhà Khang Điền"]},
    "NVL": {"exchange": "HOSE", "aliases": ["Novaland", "Nova Land"]},
    "PLX": {"exchange": "HOSE", "aliases": ["Petrolimex", "Xăng dầu Việt Nam"]},
    "POW": {"exchange": "HOSE", "aliases": ["PV Power", "Điện lực Dầu khí"]},
    "REE": {"exchange": "HOSE", "aliases": ["Cơ điện lạnh REE", "REE Corp"]},
    "TPB": {"exchange": "HOSE", "aliases": ["TPBank", "Ngân hàng Tiên Phong"]},
}
