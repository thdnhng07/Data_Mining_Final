"""
config/macro_keywords.py — Macro topic → keyword/regex mapping.

Keys are the canonical topic identifiers written to articles.macro_topics.
Values are lists of strings to search (case-insensitive, Unicode-NFC normalized).

Limitations (documented):
- Keyword matching misses paraphrase. "Chính sách tiền tệ thắt chặt" does not
  match "interest_rate" unless added here. Semantic matching is the NLP pipeline's job.
- Some sources strip diacritics. The classifier normalizes to NFC and also offers a
  tone-stripped fallback, but tone-stripped matches carry lower confidence at the
  article level (not exposed here — all keywords treated equally within a topic).
"""

MACRO_TOPICS: dict[str, list[str]] = {
    "interest_rate": [
        "lãi suất", "lãi suất cơ bản", "lãi suất điều hành",
        "rate cut", "rate hike", "interest rate", "lãi suất tái cấp vốn",
        "lãi suất chiết khấu",
    ],
    "exchange_rate": [
        "tỷ giá", "tỷ giá USD", "USD/VND", "VND/USD", "tỷ giá trung tâm",
        "tỷ giá tham chiếu", "ngoại tệ", "tỷ giá hối đoái",
    ],
    "inflation": [
        "lạm phát", "inflation", "CPI", "chỉ số giá tiêu dùng",
        "giảm phát", "deflation", "chỉ số giá sản xuất", "PPI",
    ],
    "fed": [
        "Fed", "FED", "Cục Dự trữ Liên bang", "Federal Reserve",
        "FOMC", "Jerome Powell", "Powell", "dot plot",
    ],
    "sbv": [
        "NHNN", "Ngân hàng Nhà nước", "State Bank of Vietnam",
        "Ngân hàng Nhà nước Việt Nam", "thống đốc ngân hàng",
    ],
    "gdp": [
        "GDP", "tăng trưởng kinh tế", "tăng trưởng GDP",
        "tổng sản phẩm quốc nội", "gross domestic product",
        "tăng trưởng quý", "tăng trưởng năm",
    ],
    "fdi": [
        "FDI", "đầu tư nước ngoài", "vốn ngoại", "vốn FDI",
        "đầu tư trực tiếp nước ngoài", "foreign direct investment",
        "vốn đầu tư nước ngoài",
    ],
    "bonds": [
        "trái phiếu chính phủ", "trái phiếu doanh nghiệp",
        "government bond", "corporate bond", "yield", "lợi suất trái phiếu",
        "phát hành trái phiếu", "thị trường trái phiếu",
    ],
    "trade": [
        "xuất khẩu", "nhập khẩu", "thâm hụt thương mại", "trade deficit",
        "thặng dư thương mại", "trade surplus", "cán cân thương mại",
        "kim ngạch xuất khẩu", "kim ngạch nhập khẩu",
    ],
    "fiscal_policy": [
        "ngân sách nhà nước", "thâm hụt ngân sách", "fiscal deficit",
        "chi ngân sách", "thu ngân sách", "trái phiếu kho bạc",
        "kích thích tài khóa", "fiscal stimulus",
    ],
    "monetary_policy": [
        "chính sách tiền tệ", "monetary policy", "thắt chặt tiền tệ",
        "nới lỏng tiền tệ", "quantitative easing", "QE",
        "cung tiền", "M2", "thanh khoản hệ thống",
    ],
    "stock_market": [
        "VN-Index", "VNIndex", "HNX-Index", "thị trường chứng khoán",
        "chứng khoán Việt Nam", "HOSE", "sàn chứng khoán",
        "phiên giao dịch", "điểm số thị trường",
    ],
    "real_estate": [
        "bất động sản", "thị trường nhà đất", "giá nhà", "giá đất",
        "tín dụng bất động sản", "phân khúc bất động sản",
    ],
    "banking": [
        "ngân hàng thương mại", "tín dụng", "nợ xấu", "NPL",
        "CAR", "Basel", "thanh khoản ngân hàng", "hệ số an toàn vốn",
        "room tín dụng", "hạn mức tín dụng",
    ],
    "commodities": [
        "dầu thô", "crude oil", "vàng", "gold", "đồng", "copper",
        "thép", "steel", "nguyên liệu", "hàng hóa cơ bản",
        "giá dầu", "OPEC",
    ],
    "global_macro": [
        "kinh tế thế giới", "global economy", "suy thoái", "recession",
        "kinh tế Mỹ", "kinh tế Trung Quốc", "kinh tế EU",
        "IMF", "World Bank", "WTO", "G7", "G20",
    ],
    "tariffs_trade_war": [
        "thuế quan", "tariff", "chiến tranh thương mại", "trade war",
        "trừng phạt thương mại", "hàng rào thương mại", "protectionism",
        "bảo hộ mậu dịch",
    ],
}
