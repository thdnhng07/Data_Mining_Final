"""
config/sites.py — Curated 8-site subset for macro/ticker crawling.

Each SiteConfig entry resolves the sitemap URL once at module-load time
so no downstream code has to branch on the library's flat vs. nested structure.

Sitemap URL resolution:
- Flat:   SITES_CONFIG[name]["sitemap_url"]                   → cafef, cafebiz, vietstock,
                                                                  vneconomy, dddn, thoibaotaichinhvietnam
- Nested: SITES_CONFIG[name]["sitemap"]["current_url"]         → ktsg
- Dynamic monthly: build from base_url + current year-month   → baodautu
  (baodautu's current_url is an empty string in the library config)

Adding a new site is a config change here only — no code changes needed elsewhere.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SiteConfig:
    name: str           # vnstock_news site_name key
    domain: str
    sitemap_url: str    # resolved, single value ready to pass to AsyncBatchCrawler
    rss_urls: list[str] # may be empty; used by incremental crawler
    max_concurrency: int
    request_delay: float


def _resolve_sitemap(name: str) -> str:
    """
    Read the library's SITES_CONFIG and return a single, usable sitemap URL.

    Handles three patterns found in the 8-site subset:
      1. Flat key:   cfg["sitemap_url"]
      2. Nested key: cfg["sitemap"]["current_url"]  (ktsg)
      3. Empty nested + monthly pattern:             (baodautu)
         → construct https://baodautu.vn/sitemaps/news-{YYYY}-{MM}.xml
    """
    try:
        from vnstock_news.config.sites import SITES_CONFIG
        cfg = SITES_CONFIG.get(name, {})
    except ImportError:
        logger.warning("vnstock_news not available; using hardcoded sitemap URLs")
        return _HARDCODED_SITEMAPS.get(name, "")

    # Pattern 1: flat sitemap_url
    if "sitemap_url" in cfg and cfg["sitemap_url"]:
        return cfg["sitemap_url"]

    # Pattern 2 & 3: nested sitemap dict
    sitemap_block = cfg.get("sitemap", {})
    current_url = sitemap_block.get("current_url", "")
    if current_url:
        return current_url

    # Pattern 3: empty current_url — build monthly URL (baodautu)
    base_url = sitemap_block.get("base_url", "")
    if base_url:
        today = date.today()
        return f"{base_url}{today.year}-{today.month:02d}.xml"

    logger.error("Cannot resolve sitemap URL for site '%s'", name)
    return ""


def _resolve_rss(name: str) -> list[str]:
    """Return RSS URL list from library config, or [] if none."""
    try:
        from vnstock_news.config.sites import SITES_CONFIG
        cfg = SITES_CONFIG.get(name, {})
        return cfg.get("rss", {}).get("urls", [])
    except ImportError:
        return _HARDCODED_RSS.get(name, [])


# Fallback hardcoded URLs (used when vnstock_news import fails).
# Values extracted from vnstock_news v2.2.0 SITES_CONFIG.
_HARDCODED_SITEMAPS: dict[str, str] = {
    "cafef":                   "https://cafef.vn/latest-news-sitemap.xml",
    "cafebiz":                 "https://cafebiz.vn/latestnews-sitemap.xml",
    "vietstock":               "https://vietstock.vn/sitemap.xml",
    "vneconomy":               "https://vneconomy.vn/sitemap/latest-news.xml",
    "baodautu":                f"https://baodautu.vn/sitemaps/news-{date.today().year}-{date.today().month:02d}.xml",
    "ktsg":                    "https://thesaigontimes.vn/post-sitemap156.xml",
    "dddn":                    "https://diendandoanhnghiep.vn/sitemap-news.xml",
    "thoibaotaichinhvietnam":  "https://thoibaotaichinhvietnam.vn/sitemaparticles-site-1.xml",
}

_HARDCODED_RSS: dict[str, list[str]] = {
    "cafef":   [],
    "cafebiz": [
        "https://cafebiz.vn/rss/home.rss",
        "https://cafebiz.vn/rss/vi-mo.rss",
        "https://cafebiz.vn/rss/cau-chuyen-kinh-doanh.rss",
    ],
    "vietstock": [
        "https://vietstock.vn/761/kinh-te/vi-mo.rss",
        "https://vietstock.vn/768/kinh-te/kinh-te-dau-tu.rss",
        "https://vietstock.vn/772/the-gioi/tai-chinh-quoc-te.rss",
    ],
    "vneconomy": [],
    "baodautu":  [],   # RSS requires index page scraping (baodautu.vn/rssMain.html)
    "ktsg":      [],
    "dddn":      [],
    "thoibaotaichinhvietnam": ["https://thoibaotaichinhvietnam.vn/rss/home.rss"],
}

# ---------------------------------------------------------------------------
# The 8-site registry
# Per-site concurrency and delay tuned for politeness:
#   - cafef/cafebiz share VCCorp infra → run sequentially in backfill (caller's job)
#   - ktsg/baodautu are lower-traffic sites → reduce concurrency
# ---------------------------------------------------------------------------
SITES: dict[str, SiteConfig] = {
    "cafef": SiteConfig(
        name="cafef",
        domain="cafef.vn",
        sitemap_url=_resolve_sitemap("cafef"),
        rss_urls=_resolve_rss("cafef"),
        max_concurrency=5,
        request_delay=1.0,
    ),
    "cafebiz": SiteConfig(
        name="cafebiz",
        domain="cafebiz.vn",
        sitemap_url=_resolve_sitemap("cafebiz"),
        rss_urls=_resolve_rss("cafebiz"),
        max_concurrency=5,
        request_delay=1.0,
    ),
    "vietstock": SiteConfig(
        name="vietstock",
        domain="vietstock.vn",
        sitemap_url=_resolve_sitemap("vietstock"),
        rss_urls=_resolve_rss("vietstock"),
        max_concurrency=4,
        request_delay=1.0,
    ),
    "vneconomy": SiteConfig(
        name="vneconomy",
        domain="vneconomy.vn",
        sitemap_url=_resolve_sitemap("vneconomy"),
        rss_urls=_resolve_rss("vneconomy"),
        max_concurrency=4,
        request_delay=1.2,
    ),
    "baodautu": SiteConfig(
        name="baodautu",
        domain="baodautu.vn",
        sitemap_url=_resolve_sitemap("baodautu"),
        rss_urls=_resolve_rss("baodautu"),
        max_concurrency=2,
        request_delay=2.0,
    ),
    "ktsg": SiteConfig(
        name="ktsg",
        domain="thesaigontimes.vn",
        sitemap_url=_resolve_sitemap("ktsg"),
        rss_urls=_resolve_rss("ktsg"),
        max_concurrency=2,
        request_delay=2.0,
    ),
    "dddn": SiteConfig(
        name="dddn",
        domain="diendandoanhnghiep.vn",
        sitemap_url=_resolve_sitemap("dddn"),
        rss_urls=_resolve_rss("dddn"),
        max_concurrency=3,
        request_delay=1.5,
    ),
    "thoibaotaichinhvietnam": SiteConfig(
        name="thoibaotaichinhvietnam",
        domain="thoibaotaichinhvietnam.vn",
        sitemap_url=_resolve_sitemap("thoibaotaichinhvietnam"),
        rss_urls=_resolve_rss("thoibaotaichinhvietnam"),
        max_concurrency=3,
        request_delay=1.5,
    ),
}
