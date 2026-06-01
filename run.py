# import requests
# from bs4 import BeautifulSoup

# url = "https://cafef.vn/du-lieu/hose/vic-tin-tuc.chn"
# headers = {"User-Agent": "Mozilla/5.0"}

# resp = requests.get(url, headers=headers)

# print(f"Status code: {resp.status_code}")
# print(f"Final URL: {resp.url}")
# print(f"Content length: {len(resp.text)}")
# print(f"First 500 chars of HTML:\n{resp.text[:500]}")

# import requests
# from bs4 import BeautifulSoup

# url = "https://cafef.vn/du-lieu/hose/vic-tin-tuc.chn"
# headers = {"User-Agent": "Mozilla/5.0"}
# soup = BeautifulSoup(requests.get(url, headers=headers).text, "html.parser")

# # 1. Find ALL links and filter for article-looking ones
# all_links = soup.find_all("a", href=True)
# print(f"Total links on page: {len(all_links)}")

# # Filter for links that look like articles (long hrefs, not nav)
# article_links = [a for a in all_links if len(a.get("href", "")) > 20 
#                  and a.get_text(strip=True)
#                  and "cafef" not in a.get("href","")[:10]]
# print(f"\nArticle-looking links (first 10):")
# for a in article_links[:10]:
#     print(f"  href: {a['href'][:80]}")
#     print(f"  text: {a.get_text(strip=True)[:60]}")
#     print(f"  parent tag: <{a.parent.name} class='{a.parent.get('class', '')}'>")
#     print()

# # 2. Find what container elements exist — brute force
# print("=== CONTAINER CANDIDATES ===")
# for tag in soup.find_all(True):
#     classes = " ".join(tag.get("class", []))
#     if any(kw in classes.lower() for kw in ["news", "list", "item", "article", "post", "tin"]):
#         children_with_links = tag.find_all("a", href=True)
#         if len(children_with_links) > 2:
#             print(f"<{tag.name} class='{classes}'> — {len(children_with_links)} links inside")

# import requests
# from bs4 import BeautifulSoup

# url = "https://cafef.vn/du-lieu/hose/vic-tin-tuc.chn"
# soup = BeautifulSoup(requests.get(url, headers={"User-Agent": "Mozilla/5.0"}).text, "html.parser")

# # Inspect the actual structure of company-news-item
# items = soup.select("div.company-news-item")
# print(f"Total items: {len(items)}")
# print()

# for i, item in enumerate(items):
#     print(f"=== Item {i+1} ===")
#     print(item.prettify()[:800])
#     print()

# # Also check if there's a pagination element
# print("=== PAGINATION ===")
# for tag in soup.find_all(True):
#     classes = " ".join(tag.get("class", []))
#     if any(kw in classes.lower() for kw in ["pag", "page", "next", "more", "load"]):
#         print(f"<{tag.name} class='{classes}'> text='{tag.get_text(strip=True)[:50]}'")

# # Check for AJAX data attributes or API hints
# print("\n=== SCRIPT TAGS WITH API HINTS ===")
# for script in soup.find_all("script"):
#     text = script.string or ""
#     if any(kw in text for kw in ["ajax", "api", "fetch", "loadmore", "page", "tin-tuc"]):
#         print(text[:400])
#         print("---")



# import requests
# import json

# BASE = "https://cafef.vn/du-lieu/Ajax/PageNew/News.ashx"
# headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://cafef.vn/"}

# # Test different param combinations
# tests = [
#     {"symbol": "vic", "NewsType": 0, "pageIndex": 1, "pageSize": 20},
#     {"symbol": "vic", "NewsType": 0, "pageIndex": 1, "pageSize": 10},
#     {"symbol": "vic", "NewsType": 0, "page": 1, "pageSize": 20},
#     {"symbol": "vic", "NewsType": 0},  # bare minimum
# ]

# for params in tests:
#     resp = requests.get(BASE, params=params, headers=headers)
#     print(f"Params: {params}")
#     print(f"Status: {resp.status_code}")
#     print(f"Content-Type: {resp.headers.get('Content-Type', '')}")
#     print(f"First 400 chars: {resp.text[:400]}")
#     print("---")

# for page in range(1, 6):
#     resp = requests.get(BASE, 
#                         params={"symbol": "vic", "NewsType": 0, 
#                                 "pageIndex": page, "pageSize": 20},
#                         headers=headers)
#     data = resp.json()
#     print(f"Page {page}: {len(data)} items / keys: {list(data.keys()) if isinstance(data, dict) else 'list'}")

# for ticker in ["VCB", "HPG", "POW", "REE"]:  # liquid + illiquid mix
#     resp = requests.get(BASE,
#                         params={"symbol": ticker.lower(), "NewsType": 0,
#                                 "pageIndex": 1, "pageSize": 10},
#                         headers=headers)
#     try:
#         data = resp.json()
#         print(f"{ticker}: {len(data)} articles")
#     except:
#         print(f"{ticker}: not JSON — {resp.text[:100]}")


# import requests

# BASE = "https://cafef.vn/du-lieu/Ajax/PageNew/News.ashx"
# headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://cafef.vn/"}

# # 1. Inspect full structure of one response
# resp = requests.get(BASE, params={"symbol": "vic", "NewsType": 0, 
#                                    "pageIndex": 1, "pageSize": 20},
#                     headers=headers)
# data = resp.json()

# print(f"Success: {data['Success']}")
# print(f"Message: {data['Message']}")
# print(f"Articles in Data: {len(data['Data'])}")
# print()

# # Full field inspection of first article
# if data['Data']:
#     print("=== First article fields ===")
#     for k, v in data['Data'][0].items():
#         print(f"  {k}: {repr(v)[:120]}")

# # 2. Test if pageIndex actually changes results
# print("\n=== PAGINATION TEST ===")
# page1_titles = None
# for page in range(1, 6):
#     resp = requests.get(BASE, params={"symbol": "vic", "NewsType": 0,
#                                        "pageIndex": page, "pageSize": 20},
#                         headers=headers)
#     articles = resp.json()['Data']
#     titles = [a.get('Title', '')[:40] for a in articles]
    
#     if page1_titles is None:
#         page1_titles = titles
    
#     same_as_page1 = (titles == page1_titles)
#     print(f"Page {page}: {len(articles)} articles | same as page 1: {same_as_page1}")
#     if articles:
#         print(f"  First: {titles[0] if titles else 'N/A'}")

# # 3. Test NewsType values
# print("\n=== NEWS TYPE TEST ===")
# for nt in range(0, 8):
#     resp = requests.get(BASE, params={"symbol": "vic", "NewsType": nt,
#                                        "pageIndex": 1, "pageSize": 20},
#                         headers=headers)
#     try:
#         articles = resp.json()['Data']
#         print(f"NewsType={nt}: {len(articles)} articles")
#     except:
#         print(f"NewsType={nt}: failed")



# import re
# import time
# import requests
# from datetime import datetime, timezone, timedelta

# BASE = "https://cafef.vn/du-lieu/Ajax/PageNew/News.ashx"
# HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://cafef.vn/"}
# VNT = timezone(timedelta(hours=7))


# def parse_dotnet_date(raw: str) -> datetime | None:
#     m = re.search(r'/Date\((\d+)\)/', raw or "")
#     return datetime.fromtimestamp(int(m.group(1)) / 1000, tz=VNT) if m else None


# # ── Test 1: DeployDate parser ────────────────────────────────────────────────
# print("=" * 60)
# print("TEST 1 — DeployDate parser")
# print("=" * 60)

# sample = '/Date(1776828600000)/'
# parsed = parse_dotnet_date(sample)
# print(f"Input:  {sample}")
# print(f"Output: {parsed}")
# print(f"Date:   {parsed.date() if parsed else 'FAILED'}")


# # ── Test 2: NewsType overlap ─────────────────────────────────────────────────
# print("\n" + "=" * 60)
# print("TEST 2 — NewsType overlap vs NewsType=0")
# print("=" * 60)

# resp0 = requests.get(BASE, params={"symbol": "vic", "NewsType": 0,
#                                     "pageIndex": 1, "pageSize": 20},
#                      headers=HEADERS)
# urls0 = {a["LinkDetail"] for a in resp0.json()["Data"]}
# print(f"NewsType=0: {len(urls0)} articles (baseline)")

# for nt in range(1, 8):
#     time.sleep(1)
#     resp = requests.get(BASE, params={"symbol": "vic", "NewsType": nt,
#                                        "pageIndex": 1, "pageSize": 20},
#                         headers=HEADERS)
#     urls_nt = {a["LinkDetail"] for a in resp.json()["Data"]}
#     overlap = len(urls0 & urls_nt)
#     unique  = len(urls_nt - urls0)
#     print(f"NewsType={nt}: {overlap:2d} overlap | {unique:2d} unique not in type 0")


# # ── Test 3: Archive depth ────────────────────────────────────────────────────
# print("\n" + "=" * 60)
# print("TEST 3 — Archive depth (VIC, NewsType=0)")
# print("=" * 60)

# for page in range(1, 200):
#     resp = requests.get(BASE, params={"symbol": "vic", "NewsType": 0,
#                                        "pageIndex": page, "pageSize": 20},
#                         headers=HEADERS)
#     articles = resp.json().get("Data", [])

#     if not articles:
#         total = (page - 1) * 20
#         print(f"\nArchive ends at page {page - 1}")
#         print(f"Estimated total articles for VIC: ~{total}")
#         break

#     dates = [parse_dotnet_date(a.get("DeployDate", "")) for a in articles]
#     dates = [d for d in dates if d is not None]
#     oldest = min(dates).date() if dates else "unknown"
#     newest = max(dates).date() if dates else "unknown"

#     print(f"Page {page:3d}: {len(articles)} articles | {newest} → {oldest}")

#     time.sleep(1)


# import ssl
# ssl._create_default_https_context = ssl._create_unverified_context

# from vnstock import Vnstock


# try:
#     stock = Vnstock().stock(symbol=ticker, source="KBS")
#     prices = stock.quote.history(start="2022-01-01", end="2026-04-24", interval="1D")
#     print(f"{source}: SUCCESS — {len(prices)} rows")
#     print(f"  Columns: {prices.columns.tolist()}")
#     print(f"  First row: {prices.iloc[0].to_dict()}")
#     break
# except Exception as e:
#     print(f"{source}: FAILED — {e}")

# from vnstock_news.core.crawler import Crawler

# # Test more specific economic URLs
# urls_to_test = [
#     ("vnexpress", "https://vnexpress.net/kinh-doanh"),
#     ("vnexpress", "https://vnexpress.net/kinh-doanh/quoc-te"),
#     ("vnexpress", "https://vnexpress.net/kinh-doanh/vi-mo"),
# ]

# for site, url in urls_to_test:
#     crawler = Crawler(site_name=site)
#     stubs = crawler.get_articles(sitemap_url=url, limit=5)
#     print(f"\n{url}")
#     for s in stubs:
#         print(f"  {s['title'][:80]}")


# import ssl
# ssl._create_default_https_context = ssl._create_unverified_context

# from vnstock import Vnstock
# from scipy import stats

# stock = Vnstock().stock(symbol="VNINDEX", source="KBS")
# vnindex = stock.quote.history(start="2022-01-01", end="2026-04-24", interval="1D")
# vnindex["return"] = vnindex["close"].pct_change()
# vnindex["lag1"] = vnindex["return"].shift(1)
# vnindex["lag2"] = vnindex["return"].shift(2)
# vnindex["volatility_5d"] = vnindex["return"].rolling(5).std()

# print(f"VNINDEX rows: {len(vnindex)}")
# print(f"\n{'Feature':<20} {'ρ':>8} {'p-value':>10} {'verdict':>12}")
# print("-" * 55)
# for feature in ["lag1", "lag2", "volatility_5d"]:
#     clean = vnindex[["return", feature]].dropna()
#     rho, p = stats.spearmanr(clean[feature], clean["return"])
#     verdict = "SIGNAL" if abs(rho) > 0.05 and p < 0.05 else "NO SIGNAL"
#     print(f"{feature:<20} {rho:>8.3f} {p:>10.4f} {verdict:>12}")



# import ssl
# ssl._create_default_https_context = ssl._create_unverified_context

# from vnstock import Vnstock
# from scipy import stats
# import pandas as pd

# # Get foreign flow data
# stock = Vnstock().stock(symbol="VNINDEX", source="KBS")
# vnindex = stock.quote.history(start="2022-01-01", end="2026-04-24", interval="1D")
# vnindex["return"] = vnindex["close"].pct_change()
# vnindex["direction"] = (vnindex["return"] > 0).astype(int)
# vnindex["date"] = pd.to_datetime(vnindex["time"]).dt.date

# # Get foreign flow for a liquid stock as proxy
# stock_vcb = Vnstock().stock(symbol="VCB", source="KBS")
# vcb = stock_vcb.quote.history(start="2022-01-01", end="2026-04-24", interval="1D")
# print(f"VCB columns: {vcb.columns.tolist()}")

# # Check if foreign flow data exists anywhere
# print("\nChecking available data sources on stock object:")
# stock_vic = Vnstock().stock(symbol="VIC", source="KBS")
# print(dir(stock_vic))




# import ssl
# ssl._create_default_https_context = ssl._create_unverified_context

# from vnstock import Vnstock

# stock = Vnstock().stock(symbol="VCB", source="KBS")

# # Inspect trading object
# print("trading methods:", [m for m in dir(stock.trading) if not m.startswith("_")])

# # Try common method names
# for method_name in ["foreign", "foreign_trade", "foreign_flow", "history", "buy_sell"]:
#     if hasattr(stock.trading, method_name):
#         try:
#             result = getattr(stock.trading, method_name)(start="2024-01-01", end="2024-01-31")
#             print(f"\ntrading.{method_name} succeeded:")
#             print(f"  columns: {result.columns.tolist()}")
#             print(f"  first row: {result.iloc[0].to_dict()}")
#         except Exception as e:
#             print(f"trading.{method_name} failed: {e}")




# import feedparser
# import ssl
# ssl._create_default_https_context = ssl._create_unverified_context

# feeds = {
#     "vnexpress_business": "https://vnexpress.net/rss/kinh-doanh.rss",
#     "vnexpress_world":    "https://vnexpress.net/rss/the-gioi.rss",
#     "vneconomy":          "https://vneconomy.vn/rss/kinh-te.rss",
#     "cafef_market":       "https://cafef.vn/rss/thi-truong-chung-khoan.rss",
# }

# for name, url in feeds.items():
#     feed = feedparser.parse(url)
#     print(f"\n{name}: {len(feed.entries)} articles")
#     if feed.entries:
#         e = feed.entries[0]
#         print(f"  title:     {e.get('title','')[:80]}")
#         print(f"  published: {e.get('published','')}")
#         print(f"  keys:      {list(e.keys())}")



# import ssl
# import feedparser
# import pandas as pd
# from scipy import stats
# from datetime import datetime, timezone, timedelta

# ssl._create_default_https_context = ssl._create_unverified_context

# VNT = timezone(timedelta(hours=7))

# POSITIVE = {
#     "tăng", "lợi nhuận", "tăng trưởng", "vượt", "kỷ lục",
#     "mạnh", "cao", "lãi", "tốt", "phát triển", "phục hồi",
#     "tích cực", "khởi sắc", "cải thiện", "ổn định"
# }
# NEGATIVE = {
#     "giảm", "lỗ", "sụt", "rủi ro", "cảnh báo", "khó khăn",
#     "suy giảm", "thấp", "xấu", "lo ngại", "áp lực", "bất ổn",
#     "sụp đổ", "khủng hoảng", "trừng phạt", "xung đột"
# }

# def naive_sentiment(text: str) -> float:
#     words = set(str(text).lower().split())
#     pos = len(words & POSITIVE)
#     neg = len(words & NEGATIVE)
#     if pos + neg == 0:
#         return 0.0
#     return (pos - neg) / (pos + neg)

# # Pull both feeds
# feeds = {
#     "vnexpress_business": "https://vnexpress.net/rss/kinh-doanh.rss",
#     "vnexpress_world":    "https://vnexpress.net/rss/the-gioi.rss",
# }

# articles = []
# for name, url in feeds.items():
#     feed = feedparser.parse(url)
#     for e in feed.entries:
#         pub = datetime(*e.published_parsed[:6], tzinfo=timezone.utc).astimezone(VNT)
#         text = e.get("title", "") + " " + e.get("summary", "")
#         articles.append({
#             "source": name,
#             "title": e.get("title", ""),
#             "published": pub,
#             "date": pub.date(),
#             "sentiment": naive_sentiment(text),
#         })

# df_macro = pd.DataFrame(articles)
# print(f"Total macro articles: {len(df_macro)}")
# print(f"Date range: {df_macro['date'].min()} → {df_macro['date'].max()}")
# print(f"\nSample headlines:")
# for _, row in df_macro.head(5).iterrows():
#     print(f"  [{row['sentiment']:+.2f}] {row['title'][:70]}")

# daily_macro = (
#     df_macro.groupby("date")
#     .agg(macro_sentiment=("sentiment", "mean"),
#          article_count=("sentiment", "count"))
#     .reset_index()
# )
# print(f"\nUnique dates with macro news: {len(daily_macro)}")
# print(daily_macro.tail(10).to_string())


# import requests

# # CafeF macro category via the same API pattern
# macro_urls = [
#     "https://cafef.vn/vi-mo-dau-tu.chn",
#     "https://cafef.vn/tai-chinh-ngan-hang.chn",
# ]

# for url in macro_urls:
#     soup_resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
#     from bs4 import BeautifulSoup
#     soup = BeautifulSoup(soup_resp.text, "html.parser")
    
#     # Look for the same data-api-url pattern we found on ticker pages
#     boxes = soup.select("[data-api-url]")
#     print(f"\n{url}")
#     for box in boxes:
#         print(f"  data-api-url: {box.get('data-api-url')}")


import requests
from bs4 import BeautifulSoup

url = "https://cafef.vn/vi-mo-dau-tu.chn"
soup = BeautifulSoup(
    requests.get(url, headers={"User-Agent": "Mozilla/5.0"}).text, 
    "html.parser"
)

# Same discovery approach that found the ticker API
print(f"Total links: {len(soup.find_all('a', href=True))}")

print("\n=== CONTAINER CANDIDATES ===")
for tag in soup.find_all(True):
    classes = " ".join(tag.get("class", []))
    if any(kw in classes.lower() for kw in ["news", "list", "item", "article", "post", "tin"]):
        children = tag.find_all("a", href=True)
        if len(children) > 2:
            print(f"<{tag.name} class='{classes}'> — {len(children)} links")

print("\n=== DATA ATTRIBUTES ===")
for tag in soup.find_all(True):
    for attr in tag.attrs:
        if "api" in attr.lower() or "url" in attr.lower() or "src" in attr.lower():
            if "cafef" in str(tag.attrs[attr]) or "ajax" in str(tag.attrs[attr]).lower():
                print(f"<{tag.name} {attr}='{tag.attrs[attr]}'>")

print("\n=== SCRIPT API HINTS ===")
for script in soup.find_all("script"):
    text = script.string or ""
    if any(kw in text.lower() for kw in ["ajax", "api", "ashx", "json"]):
        print(text[:300])
        print("---")