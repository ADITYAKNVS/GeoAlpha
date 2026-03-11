import streamlit as st
import yfinance as yf
import requests
import plotly.graph_objects as go
import logging
import json
import re
from html import escape
from groq import Groq
from google import genai as google_genai
from datetime import datetime, timezone
from pathlib import Path
import pytz
import streamlit.components.v1 as components

# ── Local ML modules ──
from sentiment_engine import SentimentEngine
from technical_guardrails import (
    TechnicalGuardrails,
    SECTOR_TICKERS,
    STOCK_PICK_REASONS,
)
from signal_combiner import HybridSignalCombiner
from analysis_writer import (
    render_sector_report,
    render_stock_report,
    sector_writer_prompts,
    stock_writer_prompts,
    validate_sector_report,
    validate_stock_report,
)

# ── API Keys (loaded from .env — never hardcode secrets!) ──
import os
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger(__name__)

FINNHUB_API_KEY = os.environ.get("FINNHUB_API_KEY", "")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
NEWSDATA_API_KEY = os.environ.get("NEWSDATA_API_KEY", "")
MARKETAUX_API_KEY = os.environ.get("MARKETAUX_API_KEY", "")
GNEWS_API_KEY = os.environ.get("GNEWS_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

client = Groq(api_key=GROQ_API_KEY)
gemini_client = google_genai.Client(api_key=GEMINI_API_KEY)

# ── ML Engine Singletons (cached) ──
@st.cache_resource
def load_sentiment_engine_v2():
    return SentimentEngine()

@st.cache_resource
def load_technical_guardrails():
    return TechnicalGuardrails()

@st.cache_resource
def load_signal_combiner():
    return HybridSignalCombiner()

# ── Page Config ──
st.set_page_config(page_title="GeoAlpha — Hybrid Market Intelligence", page_icon="🌍", layout="wide")

# ── DARK THEME CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

:root {
    --bg-primary: #0a0a0f;
    --bg-secondary: #12121a;
    --bg-card: rgba(20, 20, 35, 0.8);
    --border-glass: rgba(255, 255, 255, 0.06);
    --text-primary: #e8e8f0;
    --text-secondary: #8888a0;
    --accent-green: #00e676;
    --accent-red: #ff1744;
    --accent-yellow: #ffab00;
    --accent-blue: #2979ff;
    --accent-purple: #7c4dff;
    --glow-green: rgba(0, 230, 118, 0.3);
    --glow-red: rgba(255, 23, 68, 0.3);
    --glow-yellow: rgba(255, 171, 0, 0.3);
}

.stApp {
    background: linear-gradient(135deg, var(--bg-primary) 0%, #0d0d1a 50%, var(--bg-primary) 100%) !important;
    font-family: 'Inter', sans-serif !important;
    color: var(--text-primary) !important;
}

header[data-testid="stHeader"] { background: transparent !important; }
.block-container { padding-top: 2rem; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0f1a 0%, #141428 100%) !important;
    border-right: 1px solid var(--border-glass);
}
section[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

/* Glassmorphic Cards */
.glass-card {
    background: var(--bg-card);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid var(--border-glass);
    border-radius: 16px;
    padding: 20px;
    margin: 8px 0;
    transition: transform 0.2s ease, box-shadow 0.3s ease;
}
.glass-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
}

/* Signal Cards */
.signal-card-invest {
    background: linear-gradient(135deg, rgba(0,230,118,0.08), rgba(0,230,118,0.02));
    border: 1px solid rgba(0,230,118,0.2);
    border-radius: 16px;
    padding: 20px;
    margin: 8px 0;
    box-shadow: 0 0 20px var(--glow-green);
}
.signal-card-hold {
    background: linear-gradient(135deg, rgba(255,171,0,0.08), rgba(255,171,0,0.02));
    border: 1px solid rgba(255,171,0,0.2);
    border-radius: 16px;
    padding: 20px;
    margin: 8px 0;
    box-shadow: 0 0 20px var(--glow-yellow);
}
.signal-card-avoid {
    background: linear-gradient(135deg, rgba(255,23,68,0.08), rgba(255,23,68,0.02));
    border: 1px solid rgba(255,23,68,0.2);
    border-radius: 16px;
    padding: 20px;
    margin: 8px 0;
    box-shadow: 0 0 20px var(--glow-red);
}

/* Metric Styles */
.metric-box {
    background: var(--bg-card);
    backdrop-filter: blur(16px);
    border: 1px solid var(--border-glass);
    border-radius: 14px;
    padding: 16px;
    text-align: center;
}
.metric-label { font-size: 12px; color: var(--text-secondary); font-weight: 500; letter-spacing: 0.5px; text-transform: uppercase; }
.metric-value { font-size: 24px; font-weight: 700; color: var(--text-primary); margin: 6px 0; }
.metric-delta-up { color: var(--accent-green); font-size: 13px; font-weight: 600; }
.metric-delta-down { color: var(--accent-red); font-size: 13px; font-weight: 600; }

/* Confidence Bar */
.conf-bar-bg { background: rgba(255,255,255,0.05); border-radius: 8px; height: 8px; overflow: hidden; }
.conf-bar-fill { height: 100%; border-radius: 8px; transition: width 0.8s ease; }

/* Fear & Greed Gauge */
.fg-gauge { text-align: center; padding: 20px; }
.fg-score { font-size: 64px; font-weight: 800; margin: 10px 0; }
.fg-label { font-size: 18px; font-weight: 600; letter-spacing: 1px; }

/* Pulse animation */
@keyframes pulse-green { 0%, 100% { box-shadow: 0 0 10px var(--glow-green); } 50% { box-shadow: 0 0 30px var(--glow-green); } }
@keyframes pulse-red { 0%, 100% { box-shadow: 0 0 10px var(--glow-red); } 50% { box-shadow: 0 0 30px var(--glow-red); } }
.crash-warning { animation: pulse-red 2s infinite; }
.rally-alert { animation: pulse-green 2s infinite; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 3px; }

/* Dividers */
hr { border-color: var(--border-glass) !important; }

/* Streamlit overrides */
.stMetric label, .stMetric [data-testid="stMetricValue"] { color: var(--text-primary) !important; }
.stMarkdown, .stMarkdown p, .stMarkdown li { color: var(--text-primary) !important; }
div[data-testid="stExpander"] { background: var(--bg-card); border: 1px solid var(--border-glass); border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

# ── Logo loading ──
import base64, os as _os
_logo_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "geoalpha_logo.png")
_logo_b64 = ""
_header_logo = '<span style="font-size:50px;margin-right:10px;">🌍</span>'

if _os.path.exists(_logo_path):
    with open(_logo_path, "rb") as _f:
        _logo_b64 = base64.b64encode(_f.read()).decode()
    _header_logo = f'<img src="data:image/png;base64,{_logo_b64}" style="width:60px;height:60px;border-radius:14px;margin-right:14px;vertical-align:middle;">'

st.markdown(f"""
<div style="text-align:center; padding: 10px 0 5px;">
    <div style="display:inline-flex;align-items:center;justify-content:center;">
        {_header_logo}
        <div style="text-align:left;">
            <h1 style="font-size:42px; font-weight:800; background: linear-gradient(135deg, #7c4dff, #2979ff, #00e676); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin:0;">GeoAlpha</h1>
        </div>
    </div>
    <p style="color: var(--text-secondary); font-size: 15px; margin-top:4px;">Hybrid ML + Technical Analysis • FinBERT NLP Engine • Real-time Intelligence</p>
</div>
""", unsafe_allow_html=True)
st.divider()

# ── Sidebar ──
_sidebar_logo_html = f'<img src="data:image/png;base64,{_logo_b64}" style="width:36px;height:36px;border-radius:8px;vertical-align:middle;margin-right:8px;">' if _logo_b64 else '🌍'
st.sidebar.markdown(f'{_sidebar_logo_html} <span style="font-size:18px;font-weight:700;vertical-align:middle;">GeoAlpha</span>', unsafe_allow_html=True)
st.sidebar.markdown("### Select Sectors")
all_sectors = {
    "💻 IT": "IT", "⛽ Oil & Gas": "Oil & Gas", "🏦 Banking": "Banking",
    "🛒 FMCG": "FMCG", "⚙️ Metals": "Metals", "💊 Pharma": "Pharma",
    "🏗️ Infrastructure": "Infrastructure", "🥇 Gold": "Gold"
}
selected = [v for l, v in all_sectors.items() if st.sidebar.checkbox(l, value=False)]

available_stock_spotlights = []
for sector in selected:
    for ticker in SECTOR_TICKERS.get(sector, []):
        stock_name = STOCK_PICK_REASONS.get(ticker, {}).get("name", ticker.replace(".NS", ""))
        available_stock_spotlights.append((f"{stock_name} ({ticker})", sector, ticker))

st.sidebar.divider()
st.sidebar.markdown("### News Display")
show_global = st.sidebar.checkbox("🌐 Show Global News", value=True)
show_indian = st.sidebar.checkbox("📰 Show Indian News", value=True)

st.sidebar.divider()
st.sidebar.markdown("### Analysis Depth")
deep_dive = st.sidebar.checkbox("🔬 Deep Dive Mode", value=False)
st.sidebar.caption("Institutional-grade report with Gemini 2.5 Flash")

st.sidebar.divider()
st.sidebar.markdown("### Stock Spotlight")
stock_spotlight_options = ["None"] + [label for label, _, _ in available_stock_spotlights]
selected_stock_label = st.sidebar.selectbox("Explain one stock in detail", stock_spotlight_options, index=0)
selected_stock = next(
    ((sector, ticker) for label, sector, ticker in available_stock_spotlights if label == selected_stock_label),
    None,
)

st.sidebar.divider()
st.sidebar.markdown("### Memory Manager")
if st.sidebar.button("🧹 Clear cache & Reload", width="stretch"):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.rerun()

st.sidebar.divider()
generate = st.sidebar.button("🔍 Generate Report", width="stretch")


def log_fetch_warning(context, exc):
    logger.warning("%s failed: %s", context, exc)


def canonicalize_headline(text):
    normalized = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    normalized = re.sub(r"\b(reuters|bloomberg|cnbc|marketaux|gnews|finnhub|newsdata)\b", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    tokens = normalized.split()
    return " ".join(tokens[:12])


def normalize_article(headline, summary="", url="", image="", source="", published_at="", bucket="sectoral"):
    return {
        "headline": (headline or "").strip(),
        "summary": (summary or "").strip(),
        "url": url or "",
        "image": image or "",
        "source": source or "",
        "published_at": published_at or "",
        "bucket": bucket or "sectoral",
    }


def append_article(target, seen, article):
    headline = article.get("headline", "").strip()
    canonical = canonicalize_headline(headline)
    if not headline or canonical in seen:
        return
    seen.add(canonical)
    target.append(article)


def classify_news_bucket(headline, summary=""):
    text = f"{headline} {summary}".lower()
    global_macro_keywords = [
        "war", "sanction", "opec", "crude", "fed", "bond yield", "dollar",
        "china", "global", "nasdaq", "geopolitical", "tariff", "export"
    ]
    regulatory_keywords = [
        "rbi", "policy", "regulation", "regulatory", "usfda", "approval",
        "government", "cabinet", "ministry", "tax", "duty", "tender", "order"
    ]

    if any(keyword in text for keyword in global_macro_keywords):
        return "global_macro"
    if any(keyword in text for keyword in regulatory_keywords):
        return "regulatory"
    return "sectoral"


def fetch_marketaux_articles(search_query, limit=5, countries=None):
    articles = []
    params = {
        "api_token": MARKETAUX_API_KEY,
        "search": search_query,
        "language": "en",
        "limit": limit,
        "filter_entities": "true",
    }
    if countries:
        params["countries"] = countries

    try:
        response = requests.get(
            "https://api.marketaux.com/v1/news/all",
            params=params,
            timeout=8,
        )
        response.raise_for_status()
        for article in response.json().get("data", []):
            headline = article.get("title", "")
            summary = article.get("description", "")
            articles.append(
                normalize_article(
                    headline=headline,
                    summary=summary,
                    url=article.get("url", ""),
                    image=article.get("image_url", ""),
                    source="MarketAux",
                    published_at=article.get("published_at", ""),
                    bucket=classify_news_bucket(headline, summary),
                )
            )
    except Exception as exc:
        log_fetch_warning(f"MarketAux query [{search_query}]", exc)

    return articles


def fetch_gnews_articles(search_query, limit=5):
    articles = []
    try:
        response = requests.get(
            "https://gnews.io/api/v4/search",
            params={
                "q": search_query,
                "lang": "en",
                "max": limit,
                "apikey": GNEWS_API_KEY,
            },
            timeout=8,
        )
        response.raise_for_status()
        for article in response.json().get("articles", []):
            headline = article.get("title", "")
            summary = article.get("description", "")
            articles.append(
                normalize_article(
                    headline=headline,
                    summary=summary,
                    url=article.get("url", ""),
                    image=article.get("image", ""),
                    source="GNews",
                    published_at=article.get("publishedAt", ""),
                    bucket=classify_news_bucket(headline, summary),
                )
            )
    except Exception as exc:
        log_fetch_warning(f"GNews query [{search_query}]", exc)

    return articles


SOURCE_QUALITY_SCORES = {
    "MarketAux": 0.90,
    "Finnhub": 0.85,
    "NewsData": 0.72,
    "GNews": 0.65,
}


def parse_published_at(value):
    if not value:
        return None

    text = str(value).strip()
    if not text:
        return None

    try:
        if text.isdigit():
            return datetime.fromtimestamp(int(text), tz=timezone.utc)
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def compute_recency_score(published_at):
    dt = parse_published_at(published_at)
    if dt is None:
        return 0.5

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    age_hours = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 3600)
    if age_hours <= 6:
        return 1.0
    if age_hours <= 24:
        return 0.9
    if age_hours <= 48:
        return 0.75
    if age_hours <= 96:
        return 0.6
    return 0.4


def infer_time_horizon(article):
    text = f"{article.get('headline', '')} {article.get('summary', '')}".lower()
    recency = compute_recency_score(article.get("published_at", ""))

    immediate_keywords = [
        "today", "intraday", "sanction", "war", "tariff", "yield", "fed",
        "opec", "policy decision", "hearing", "court", "expiry", "block deal"
    ]
    medium_keywords = [
        "credit growth", "order book", "capex", "guidance", "expansion",
        "roadmap", "investment", "demand outlook", "pipeline", "festival season"
    ]

    if any(keyword in text for keyword in immediate_keywords) or recency >= 0.9:
        return "immediate"
    if any(keyword in text for keyword in medium_keywords):
        return "medium_term"
    return "near_term"


def describe_time_horizon(time_horizon):
    return {
        "immediate": "immediate",
        "near_term": "near-term",
        "medium_term": "medium-term",
    }.get(time_horizon, "near-term")


def annotate_articles_with_horizon(articles):
    annotated = []
    for article in articles:
        item = dict(article)
        item["time_horizon"] = infer_time_horizon(item)
        annotated.append(item)
    return annotated


SECTOR_TAXONOMY_RULES = {
    "Banking": [
        ("credit_growth", ["credit growth", "corporate credit", "loan growth", "deposit growth", "bank pivot"]),
        ("rates_yields", ["bond yield", "g-sec", "yield", "rate cut", "rate hike", "rbi policy"]),
        ("liquidity", ["liquidity", "funding", "funding shift", "casa"]),
        ("performance_context", ["bull run", "rally", "extends gains", "extends bull run"]),
        ("earnings_commentary", ["results", "earnings", "profit", "quarter", "revenue"]),
    ],
    "IT": [
        ("deal_flow", ["deal", "contract", "order", "outsourcing", "deal win"]),
        ("tech_spending", ["ai spending", "cloud", "tech spending", "enterprise demand", "us tech spending"]),
        ("performance_context", ["rally", "gain", "bull run", "extends gains"]),
        ("earnings_commentary", ["results", "earnings", "profit", "quarter", "guidance"]),
    ],
    "Pharma": [
        ("regulation", ["usfda", "fda", "approval", "inspection", "warning letter"]),
        ("drug_approval", ["drug approval", "clinical trial", "anda"]),
        ("performance_context", ["rally", "gain", "bull run"]),
        ("earnings_commentary", ["results", "earnings", "profit", "quarter"]),
    ],
    "Oil & Gas": [
        ("crude_prices", ["crude", "brent", "oil price"]),
        ("refining_margins", ["grm", "refining margin", "marketing margin"]),
        ("opec_policy", ["opec", "production cut", "sanction"]),
        ("performance_context", ["rally", "gain", "bull run"]),
    ],
    "Metals": [
        ("china_demand", ["china demand", "china auto", "china pmi", "china stimulus"]),
        ("commodity_prices", ["lme", "iron ore", "copper", "aluminium", "steel"]),
        ("performance_context", ["rally", "gain", "bull run"]),
    ],
    "FMCG": [
        ("consumer_demand", ["consumer spending", "urban demand", "volume growth"]),
        ("rural_demand", ["rural demand", "monsoon"]),
        ("input_costs", ["input cost", "palm oil", "inflation"]),
        ("performance_context", ["rally", "gain", "bull run"]),
    ],
    "Infrastructure": [
        ("capex_pipeline", ["capex", "project pipeline", "infrastructure spending"]),
        ("order_flow", ["order win", "tender", "contract", "project award"]),
        ("policy_spending", ["government spending", "railway capex", "highway spending"]),
        ("performance_context", ["rally", "gain", "bull run"]),
    ],
    "Gold": [
        ("bullion_prices", ["gold price", "bullion", "etf flow"]),
        ("safe_haven_flows", ["safe haven", "risk aversion", "central bank buying"]),
        ("jewellery_demand", ["jewellery demand", "wedding season", "festival"]),
        ("performance_context", ["rally", "gain", "bull run"]),
    ],
}


def classify_reason_category(article, sector=None):
    text = f"{article.get('headline', '')} {article.get('summary', '')}".lower()
    if sector:
        for label, keywords in SECTOR_TAXONOMY_RULES.get(sector, []):
            if any(token in text for token in keywords):
                return label
    if any(token in text for token in ("court orders", "court order", "embassy", "drama platform", "entertainment", "streaming platform")):
        return "macro"
    if any(token in text for token in ("earnings", "results", "profit", "revenue", "guidance", "quarter", "ebitda")):
        return "earnings_commentary"
    if any(token in text for token in ("approval", "policy", "regulation", "regulatory", "rbi", "usfda", "tax", "duty", "ministry")):
        return "regulation"
    if any(token in text for token in ("order win", "contract", "deal", "project award", "tender", "order inflow")):
        return "order win"
    if any(token in text for token in ("crude", "oil", "gold", "bullion", "copper", "aluminium", "iron ore", "yield", "dollar")):
        return "commodity"
    if article.get("bucket") == "global_macro":
        return "macro"
    if article.get("bucket") == "regulatory":
        return "regulation"
    return "sector sympathy"


def infer_news_bucket_label(article, sector=None):
    text = f"{article.get('headline', '')} {article.get('summary', '')}".lower()
    bucket = article.get("bucket", "sectoral")

    if any(token in text for token in ("rbi", "credit growth", "deposit growth", "bond yield", "g-sec", "india inc")):
        return "domestic_macro"
    if bucket == "regulatory":
        return "regulatory"
    if bucket == "global_macro":
        return "global_macro"
    return "sectoral"


def confidence_tier(score):
    if score >= 0.75:
        return "HIGH"
    if score >= 0.58:
        return "MODERATE"
    return "LOW"


def format_sentiment_state(label, score, relevant_count):
    base = label.title() if label else "Neutral"
    if relevant_count < 4:
        if base.lower() == "positive":
            return f"Positive skew ({relevant_count} high-relevance articles)"
        if base.lower() == "negative":
            return f"Negative skew ({relevant_count} high-relevance articles)"
        return f"Mixed/neutral ({relevant_count} high-relevance articles)"
    return f"{base} ({score:.0%})"


def derive_event_taxonomy(ranked_evidence, move_type, technical=None, contradiction=False):
    taxonomy = []
    for item in ranked_evidence:
        tag = item.get("reason_category")
        if tag and tag not in taxonomy:
            taxonomy.append(tag)

    if move_type == "TECHNICAL_ONLY" and "technical-only" not in taxonomy:
        taxonomy.append("technical-only")

    if technical:
        if technical.get("index_analysis"):
            breakout_state = technical.get("index_analysis", {}).get("breakout", {}).get("state")
        else:
            breakout_state = technical.get("breakout", {}).get("state")
        if breakout_state in {"BREAKOUT", "BREAKDOWN"} and "technical breakout" not in taxonomy:
            taxonomy.append("technical breakout")

    if contradiction and "contradiction/divergence" not in taxonomy:
        taxonomy.append("contradiction/divergence")

    return taxonomy


def compute_peer_confirmation(stock_consensus, article_label, daily_change_pct):
    bullish_consensus = stock_consensus in {"ALL_BULLISH", "MOSTLY_BULLISH"}
    bearish_consensus = stock_consensus in {"ALL_BEARISH", "MOSTLY_BEARISH"}

    if article_label == "positive" and daily_change_pct > 0 and bullish_consensus:
        return 1.0
    if article_label == "negative" and daily_change_pct < 0 and bearish_consensus:
        return 1.0
    if stock_consensus == "SPLIT":
        return 0.55
    return 0.4


def score_ranked_reason(article, daily_change_pct, stock_consensus):
    relevance = article.get("relevance", {})
    direct_match_count = len(relevance.get("matched_keywords", []))
    contextual_match_count = len(relevance.get("macro_matches", [])) + len(relevance.get("regulatory_matches", []))
    entity_strength = min(1.0, (direct_match_count * 2 + contextual_match_count) / 6)
    recency = compute_recency_score(article.get("published_at", ""))
    source_quality = SOURCE_QUALITY_SCORES.get(article.get("source", ""), 0.55)

    label = article.get("label", "neutral")
    if label == "positive" and daily_change_pct > 0.2:
        price_confirmation = 1.0
    elif label == "negative" and daily_change_pct < -0.2:
        price_confirmation = 1.0
    elif label == "neutral":
        price_confirmation = 0.6
    else:
        price_confirmation = 0.25

    peer_confirmation = compute_peer_confirmation(stock_consensus, label, daily_change_pct)
    relevance_conf = relevance.get("confidence", 0.2)

    score = (
        relevance_conf * 0.28 +
        entity_strength * 0.18 +
        recency * 0.16 +
        source_quality * 0.14 +
        price_confirmation * 0.14 +
        peer_confirmation * 0.10
    )

    return round(score, 3), {
        "relevance": round(relevance_conf, 2),
        "entity_strength": round(entity_strength, 2),
        "recency": round(recency, 2),
        "source_quality": round(source_quality, 2),
        "price_confirmation": round(price_confirmation, 2),
        "peer_confirmation": round(peer_confirmation, 2),
    }


def build_causality_note(top_evidence, move_type, evidence_state):
    if evidence_state == "INSUFFICIENT_EVIDENCE":
        return "Evidence is too weak to claim a causal driver; treat the move as correlation plus flow/technical context."
    if move_type == "TECHNICAL_ONLY":
        return "No high-confidence news catalyst was confirmed; the move is better treated as technical or positioning-driven."
    if not top_evidence:
        return "No ranked evidence survived the relevance filter, so causation is not established."

    top_score = top_evidence[0].get("reason_score", 0.0)
    horizon = describe_time_horizon(top_evidence[0].get("time_horizon"))
    if top_score >= 0.78:
        return f"The top article is a plausible {horizon} driver, but still not proof of causation."
    return f"The evidence suggests a likely {horizon} driver, but it should be framed as correlation rather than proof."


def has_distribution_evidence(technical, daily_change_pct):
    index_analysis = technical.get("index_analysis") or {}
    volume_signal = index_analysis.get("volume", {}).get("signal", "NORMAL")
    weekly_change = index_analysis.get("weekly_change", 0.0)
    monthly_change = index_analysis.get("monthly_change", 0.0)
    bearish_breadth = technical.get("stock_consensus") in {"ALL_BEARISH", "MOSTLY_BEARISH"}

    return (
        daily_change_pct < 0 and
        weekly_change < 0 and
        monthly_change < 0 and
        volume_signal in {"HIGH", "EXTREME", "ABOVE_AVERAGE"} and
        bearish_breadth
    )


def build_pressure_language(technical):
    index_analysis = technical.get("index_analysis") or {}
    volume_ratio = index_analysis.get("volume", {}).get("ratio", 1.0)
    daily_change = index_analysis.get("daily_change", {}).get("change_pct", 0.0)
    if daily_change < 0 and volume_ratio >= 1.2:
        return f"elevated selling pressure ({volume_ratio:.1f}x volume)"
    if daily_change > 0 and volume_ratio >= 1.2:
        return f"elevated buying pressure ({volume_ratio:.1f}x volume)"
    return f"normal volume context ({volume_ratio:.1f}x volume)"


def classify_move_type(technical, sentiment, daily_change_pct):
    relevant_count = sentiment.get("relevant_count", 0)
    technical_direction = technical.get("direction", "NEUTRAL")
    stock_consensus = technical.get("stock_consensus", "NO_DATA")
    volume_signal = (technical.get("index_analysis") or {}).get("volume", {}).get("signal", "NORMAL")

    if relevant_count == 0 and (
        technical_direction != "NEUTRAL" or abs(daily_change_pct) >= 0.75 or volume_signal in {"HIGH", "EXTREME", "ABOVE_AVERAGE"}
    ):
        return "TECHNICAL_ONLY"

    if relevant_count >= 3 and abs(daily_change_pct) >= 0.75:
        return "NEWS_DRIVEN"

    if stock_consensus in {"ALL_BULLISH", "MOSTLY_BULLISH", "ALL_BEARISH", "MOSTLY_BEARISH"} and relevant_count >= 1:
        return "MIXED"

    return "SECTOR_DRIVEN"


def build_technical_confirmation(technical):
    index_analysis = technical.get("index_analysis") or {}
    ma_data = index_analysis.get("ma", {})
    volume_data = index_analysis.get("volume", {})
    weekly_change = index_analysis.get("weekly_change", 0.0)
    monthly_change = index_analysis.get("monthly_change", 0.0)

    ma_signal = ma_data.get("signal", "NEUTRAL")
    ma_spread = ma_data.get("spread_pct", 0.0)
    volume_ratio = volume_data.get("ratio", 1.0)
    volume_signal = volume_data.get("signal", "NORMAL")
    return (
        f"MA trend {ma_signal} (spread {ma_spread:+.2f}%), "
        f"volume {volume_signal} ({volume_ratio:.1f}x), "
        f"weekly {weekly_change:+.2f}%, monthly {monthly_change:+.2f}%"
    )


def build_key_risk(technical, sentiment, daily_change_pct):
    sector_sentiment = sentiment.get("sector_sentiment", "neutral")
    stock_consensus = technical.get("stock_consensus", "NO_DATA")
    dominant_horizon = sentiment.get("dominant_time_horizon", "near_term")

    if sector_sentiment == "positive" and daily_change_pct < 0:
        if has_distribution_evidence(technical, daily_change_pct):
            return "Positive news is being ignored while multi-day price-volume weakness persists; distribution risk is building, not confirmed."
        return f"Positive {describe_time_horizon(dominant_horizon)} news is being outweighed by shorter-term risk or positioning."
    if sector_sentiment == "negative" and daily_change_pct > 0:
        return f"Negative {describe_time_horizon(dominant_horizon)} news is being absorbed by price; this suggests resilience, not proven institutional accumulation."
    if technical.get("has_divergence"):
        return "Subsector divergence is high; the sector move is not uniform."
    if stock_consensus == "SPLIT":
        return "Breadth is split across major stocks; follow-through risk is higher."
    if sentiment.get("relevant_count", 0) == 0:
        return "No strong sector-specific news was retrieved; treat this as a flow/technical move."
    return "No major contradiction detected in the current evidence stack."


def build_peer_snapshot(technical):
    peers = []
    for stock in technical.get("stock_analyses", []):
        peers.append(
            f"{stock.get('stock_name', stock.get('ticker', ''))}: {stock.get('daily_change', {}).get('change_pct', 0.0):+.2f}%"
        )
    return ", ".join(peers[:4]) if peers else "No peer snapshot available."


def build_sector_driver_dossier(sector, technical, sentiment, daily_change_pct):
    ranked_evidence = []
    for article in sentiment.get("relevant_headlines", []):
        time_horizon = infer_time_horizon(article)
        reason_score, score_breakdown = score_ranked_reason(
            article, daily_change_pct, technical.get("stock_consensus", "NO_DATA")
        )
        ranked_evidence.append({
            "headline": article.get("headline", ""),
            "summary": article.get("summary", ""),
            "source": article.get("source", ""),
            "published_at": article.get("published_at", ""),
            "bucket": article.get("bucket", "sectoral"),
            "label": article.get("label", "neutral"),
            "reason_category": classify_reason_category(article),
            "time_horizon": time_horizon,
            "reason_score": reason_score,
            "score_breakdown": score_breakdown,
            "relevance_confidence": article.get("relevance", {}).get("confidence", 0.0),
        })

    ranked_evidence.sort(key=lambda article: article["reason_score"], reverse=True)
    move_type = classify_move_type(technical, sentiment, daily_change_pct)
    contradiction = (
        (sentiment.get("sector_sentiment") == "positive" and daily_change_pct < 0) or
        (sentiment.get("sector_sentiment") == "negative" and daily_change_pct > 0) or
        technical.get("has_divergence", False)
    )
    evidence_state = "SUFFICIENT_EVIDENCE"
    if not ranked_evidence or ranked_evidence[0]["reason_score"] < 0.58:
        evidence_state = "INSUFFICIENT_EVIDENCE"

    if ranked_evidence:
        primary_driver = (
            f"Likely {describe_time_horizon(ranked_evidence[0]['time_horizon'])} "
            f"{ranked_evidence[0]['reason_category']}: {ranked_evidence[0]['headline']}"
        )
        secondary_driver = (
            f"Likely {describe_time_horizon(ranked_evidence[1]['time_horizon'])} "
            f"{ranked_evidence[1]['reason_category']}: {ranked_evidence[1]['headline']}"
            if len(ranked_evidence) > 1 else "Technical and flow confirmation dominate after the top driver."
        )
    else:
        if move_type == "TECHNICAL_ONLY":
            primary_driver = "Technical-only move: price, breadth, and volume explain the action better than news."
            secondary_driver = "Likely sector rotation / short-covering / mean reversion rather than a discrete headline."
        else:
            primary_driver = "Sector flow appears broader than any single article."
            secondary_driver = "Use technical confirmation and breadth to judge persistence."

    return {
        "sector": sector,
        "move_type": move_type,
        "evidence_state": evidence_state,
        "primary_driver": primary_driver,
        "secondary_driver": secondary_driver,
        "technical_confirmation": build_technical_confirmation(technical),
        "key_risk": build_key_risk(technical, sentiment, daily_change_pct),
        "pressure_context": build_pressure_language(technical),
        "causality_note": build_causality_note(ranked_evidence, move_type, evidence_state),
        "ranked_evidence": ranked_evidence[:5],
        "peer_snapshot": build_peer_snapshot(technical),
        "taxonomy": derive_event_taxonomy(ranked_evidence, move_type, technical=technical, contradiction=contradiction),
    }


def get_nifty_50_change():
    try:
        hist = yf.Ticker("^NSEI").history(period="5d")
        if len(hist) >= 2:
            return round(((hist["Close"].iloc[-1] - hist["Close"].iloc[-2]) / hist["Close"].iloc[-2]) * 100, 2)
    except Exception as exc:
        log_fetch_warning("Nifty 50 change", exc)
    return 0.0


def build_stock_search_queries(ticker, stock_name, sector):
    sector_query = SECTOR_SEARCH_QUERIES.get(sector, [""])[0]
    base_name = stock_name.replace(" ", " OR ")
    queries = [
        f"\"{stock_name}\" OR {ticker.replace('.NS', '')} OR {base_name}",
    ]
    if sector_query:
        queries.append(f"\"{stock_name}\" OR {ticker.replace('.NS', '')} OR ({sector_query})")
    return queries


@st.cache_data(ttl=900)
def get_stock_news(ticker, stock_name, sector, limit=10):
    articles, seen = [], set()
    queries = build_stock_search_queries(ticker, stock_name, sector)
    per_source_limit = max(4, min(6, limit))

    for query in queries:
        for article in fetch_marketaux_articles(query, limit=per_source_limit, countries="in"):
            append_article(articles, seen, article)
        for article in fetch_gnews_articles(query, limit=per_source_limit):
            append_article(articles, seen, article)

    return articles[:limit]


def classify_stock_move_type(stock_analysis, ranked_evidence):
    if not ranked_evidence and (
        stock_analysis.get("breakout", {}).get("state") in {"BREAKOUT", "BREAKDOWN"} or
        stock_analysis.get("gap", {}).get("abs_gap_pct", 0.0) >= 1.0 or
        stock_analysis.get("volume", {}).get("signal") in {"HIGH", "EXTREME", "ABOVE_AVERAGE"}
    ):
        return "TECHNICAL_ONLY"
    if ranked_evidence and ranked_evidence[0]["reason_score"] >= 0.68:
        return "NEWS_DRIVEN"
    if abs(stock_analysis.get("relative_strength_vs_sector", 0.0)) >= 1.0:
        return "SECTOR_DRIVEN"
    return "MIXED"


def build_stock_technical_summary(stock_analysis):
    gap = stock_analysis.get("gap", {})
    breakout = stock_analysis.get("breakout", {})
    intraday = stock_analysis.get("intraday_context", {})
    return (
        f"Gap {gap.get('gap_pct', 0.0):+.2f}% ({gap.get('direction', 'flat')}), "
        f"{breakout.get('state', 'INSIDE_RANGE')} vs 20d range, "
        f"relative volume {stock_analysis.get('volume', {}).get('ratio', 1.0):.1f}x, "
        f"range expansion {intraday.get('range_expansion', 1.0):.2f}x"
    )


def build_stock_driver_dossier(
    sector,
    ticker,
    stock_name,
    stock_analysis,
    sector_dossier,
    sector_change,
    nifty_change,
    stock_articles,
    engine,
):
    ranked_evidence = []
    stock_sentiment = engine.analyze_batch(
        [f"{article['headline']}. {article.get('summary', '')}".strip() for article in stock_articles]
    )

    for article in stock_articles:
        enriched = dict(article)
        time_horizon = infer_time_horizon(article)
        enriched["label"] = engine.analyze_headline(
            f"{article.get('headline', '')}. {article.get('summary', '')}".strip()
        )["label"]
        enriched["relevance"] = {
            "confidence": 0.92 if stock_name.lower() in article.get("headline", "").lower() else 0.72,
            "matched_keywords": [stock_name.lower()],
            "macro_matches": [],
            "regulatory_matches": [],
        }
        reason_score, score_breakdown = score_ranked_reason(
            enriched, stock_analysis.get("daily_change", {}).get("change_pct", 0.0), "MOSTLY_BULLISH"
        )
        ranked_evidence.append({
            "headline": article.get("headline", ""),
            "summary": article.get("summary", ""),
            "source": article.get("source", ""),
            "published_at": article.get("published_at", ""),
            "bucket": article.get("bucket", "sectoral"),
            "label": enriched["label"],
            "reason_category": classify_reason_category(article),
            "time_horizon": time_horizon,
            "reason_score": reason_score,
            "score_breakdown": score_breakdown,
        })

    ranked_evidence.sort(key=lambda article: article["reason_score"], reverse=True)
    daily_change = stock_analysis.get("daily_change", {}).get("change_pct", 0.0)
    relative_strength_vs_sector = round(daily_change - sector_change, 2)
    relative_strength_vs_nifty = round(daily_change - nifty_change, 2)
    stock_analysis["relative_strength_vs_sector"] = relative_strength_vs_sector
    stock_analysis["relative_strength_vs_nifty"] = relative_strength_vs_nifty

    move_type = classify_stock_move_type(stock_analysis, ranked_evidence)
    contradiction = (
        (stock_sentiment.get("aggregate_label") == "positive" and daily_change < 0) or
        (stock_sentiment.get("aggregate_label") == "negative" and daily_change > 0) or
        (relative_strength_vs_sector < 0 and sector_change > 0.5) or
        (relative_strength_vs_sector > 0 and sector_change < -0.5)
    )
    evidence_state = "SUFFICIENT_EVIDENCE"
    if not ranked_evidence or ranked_evidence[0]["reason_score"] < 0.58:
        evidence_state = "INSUFFICIENT_EVIDENCE"

    if ranked_evidence:
        primary_driver = (
            f"Likely {describe_time_horizon(ranked_evidence[0]['time_horizon'])} "
            f"{ranked_evidence[0]['reason_category']}: {ranked_evidence[0]['headline']}"
        )
        secondary_driver = (
            f"Likely {describe_time_horizon(ranked_evidence[1]['time_horizon'])} "
            f"{ranked_evidence[1]['reason_category']}: {ranked_evidence[1]['headline']}"
            if len(ranked_evidence) > 1 else "Sector and technical context are the next most important drivers."
        )
    elif move_type == "TECHNICAL_ONLY":
        primary_driver = "Technical-only move: gap, breakout state, and stock-level volume explain the move better than news."
        secondary_driver = "Sector context is secondary; no strong stock-specific article dominated."
    else:
        primary_driver = "Stock move is being carried more by sector/macro flow than a discrete stock-specific headline."
        secondary_driver = sector_dossier.get("primary_driver", "Sector driver dominates.")

    peer_snapshot = []
    for peer in SECTOR_TICKERS.get(sector, []):
        if peer == ticker:
            continue
        peer_name = STOCK_PICK_REASONS.get(peer, {}).get("name", peer.replace(".NS", ""))
        peer_snapshot.append(peer_name)

    key_risk = build_key_risk({"has_divergence": contradiction, "stock_consensus": "SPLIT"}, {
        "sector_sentiment": stock_sentiment.get("aggregate_label", "neutral"),
        "relevant_count": len(ranked_evidence),
    }, daily_change)

    return {
        "ticker": ticker,
        "stock_name": stock_name,
        "sector": sector,
        "move_type": move_type,
        "evidence_state": evidence_state,
        "primary_driver": primary_driver,
        "secondary_driver": secondary_driver,
        "technical_confirmation": build_stock_technical_summary(stock_analysis),
        "key_risk": key_risk,
        "pressure_context": (
            f"price-volume context suggests {build_pressure_language({'index_analysis': stock_analysis})}"
        ),
        "causality_note": build_causality_note(ranked_evidence, move_type, evidence_state),
        "relative_strength_vs_sector": relative_strength_vs_sector,
        "relative_strength_vs_nifty": relative_strength_vs_nifty,
        "daily_change": daily_change,
        "sector_change": sector_change,
        "nifty_change": nifty_change,
        "peer_snapshot": ", ".join(peer_snapshot[:4]) if peer_snapshot else "No peers available.",
        "ranked_evidence": ranked_evidence[:5],
        "stock_sentiment": stock_sentiment,
        "taxonomy": derive_event_taxonomy(ranked_evidence, move_type, contradiction=contradiction),
    }


def build_evaluation_cases(run_timestamp, sector_dossiers, stock_dossier=None):
    cases = []
    for sector, dossier in sector_dossiers.items():
        cases.append({
            "case_id": f"{run_timestamp}_{sector.lower().replace(' ', '_')}",
            "run_timestamp": run_timestamp,
            "instrument_type": "sector",
            "symbol": sector,
            "move_type": dossier.get("move_type"),
            "evidence_state": dossier.get("evidence_state"),
            "primary_driver_generated": dossier.get("primary_driver"),
            "secondary_driver_generated": dossier.get("secondary_driver"),
            "technical_confirmation_generated": dossier.get("technical_confirmation"),
            "taxonomy": dossier.get("taxonomy", []),
            "top_evidence": [item.get("headline") for item in dossier.get("ranked_evidence", [])[:3]],
            "labels": {
                "primary_driver_correct": None,
                "article_relevance_correct": None,
                "technical_explanation_correct": None,
                "hallucination": None,
                "forced_narrative": None,
                "missed_main_driver": None,
            },
            "notes": "",
        })

    if stock_dossier:
        cases.append({
            "case_id": f"{run_timestamp}_{stock_dossier['ticker'].replace('.NS', '').lower()}",
            "run_timestamp": run_timestamp,
            "instrument_type": "stock",
            "symbol": stock_dossier["ticker"],
            "sector": stock_dossier["sector"],
            "move_type": stock_dossier.get("move_type"),
            "evidence_state": stock_dossier.get("evidence_state"),
            "primary_driver_generated": stock_dossier.get("primary_driver"),
            "secondary_driver_generated": stock_dossier.get("secondary_driver"),
            "technical_confirmation_generated": stock_dossier.get("technical_confirmation"),
            "taxonomy": stock_dossier.get("taxonomy", []),
            "top_evidence": [item.get("headline") for item in stock_dossier.get("ranked_evidence", [])[:3]],
            "labels": {
                "primary_driver_correct": None,
                "article_relevance_correct": None,
                "technical_explanation_correct": None,
                "hallucination": None,
                "forced_narrative": None,
                "missed_main_driver": None,
            },
            "notes": "",
        })

    return cases


def build_market_context_payload(prices, global_sentiment, nasdaq_text):
    return {
        "oil": prices.get("oil", "N/A"),
        "gold": prices.get("gold", "N/A"),
        "usd_inr": prices.get("usd_inr", "N/A"),
        "bond_10y": prices.get("bond_10y", "N/A"),
        "india_gsec": prices.get("india_gsec", "N/A"),
        "nasdaq": nasdaq_text,
        "global_sentiment_label": global_sentiment.get("aggregate_label", "neutral"),
        "global_sentiment_score": f"{global_sentiment.get('aggregate_score', 0.5):.0%}",
    }


def build_sector_news_bucket_lines(articles):
    if not articles:
        return []

    bucket_labels = {
        "global_macro": "global macro",
        "regulatory": "regulatory",
        "sectoral": "sectoral",
    }
    bucketed = {"global_macro": [], "regulatory": [], "sectoral": []}
    for article in articles:
        bucketed.setdefault(article.get("bucket", "sectoral"), []).append(article)

    lines = []
    for bucket in ("global_macro", "regulatory", "sectoral"):
        if not bucketed.get(bucket):
            continue
        article_titles = "; ".join(article["headline"] for article in bucketed[bucket][:2])
        lines.append(f"{bucket_labels[bucket]}: {article_titles}")
    return lines


def build_sector_analysis_payloads(selected_sectors, hybrid_results, sector_dossiers, sector_changes, nifty_data, sector_news):
    payloads = []
    for sector in selected_sectors:
        hs = hybrid_results[sector]
        dossier = sector_dossiers[sector]
        tech_details = hs.technical_details or {}
        
        other_sector_changes = [sector_changes[s] for s in selected_sectors if s != sector]
        peer_avg = sum(other_sector_changes) / len(other_sector_changes) if other_sector_changes else sector_changes.get(sector, 0.0)
        relative_strength_vs_others = sector_changes.get(sector, 0.0) - peer_avg
        
        top_picks = tech_details.get("top_picks", [])
        avoid_picks = tech_details.get("avoid_picks", [])
        macro_weights = tech_details.get("macro_weights", {})
        macro_critical = [key for key, value in macro_weights.items() if value >= 0.7]
        macro_irrelevant = [key for key, value in macro_weights.items() if value < 0.2]
        
        subsector_notes = []
        for sub_data in tech_details.get("subsectors", {}).values():
            subsector_notes.append(
                f"{sub_data['label']}: {sub_data['direction']} ({sub_data['score']:+.2f})"
            )
            
        ranked_evidence = dossier.get("ranked_evidence", [])
        primary_driver = secondary_driver = None
        if len(ranked_evidence) > 0:
            primary_driver = {
                "label": ranked_evidence[0].get("reason_category", "unknown"),
                "headline": ranked_evidence[0].get("headline", ""),
                "score": ranked_evidence[0].get("reason_score", 0.0)
            }
        if len(ranked_evidence) > 1:
            secondary_driver = {
                "label": ranked_evidence[1].get("reason_category", "unknown"),
                "headline": ranked_evidence[1].get("headline", ""),
                "score": ranked_evidence[1].get("reason_score", 0.0)
            }
            
        index_analysis = tech_details.get("index_analysis") or {}
        volume_data = index_analysis.get("volume", {})
        ma_data = index_analysis.get("ma", {})
        
        bucketed_news = {"sectoral": [], "domestic_macro": [], "regulatory": []}
        for article in sector_news.get(sector, []):
            bucket_label = infer_news_bucket_label(article, sector)
            if bucket_label in bucketed_news:
                bucketed_news[bucket_label].append(article.get("headline", ""))
            else:
                bucketed_news["sectoral"].append(article.get("headline", ""))

        payloads.append({
            "sector": sector,
            "nifty_label": nifty_data.get(sector, "N/A"),
            "signal": hs.signal,
            "move_type": dossier.get("move_type", "MIXED"),
            "evidence_state": dossier.get("evidence_state", "SUFFICIENT_EVIDENCE"),
            "confidence_tier": confidence_tier(hs.confidence),
            "macro_focus": macro_critical,
            "macro_ignore": macro_irrelevant,
            "taxonomy": dossier.get("taxonomy", []),
            "subsector_notes": subsector_notes,
            "news_buckets": {k: v[:3] for k, v in bucketed_news.items() if v},
            "primary_driver": primary_driver,
            "secondary_driver": secondary_driver,
            "causality_note": dossier.get("causality_note", ""),
            "technical_state": {
                "ma_trend": ma_data.get("signal", "NEUTRAL") if isinstance(ma_data, dict) else "NEUTRAL",
                "ma_spread_pct": ma_data.get("spread_pct", 0.0) if isinstance(ma_data, dict) else 0.0,
                "volume_label": volume_data.get("signal", "NORMAL") if isinstance(volume_data, dict) else "NORMAL",
                "volume_ratio": volume_data.get("ratio", 1.0) if isinstance(volume_data, dict) else 1.0,
                "weekly_change": index_analysis.get("weekly_change", 0.0) if isinstance(index_analysis, dict) else 0.0,
                "monthly_change": index_analysis.get("monthly_change", 0.0) if isinstance(index_analysis, dict) else 0.0,
                "pressure_note": build_pressure_language(tech_details),
            },
            "sentiment_state": {
                "label": format_sentiment_state(hs.sentiment_label, hs.sentiment_score, getattr(hs, 'relevant_count', 0)),
                "agreement": hs.agreement,
                "breadth": getattr(hs, 'breadth', 'UNKNOWN'),
            },
            "peer_snapshot": dossier.get("peer_snapshot", ""),
            "relative_strength": {
                "sector_return": sector_changes.get(sector, 0.0),
                "vs_other_sectors": relative_strength_vs_others,
            },
            "picks": (
                [{"name": p["name"], "reason": p["reason"], "type": "Top Pick"} for p in top_picks[:2] if isinstance(p, dict)] +
                [{"name": p["name"], "reason": p["reason"], "type": "Avoid"} for p in avoid_picks[:2] if isinstance(p, dict)]
            ),
            "risk": dossier.get("key_risk", ""),
        })

    return payloads


def build_stock_analysis_payload(stock_dossier):
    payload = dict(stock_dossier)
    
    ranked_evidence = stock_dossier.get("ranked_evidence", [])
    primary_driver = secondary_driver = None
    if len(ranked_evidence) > 0:
        primary_driver = {
            "label": ranked_evidence[0].get("reason_category", "unknown"),
            "headline": ranked_evidence[0].get("headline", ""),
            "score": ranked_evidence[0].get("reason_score", 0.0)
        }
    if len(ranked_evidence) > 1:
        secondary_driver = {
            "label": ranked_evidence[1].get("reason_category", "unknown"),
            "headline": ranked_evidence[1].get("headline", ""),
            "score": ranked_evidence[1].get("reason_score", 0.0)
        }
        
    technical = stock_dossier.get("technical_analysis", {})
    index_analysis = technical.get("index_analysis") or {}
    volume_data = index_analysis.get("volume", {})
    ma_data = index_analysis.get("ma", {})
    
    payload.update({
        "primary_driver": primary_driver,
        "secondary_driver": secondary_driver,
        "technical_state": {
            "ma_trend": ma_data.get("signal", "NEUTRAL") if isinstance(ma_data, dict) else "NEUTRAL",
            "ma_spread_pct": ma_data.get("spread_pct", 0.0) if isinstance(ma_data, dict) else 0.0,
            "volume_label": volume_data.get("signal", "NORMAL") if isinstance(volume_data, dict) else "NORMAL",
            "volume_ratio": volume_data.get("ratio", 1.0) if isinstance(volume_data, dict) else 1.0,
            "weekly_change": index_analysis.get("weekly_change", 0.0) if isinstance(index_analysis, dict) else 0.0,
            "monthly_change": index_analysis.get("monthly_change", 0.0) if isinstance(index_analysis, dict) else 0.0,
            "pressure_note": stock_dossier.get("pressure_context", ""),
        },
        "relative_strength": {
            "vs_sector": stock_dossier.get("relative_strength_vs_sector", 0.0),
            "vs_nifty": stock_dossier.get("relative_strength_vs_nifty", 0.0),
        },
        "risk": stock_dossier.get("key_risk", "")
    })
    
    payload["evidence_lines"] = [
        f"{item['reason_category']} ({describe_time_horizon(item.get('time_horizon'))}, score {item['reason_score']:.2f}): {item['headline']}"
        for item in stock_dossier.get("ranked_evidence", [])[:3]
    ]
    return payload


def append_evaluation_cases(cases, output_path=None):
    if output_path is None:
        output_path = Path(__file__).with_name("evaluation_cases.jsonl")

    with output_path.open("a", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case, ensure_ascii=True) + "\n")

    return output_path


@st.cache_data(ttl=900)
def analyze_stock_with_llm(stock_dossier, deep_dive=False):
    stock_payload = build_stock_analysis_payload(stock_dossier)
    deterministic_report = render_stock_report(stock_payload)
    system_prompt, user_prompt = stock_writer_prompts(stock_payload, deterministic_report)

    if deep_dive:
        try:
            response = gemini_client.models.generate_content(
                model="models/gemini-2.5-flash", contents=f"{system_prompt}\n\n{user_prompt}"
            )
            polished = response.text
            is_valid, _issues = validate_stock_report(polished, stock_payload)
            return polished if is_valid else deterministic_report
        except Exception as exc:
            log_fetch_warning("Gemini stock analysis", exc)
            return deterministic_report

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            temperature=0.0,
            max_tokens=350,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        polished = response.choices[0].message.content
        is_valid, _issues = validate_stock_report(polished, stock_payload)
        return polished if is_valid else deterministic_report
    except Exception as exc:
        log_fetch_warning("Groq stock analysis", exc)
        return deterministic_report
# ══════════════════════════════════════════════════════════════
# DATA FETCHING FUNCTIONS
# ══════════════════════════════════════════════════════════════

@st.cache_data(ttl=900)
def get_commodity_prices():
    def safe_price(ticker):
        try:
            hist = yf.Ticker(ticker).history(period="5d")
            return round(hist['Close'].iloc[-1], 2) if len(hist) >= 1 else "N/A"
        except Exception as exc:
            log_fetch_warning(f"Price fetch [{ticker}]", exc)
            return "N/A"
    return {
        "oil": safe_price("CL=F"), "gold": safe_price("GC=F"),
        "usd_inr": safe_price("INR=X"), "copper": safe_price("HG=F"),
        "aluminium": safe_price("ALI=F"), "steel": safe_price("HRC=F"),
        "bond_10y": safe_price("^TNX"), "india_gsec": safe_price("^INBMK10Y"),
        "iron_ore": safe_price("TIO=F"), "china_etf": safe_price("FXI"),
        "pmi_proxy": safe_price("XLI"),
    }

@st.cache_data(ttl=900)
def get_nifty_sector_data():
    sectors = {
        "IT": "^CNXIT", "Banking": "^NSEBANK", "FMCG": "^CNXFMCG",
        "Oil & Gas": "^CNXENERGY", "Pharma": "^CNXPHARMA",
        "Metals": "^CNXMETAL", "Infrastructure": "^CNXINFRA", "Gold": "GOLDBEES.NS"
    }
    performance = {}
    for name, ticker in sectors.items():
        try:
            hist = yf.Ticker(ticker).history(period="5d")
            if len(hist) >= 2:
                change = round(((hist['Close'].iloc[-1] - hist['Close'].iloc[-2]) / hist['Close'].iloc[-2]) * 100, 2)
                arrow = "📈" if change > 0 else "📉"
                performance[name] = f"{arrow} {'+' if change > 0 else ''}{change}%"
            else:
                performance[name] = "N/A"
        except Exception as exc:
            log_fetch_warning(f"Nifty sector data [{name}]", exc)
            performance[name] = "N/A"
    return performance

@st.cache_data(ttl=900)
def get_nifty_sector_changes():
    sectors = {
        "IT": "^CNXIT", "Banking": "^NSEBANK", "FMCG": "^CNXFMCG",
        "Oil & Gas": "^CNXENERGY", "Pharma": "^CNXPHARMA",
        "Metals": "^CNXMETAL", "Infrastructure": "^CNXINFRA", "Gold": "GOLDBEES.NS"
    }
    changes = {}
    for name, ticker in sectors.items():
        try:
            hist = yf.Ticker(ticker).history(period="5d")
            if len(hist) >= 2:
                changes[name] = round(((hist['Close'].iloc[-1] - hist['Close'].iloc[-2]) / hist['Close'].iloc[-2]) * 100, 2)
            else:
                changes[name] = 0.0
        except Exception as exc:
            log_fetch_warning(f"Nifty sector change [{name}]", exc)
            changes[name] = 0.0
    return changes

@st.cache_data(ttl=900)
def get_all_news():
    global_articles, indian_articles, seen = [], [], set()
    for cat in ["general", "forex", "merger"]:
        try:
            response = requests.get(
                "https://finnhub.io/api/v1/news",
                params={"category": cat, "token": FINNHUB_API_KEY},
                timeout=5,
            )
            response.raise_for_status()
            for article in response.json():
                append_article(
                    global_articles,
                    seen,
                    normalize_article(
                        headline=article.get("headline", ""),
                        summary=article.get("summary", ""),
                        url=article.get("url", ""),
                        image=article.get("image", ""),
                        source="Finnhub",
                        published_at=str(article.get("datetime", "")),
                        bucket=classify_news_bucket(
                            article.get("headline", ""), article.get("summary", "")
                        ),
                    ),
                )
        except Exception as exc:
            log_fetch_warning(f"Finnhub category [{cat}]", exc)
    try:
        response = requests.get(
            "https://newsdata.io/api/1/news",
            params={
                "apikey": NEWSDATA_API_KEY,
                "country": "in",
                "category": "business",
                "language": "en",
            },
            timeout=5,
        )
        response.raise_for_status()
        for article in response.json().get("results", []):
            append_article(
                indian_articles,
                seen,
                normalize_article(
                    headline=article.get("title", ""),
                    summary=article.get("description", ""),
                    url=article.get("link", ""),
                    image=article.get("image_url", ""),
                    source="NewsData",
                    published_at=article.get("pubDate", ""),
                    bucket=classify_news_bucket(
                        article.get("title", ""), article.get("description", "")
                    ),
                ),
            )
    except Exception as exc:
        log_fetch_warning("NewsData India business feed", exc)

    for article in fetch_marketaux_articles(
        "india business markets sector rotation rbi policy", limit=10, countries="in"
    ):
        append_article(global_articles, seen, article)

    for article in fetch_gnews_articles(
        "oil OPEC war sanctions crude geopolitical India markets", limit=10
    ):
        append_article(global_articles, seen, article)

    return global_articles[:15], indian_articles[:15]

SECTOR_SEARCH_QUERIES = {
    "Banking": [
        "RBI OR bank credit growth OR deposit growth OR NIM OR slippages OR HDFC Bank OR ICICI Bank OR SBI OR Kotak OR NBFC OR bond yields"
    ],
    "IT": [
        "TCS OR Infosys OR Wipro OR HCLTech OR AI spending OR outsourcing demand OR cloud deals OR Nasdaq OR US tech spending"
    ],
    "Oil & Gas": [
        "ONGC OR Reliance OR BPCL OR HPCL OR IOC OR crude oil OR OPEC OR refining margins OR sanctions"
    ],
    "Metals": [
        "Tata Steel OR JSW Steel OR Hindalco OR aluminium OR copper OR iron ore OR China demand OR LME"
    ],
    "Pharma": [
        "Sun Pharma OR Dr Reddy OR Cipla OR USFDA OR generic drugs OR drug approval OR API"
    ],
    "FMCG": [
        "HUL OR ITC OR Nestle India OR Britannia OR rural demand OR consumer spending OR input cost inflation"
    ],
    "Infrastructure": [
        "L&T OR IRB OR capex OR highway projects OR railway capex OR infrastructure spending OR order inflow"
    ],
    "Gold": [
        "gold prices OR bullion OR Titan OR Kalyan Jewellers OR jewellery demand OR ETF flows"
    ],
}

@st.cache_data(ttl=900)
def get_sector_news(sector_name, limit=10):
    queries = SECTOR_SEARCH_QUERIES.get(sector_name, [])
    articles, seen = [], set()
    if not queries:
        return []

    per_source_limit = max(4, min(6, limit))
    for query in queries:
        for article in fetch_marketaux_articles(query, limit=per_source_limit, countries="in"):
            append_article(articles, seen, article)
        for article in fetch_gnews_articles(query, limit=per_source_limit):
            append_article(articles, seen, article)

    articles.sort(key=lambda article: article.get("published_at", ""), reverse=True)
    return articles[:limit]

# ══════════════════════════════════════════════════════════════
# SLIMMED LLM ANALYSIS (Prompt reduced ~70%)
# ══════════════════════════════════════════════════════════════

@st.cache_data(ttl=900)
def analyze_with_llm(prices, nifty_data, selected_sectors, hybrid_results,
                     global_sentiment, sector_changes, deep_dive=False, sector_news=None,
                     sector_dossiers=None):
    """Polish a deterministic sector report with a compact writer prompt."""
    nifty_text = "\n".join(f"- Nifty {k}: {v}" for k, v in nifty_data.items())

    try:
        nq_hist = yf.Ticker("^IXIC").history(period="2d")
        nq_change = round(((nq_hist['Close'].iloc[-1] - nq_hist['Close'].iloc[-2]) / nq_hist['Close'].iloc[-2]) * 100, 2)
        nasdaq_text = f"{'+' if nq_change > 0 else ''}{nq_change}%"
    except Exception as exc:
        log_fetch_warning("Nasdaq context fetch", exc)
        nasdaq_text = "N/A"
    market_context = build_market_context_payload(prices, global_sentiment, nasdaq_text)
    sector_payloads = build_sector_analysis_payloads(
        selected_sectors, hybrid_results, sector_dossiers or {}, sector_changes, nifty_data, sector_news or {}
    )
    deterministic_report = render_sector_report(sector_payloads, deep_dive=deep_dive)
    system_prompt, user_prompt = sector_writer_prompts(market_context, deterministic_report, deep_dive)

    if deep_dive:
        try:
            response = gemini_client.models.generate_content(
                model="models/gemini-2.5-flash", contents=f"{system_prompt}\n\n{user_prompt}")
            polished = response.text
            is_valid, _issues = validate_sector_report(polished, sector_payloads, deep_dive)
            return polished if is_valid else deterministic_report
        except Exception as exc:
            log_fetch_warning("Gemini analysis", exc)
            return deterministic_report
    else:
        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant", temperature=0.0, max_tokens=1000,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}])
            polished = response.choices[0].message.content
            is_valid, _issues = validate_sector_report(polished, sector_payloads, deep_dive)
            return polished if is_valid else deterministic_report
        except Exception as exc:
            log_fetch_warning("Groq analysis", exc)
            return deterministic_report

# ══════════════════════════════════════════════════════════════
# UI HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════

def render_metric_card(label, value, pts, pct):
    sign = "+" if pts > 0 else ""
    cls = "metric-delta-up" if pts > 0 else "metric-delta-down"
    arrow = "▲" if pts > 0 else "▼"
    return f"""
    <div class="metric-box">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="{cls}">{arrow} {sign}{pts} ({sign}{pct}%)</div>
    </div>"""

def render_signal_card(hybrid_signal):
    hs = hybrid_signal
    if "Invest" in hs.signal:
        card_class = "signal-card-invest"
        accent = "#00e676"
        pulse = "rally-alert" if hs.rally_alert else ""
    elif "Avoid" in hs.signal:
        card_class = "signal-card-avoid"
        accent = "#ff1744"
        pulse = "crash-warning" if hs.crash_warning else ""
    else:
        card_class = "signal-card-hold"
        accent = "#ffab00"
        pulse = ""

    conf_pct = int(hs.confidence * 100)
    conf_color = accent

    # Color-coded momentum/volume/sentiment mini-bars
    def score_color(score):
        if score >= 0.65: return "#00e676"
        elif score >= 0.45: return "#ffab00"
        else: return "#ff1744"

    m_score = getattr(hs, "momentum_score", 0.5)
    v_score = getattr(hs, "volume_score", 0.5)

    m_color = score_color(m_score)
    v_color = score_color(v_score)

    reasoning_html = ""
    for r in hs.reasoning[:6]:
        reasoning_html += f'<div style="color:#aaa;font-size:12px;padding:2px 0;">  {r}</div>'

    alert_html = ""
    if hs.crash_warning:
        alert_html = '<div style="background:rgba(255,23,68,0.15);border:1px solid rgba(255,23,68,0.3);border-radius:8px;padding:8px;margin-top:8px;color:#ff6b6b;font-weight:600;text-align:center;">🚨 CRASH WARNING — Momentum + Volume + Technicals all bearish</div>'
    elif hs.rally_alert:
        alert_html = '<div style="background:rgba(0,230,118,0.15);border:1px solid rgba(0,230,118,0.3);border-radius:8px;padding:8px;margin-top:8px;color:#69f0ae;font-weight:600;text-align:center;">🚀 RALLY ALERT — Momentum + Volume + Technicals all bullish</div>'

    # Agreement badge
    agreement_display = hs.agreement
    agreement_color = "#aaa"
    if hs.agreement == "DIVERGENCE_BULLISH":
        agreement_display = "🔥 BULLISH DIVERGENCE"
        agreement_color = "#00e676"
    elif hs.agreement == "DIVERGENCE_BEARISH":
        agreement_display = "⚠️ BEARISH DIVERGENCE"
        agreement_color = "#ff1744"
    elif hs.agreement == "ALIGNED":
        agreement_color = "#00e676"
    elif hs.agreement == "CONFLICT":
        agreement_color = "#ff1744"

    return f"""
    <div class="{card_class} {pulse}">
        <div style="display:flex;justify-content:space-between;align-items:center;">
            <div>
                <div style="font-size:20px;font-weight:700;color:#e8e8f0;">{hs.sector}</div>
                <div style="font-size:28px;font-weight:800;color:{accent};margin-top:4px;">{hs.signal}</div>
            </div>
            <div style="text-align:right;">
                <div style="font-size:36px;font-weight:800;color:{accent};">{conf_pct}%</div>
                <div style="font-size:11px;color:#888;text-transform:uppercase;">Confidence</div>
            </div>
        </div>
        <div style="margin-top:12px;">
            <div class="conf-bar-bg"><div class="conf-bar-fill" style="width:{conf_pct}%;background:{conf_color};"></div></div>
        </div>
        <div style="display:flex;gap:8px;margin-top:12px;flex-wrap:wrap;">
            <div style="flex:1;min-width:70px;background:rgba(255,255,255,0.03);border-radius:8px;padding:8px;border-left:3px solid {m_color};">
                <div style="font-size:10px;color:#888;text-transform:uppercase;">📈 Momentum</div>
                <div style="font-size:16px;font-weight:700;color:{m_color};">{m_score:.0%}</div>
                <div style="font-size:10px;color:#666;">40% weight</div>
            </div>
            <div style="flex:1;min-width:70px;background:rgba(255,255,255,0.03);border-radius:8px;padding:8px;">
                <div style="font-size:10px;color:#888;text-transform:uppercase;">⚙️ Technical</div>
                <div style="font-size:14px;font-weight:600;color:#e8e8f0;">{hs.technical_direction}</div>
                <div style="font-size:10px;color:#666;">25% · {hs.technical_confidence:.0%}</div>
            </div>
            <div style="flex:1;min-width:70px;background:rgba(255,255,255,0.03);border-radius:8px;padding:8px;border-left:3px solid {v_color};">
                <div style="font-size:10px;color:#888;text-transform:uppercase;">📊 Volume</div>
                <div style="font-size:16px;font-weight:700;color:{v_color};">{v_score:.0%}</div>
                <div style="font-size:10px;color:#666;">20% weight</div>
            </div>
            <div style="flex:1;min-width:70px;background:rgba(255,255,255,0.03);border-radius:8px;padding:8px;">
                <div style="font-size:10px;color:#888;text-transform:uppercase;">🧠 Sentiment</div>
                <div style="font-size:14px;font-weight:600;color:#e8e8f0;">{hs.sentiment_label.title()}</div>
                <div style="font-size:10px;color:#666;">15% · {hs.sentiment_score:.0%}</div>
            </div>
        </div>
        <div style="margin-top:8px;text-align:center;">
            <span style="font-size:12px;font-weight:600;color:{agreement_color};padding:3px 10px;background:rgba(255,255,255,0.05);border-radius:12px;">{agreement_display}</span>
        </div>
        {reasoning_html}
        {alert_html}
    </div>"""


def render_evidence_panel(dossier):
    taxonomy = ", ".join(dossier.get("taxonomy", [])) if dossier.get("taxonomy") else "none"
    evidence_html = ""
    for item in dossier.get("ranked_evidence", []):
        evidence_html += f"""
        <div style="padding:10px 0;border-top:1px solid rgba(255,255,255,0.06);">
            <div style="display:flex;justify-content:space-between;gap:12px;align-items:flex-start;">
                <div style="flex:1;">
                    <div style="color:#e8e8f0;font-weight:600;font-size:13px;">{item.get('headline', '')}</div>
                    <div style="color:#888;font-size:11px;margin-top:4px;">{item.get('reason_category', '').title()} · {item.get('source', '')} · {item.get('published_at', '')}</div>
                    <div style="color:#aaa;font-size:12px;margin-top:6px;">{item.get('summary', '')}</div>
                </div>
                <div style="min-width:86px;text-align:right;">
                    <div style="color:#69f0ae;font-weight:700;font-size:15px;">{int(item.get('reason_score', 0) * 100)}%</div>
                    <div style="color:#777;font-size:10px;">reason score</div>
                </div>
            </div>
        </div>"""

    if not evidence_html:
        evidence_html = '<div style="color:#888;font-size:12px;">No ranked sector-specific evidence. Current explanation should rely on technical/flow context.</div>'

    return f"""
    <div class="glass-card" style="padding:16px;">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;">
            <div>
                <div style="font-size:18px;font-weight:700;color:#e8e8f0;">{dossier.get('sector', '')}</div>
                <div style="font-size:12px;color:#69f0ae;margin-top:4px;">{dossier.get('move_type', 'MIXED')}</div>
            </div>
            <div style="font-size:12px;color:#888;text-align:right;">{dossier.get('evidence_state', 'SUFFICIENT_EVIDENCE')}</div>
        </div>
        <div style="margin-top:8px;color:#888;font-size:12px;">taxonomy: {taxonomy}</div>
        <div style="margin-top:12px;color:#e8e8f0;font-size:13px;"><strong>Primary:</strong> {dossier.get('primary_driver', '')}</div>
        <div style="margin-top:6px;color:#e8e8f0;font-size:13px;"><strong>Secondary:</strong> {dossier.get('secondary_driver', '')}</div>
        <div style="margin-top:6px;color:#e8e8f0;font-size:13px;"><strong>Technical:</strong> {dossier.get('technical_confirmation', '')}</div>
        <div style="margin-top:6px;color:#e8e8f0;font-size:13px;"><strong>Pressure:</strong> {dossier.get('pressure_context', '')}</div>
        <div style="margin-top:6px;color:#888;font-size:13px;"><strong>Causality:</strong> {dossier.get('causality_note', '')}</div>
        <div style="margin-top:6px;color:#e8e8f0;font-size:13px;"><strong>Peers:</strong> {dossier.get('peer_snapshot', '')}</div>
        <div style="margin-top:6px;color:#ffab00;font-size:13px;"><strong>Risk:</strong> {dossier.get('key_risk', '')}</div>
        <div style="margin-top:12px;">{evidence_html}</div>
    </div>"""


def render_stock_spotlight(stock_dossier, stock_report):
    escaped_stock_report = escape(stock_report)
    taxonomy = ", ".join(stock_dossier.get("taxonomy", [])) if stock_dossier.get("taxonomy") else "none"
    evidence_rows = ""
    for item in stock_dossier.get("ranked_evidence", []):
        evidence_rows += f"""
        <div style="padding:10px 0;border-top:1px solid rgba(255,255,255,0.06);">
            <div style="display:flex;justify-content:space-between;gap:12px;">
                <div style="flex:1;">
                    <div style="color:#e8e8f0;font-weight:600;font-size:13px;">{item.get('headline', '')}</div>
                    <div style="color:#888;font-size:11px;margin-top:4px;">{item.get('reason_category', '')} · {item.get('source', '')} · {item.get('published_at', '')}</div>
                </div>
                <div style="color:#69f0ae;font-weight:700;font-size:14px;">{int(item.get('reason_score', 0) * 100)}%</div>
            </div>
        </div>"""

    if not evidence_rows:
        evidence_rows = '<div style="color:#888;font-size:12px;">No strong stock-specific article cluster. This move is being treated as technical/flow-led.</div>'

    return f"""
    <div class="glass-card" style="padding:18px;">
        <div style="display:flex;justify-content:space-between;gap:12px;align-items:flex-start;">
            <div>
                <div style="font-size:20px;font-weight:700;color:#e8e8f0;">{stock_dossier['stock_name']} ({stock_dossier['ticker']})</div>
                <div style="font-size:12px;color:#69f0ae;margin-top:4px;">{stock_dossier['move_type']} · {stock_dossier['evidence_state']}</div>
            </div>
            <div style="text-align:right;">
                <div style="font-size:24px;font-weight:800;color:#e8e8f0;">{stock_dossier['daily_change']:+.2f}%</div>
                <div style="font-size:11px;color:#888;">today</div>
            </div>
        </div>
        <div style="margin-top:10px;color:#888;font-size:12px;">taxonomy: {taxonomy}</div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-top:12px;">
            <div style="background:rgba(255,255,255,0.03);padding:10px;border-radius:10px;"><div style="font-size:10px;color:#888;">VS SECTOR</div><div style="font-size:18px;font-weight:700;color:#e8e8f0;">{stock_dossier['relative_strength_vs_sector']:+.2f}%</div></div>
            <div style="background:rgba(255,255,255,0.03);padding:10px;border-radius:10px;"><div style="font-size:10px;color:#888;">VS NIFTY</div><div style="font-size:18px;font-weight:700;color:#e8e8f0;">{stock_dossier['relative_strength_vs_nifty']:+.2f}%</div></div>
            <div style="background:rgba(255,255,255,0.03);padding:10px;border-radius:10px;"><div style="font-size:10px;color:#888;">TECHNICAL</div><div style="font-size:12px;color:#e8e8f0;">{stock_dossier['technical_confirmation']}</div></div>
        </div>
        <div style="margin-top:12px;color:#e8e8f0;font-size:13px;"><strong>Primary:</strong> {stock_dossier['primary_driver']}</div>
        <div style="margin-top:6px;color:#e8e8f0;font-size:13px;"><strong>Secondary:</strong> {stock_dossier['secondary_driver']}</div>
        <div style="margin-top:6px;color:#e8e8f0;font-size:13px;"><strong>Pressure:</strong> {stock_dossier['pressure_context']}</div>
        <div style="margin-top:6px;color:#888;font-size:13px;"><strong>Causality:</strong> {stock_dossier['causality_note']}</div>
        <div style="margin-top:6px;color:#e8e8f0;font-size:13px;"><strong>Peers:</strong> {stock_dossier['peer_snapshot']}</div>
        <div style="margin-top:6px;color:#ffab00;font-size:13px;"><strong>Risk:</strong> {stock_dossier['key_risk']}</div>
        <div style="margin-top:14px;color:#e8e8f0;font-size:13px;white-space:pre-wrap;">{escaped_stock_report}</div>
        <div style="margin-top:12px;">{evidence_rows}</div>
    </div>"""


def render_fear_greed_gauge(fg_data):
    score = fg_data["score"]
    label = fg_data["label"]
    if score >= 60: color = "#00e676"
    elif score >= 40: color = "#ffab00"
    else: color = "#ff1744"

    components_html = ""
    for k, v in fg_data.get("components", {}).items():
        components_html += f'<div style="display:flex;justify-content:space-between;padding:3px 0;"><span style="color:#888;font-size:12px;">{k.replace("_", " ").title()}</span><span style="color:#e8e8f0;font-size:12px;font-weight:600;">{v}</span></div>'

    return f"""
    <div class="glass-card">
        <div class="fg-gauge">
            <div style="font-size:12px;color:#888;text-transform:uppercase;letter-spacing:2px;">Market Mood</div>
            <div class="fg-score" style="color:{color};">{score}</div>
            <div class="fg-label" style="color:{color};">{label}</div>
            <div style="margin-top:16px;max-width:200px;margin-left:auto;margin-right:auto;">
                <div class="conf-bar-bg" style="height:10px;">
                    <div class="conf-bar-fill" style="width:{score}%;background:linear-gradient(90deg, #ff1744, #ffab00, #00e676);"></div>
                </div>
            </div>
            <div style="margin-top:16px;">{components_html}</div>
        </div>
    </div>"""

def create_sentiment_gauge(sentiment_data):
    pos = sentiment_data.get("positive_pct", 0)
    neg = sentiment_data.get("negative_pct", 0)
    neu = sentiment_data.get("neutral_pct", 0)
    fig = go.Figure(go.Bar(
        x=[pos, neu, neg],
        y=["Bullish", "Neutral", "Bearish"],
        orientation='h',
        marker_color=["#00e676", "#ffab00", "#ff1744"],
        text=[f"{pos:.0f}%", f"{neu:.0f}%", f"{neg:.0f}%"],
        textposition='auto',
        textfont=dict(color="white", size=14),
    ))
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8e8f0"), height=180, margin=dict(l=60,r=20,t=10,b=10),
        xaxis=dict(showgrid=False, showticklabels=False, range=[0, 100]),
        yaxis=dict(showgrid=False),
    )
    return fig

def create_sector_heatmap(nifty_data):
    sectors = list(nifty_data.keys())
    values = []
    for v in nifty_data.values():
        try:
            values.append(float(v.replace("📈","").replace("📉","").replace("%","").replace("+","").strip()))
        except (AttributeError, ValueError):
            values.append(0)

    colors = ["#ff1744" if v < -1 else "#ff5252" if v < 0 else "#00c853" if v > 1 else "#69f0ae" for v in values]
    fig = go.Figure(go.Bar(
        x=values, y=sectors, orientation='h', marker_color=colors,
        text=[f"{v:+.2f}%" for v in values], textposition='auto',
        textfont=dict(color="white", size=13, family="Inter"),
    ))
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8e8f0", family="Inter"), height=300,
        margin=dict(l=80,r=20,t=10,b=10),
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", title="% Change"),
        yaxis=dict(showgrid=False),
    )
    return fig

# ══════════════════════════════════════════════════════════════
# MAIN APP FLOW
# ══════════════════════════════════════════════════════════════

# Auto-load market data
with st.spinner("🌍 Loading live market data..."):
    prices = get_commodity_prices()
    nifty_data = get_nifty_sector_data()
    sector_changes = get_nifty_sector_changes()

try:
    nq_hist = yf.Ticker("^IXIC").history(period="2d")
    nq_change = round(((nq_hist['Close'].iloc[-1] - nq_hist['Close'].iloc[-2]) / nq_hist['Close'].iloc[-2]) * 100, 2)
    nasdaq_text = f"{'+' if nq_change > 0 else ''}{nq_change}%"
except Exception as exc:
    log_fetch_warning("Nasdaq dashboard fetch", exc)
    nasdaq_text = "N/A"

ist = pytz.timezone('Asia/Kolkata')
now = datetime.now(ist).strftime("%d %b %Y, %I:%M %p IST")

def get_delta(hist):
    if len(hist) >= 2:
        prev, today = hist['Close'].iloc[-2], hist['Close'].iloc[-1]
        return round(today, 2), round(today - prev, 2), round(((today - prev) / prev) * 100, 2)
    return 0, 0, 0

# ── REPORT MODE ──
if generate:
    if not selected:
        st.warning("Please select at least one sector!")
    else:
        if st.button("⬅ Back to Dashboard"):
            st.rerun()

        # Step 1: Fetch news
        with st.spinner("📰 Fetching latest news..."):
            global_articles, indian_articles = get_all_news()
            sector_news = {}
            for sector in selected:
                sector_news[sector] = get_sector_news(sector)

        # Step 2: Run FinBERT sentiment analysis
        with st.spinner("🧠 Running FinBERT sentiment analysis..."):
            engine = load_sentiment_engine_v2()
            all_headlines = [
                f"{article['headline']}. {article.get('summary', '')}".strip()
                for article in global_articles + indian_articles
            ]
            global_sentiment = engine.analyze_batch(all_headlines)
            nifty_50_change = get_nifty_50_change()

        # Step 3: Run technical guardrails
        with st.spinner("⚙️ Computing technical guardrails (RSI, MA, Volume)..."):
            tg = load_technical_guardrails()
            technical_results = {}
            for sector in selected:
                technical_results[sector] = tg.analyze_sector(sector)

        # Step 4: Run hybrid signal combiner
        with st.spinner("⚡ Combining signals — Hybrid ML engine..."):
            combiner = load_signal_combiner()
            hybrid_results = {}
            sector_dossiers = {}
            for sector in selected:
                # Use direct sector retrieval first; fall back to broad market context only if needed.
                sector_articles = annotate_articles_with_horizon(list(sector_news.get(sector, [])))
                if len(sector_articles) < 4:
                    sector_articles += annotate_articles_with_horizon(global_articles + indian_articles)
                sector_sentiment = engine.analyze_sector_headlines(sector_articles, sector)

                daily_change = sector_changes.get(sector, 0.0)
                hybrid_results[sector] = combiner.combine_signals(
                    technical=technical_results[sector],
                    sentiment=sector_sentiment,
                    sector=sector,
                    daily_change_pct=daily_change,
                )
                sector_dossiers[sector] = build_sector_driver_dossier(
                    sector,
                    technical_results[sector],
                    sector_sentiment,
                    daily_change,
                )

            # Fear & Greed
            fg_data = combiner.compute_fear_greed(
                list(hybrid_results.values()), global_sentiment)

        stock_dossier = None
        stock_report = ""
        if selected_stock:
            spotlight_sector, spotlight_ticker = selected_stock
            stock_name = STOCK_PICK_REASONS.get(spotlight_ticker, {}).get("name", spotlight_ticker.replace(".NS", ""))
            stock_analysis = next(
                (
                    stock for stock in technical_results.get(spotlight_sector, {}).get("stock_analyses", [])
                    if stock.get("ticker") == spotlight_ticker
                ),
                None,
            )
            if stock_analysis:
                stock_articles = get_stock_news(spotlight_ticker, stock_name, spotlight_sector)
                stock_dossier = build_stock_driver_dossier(
                    spotlight_sector,
                    spotlight_ticker,
                    stock_name,
                    stock_analysis,
                    sector_dossiers.get(spotlight_sector, {}),
                    sector_changes.get(spotlight_sector, 0.0),
                    nifty_50_change,
                    stock_articles,
                    engine,
                )
                stock_report = analyze_stock_with_llm(stock_dossier, deep_dive=deep_dive)

        # ── RENDER: Signal Cards ──
        st.markdown("""<div style="text-align:center;margin:20px 0;">
            <h2 style="font-size:28px;font-weight:800;color:#e8e8f0;">⚡ Momentum-First Signal Dashboard</h2>
            <p style="color:#888;font-size:13px;">40% Momentum · 25% Technical · 20% Volume · 15% Sentiment</p>
        </div>""", unsafe_allow_html=True)

        # Fear & Greed + Sentiment Overview
        col_fg, col_sent = st.columns([1, 2])
        with col_fg:
            st.markdown(render_fear_greed_gauge(fg_data), unsafe_allow_html=True)
        with col_sent:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("#### 🧠 FinBERT News Sentiment")
            st.plotly_chart(create_sentiment_gauge(global_sentiment), width="stretch", config={"displayModeBar": False})
            st.caption(f"Analyzed {global_sentiment.get('headline_count', 0)} headlines with ProsusAI/FinBERT")
            st.markdown('</div>', unsafe_allow_html=True)

        st.divider()

        # Signal Cards Grid
        st.markdown("### 🎯 Sector Signals")
        cols = st.columns(min(len(selected), 3))
        for i, sector in enumerate(selected):
            with cols[i % min(len(selected), 3)]:
                st.markdown(render_signal_card(hybrid_results[sector]), unsafe_allow_html=True)

        st.markdown("### 🧾 Driver Evidence")
        for sector in selected:
            with st.expander(f"{sector} evidence stack", expanded=False):
                st.markdown(render_evidence_panel(sector_dossiers[sector]), unsafe_allow_html=True)

        if stock_dossier:
            st.markdown("### 📌 Stock Spotlight")
            st.markdown(render_stock_spotlight(stock_dossier, stock_report), unsafe_allow_html=True)

        st.divider()

        # News sections
        if show_global and global_articles:
            with st.expander("🌐 Global News Today", expanded=False):
                for a in global_articles[:10]:
                    sent = engine.analyze_headline(a['headline'])
                    sent_color = "#00e676" if sent['label'] == 'positive' else "#ff1744" if sent['label'] == 'negative' else "#ffab00"
                    st.markdown(f"""
                    <div class="glass-card" style="padding:12px;margin:4px 0;">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <a href="{a['url']}" target="_blank" style="color:#e8e8f0;text-decoration:none;font-weight:500;flex:1;">{a['headline']}</a>
                            <span style="color:{sent_color};font-size:12px;font-weight:700;padding:3px 8px;background:rgba(255,255,255,0.05);border-radius:12px;margin-left:8px;white-space:nowrap;">
                                {sent['label'].upper()} {sent['score']:.0%}
                            </span>
                        </div>
                    </div>""", unsafe_allow_html=True)

        if show_indian and indian_articles:
            with st.expander("📰 Indian Market News", expanded=False):
                for a in indian_articles[:10]:
                    sent = engine.analyze_headline(a['headline'])
                    sent_color = "#00e676" if sent['label'] == 'positive' else "#ff1744" if sent['label'] == 'negative' else "#ffab00"
                    st.markdown(f"""
                    <div class="glass-card" style="padding:12px;margin:4px 0;">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <a href="{a['url']}" target="_blank" style="color:#e8e8f0;text-decoration:none;font-weight:500;flex:1;">{a['headline']}</a>
                            <span style="color:{sent_color};font-size:12px;font-weight:700;padding:3px 8px;background:rgba(255,255,255,0.05);border-radius:12px;margin-left:8px;white-space:nowrap;">
                                {sent['label'].upper()} {sent['score']:.0%}
                            </span>
                        </div>
                    </div>""", unsafe_allow_html=True)

        st.divider()

        # AI Deep Analysis
        with st.expander("🤖 AI Analysis Report" if not deep_dive else "🔬 Deep Institutional Report", expanded=True):
            with st.spinner("🤖 Generating analysis..." if not deep_dive else "🔬 Compiling institutional report..."):
                report = analyze_with_llm(
                    prices, nifty_data, selected, hybrid_results,
                    global_sentiment, sector_changes, deep_dive,
                    sector_news=sector_news,
                    sector_dossiers=sector_dossiers)
            st.markdown(report.replace("$", "\\$"))

        eval_run_timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        eval_cases = build_evaluation_cases(eval_run_timestamp, sector_dossiers, stock_dossier=stock_dossier)
        if st.button("🧪 Save Evaluation Snapshot"):
            output_path = append_evaluation_cases(eval_cases)
            st.success(f"Saved {len(eval_cases)} cases to {output_path.name}")

# ── DASHBOARD MODE ──
else:
    col_r1, col_r2 = st.columns([6, 1])
    with col_r1:
        st.caption(f"🕐 Last updated: {now}")
    with col_r2:
        if st.button("🔄 Refresh"):
            st.cache_data.clear()
            st.rerun()

    # Market Snapshot
    st.markdown("""<div class="glass-card" style="padding:24px;">
        <h3 style="color:#e8e8f0;margin-top:0;">📊 Market Snapshot</h3>
    """, unsafe_allow_html=True)

    st.markdown("##### 🇮🇳 Indian Indices")
    c1, c2, c3, c4 = st.columns(4)
    n_v, n_p, n_pc = get_delta(yf.Ticker("^NSEI").history(period="2d"))
    s_v, s_p, s_pc = get_delta(yf.Ticker("^BSESN").history(period="2d"))
    b_v, b_p, b_pc = get_delta(yf.Ticker("^NSEBANK").history(period="2d"))
    i_v, i_p, i_pc = get_delta(yf.Ticker("^CNXIT").history(period="2d"))
    with c1: st.markdown(render_metric_card("NIFTY 50", f"{n_v:,}" if n_v else "N/A", n_p, n_pc), unsafe_allow_html=True)
    with c2: st.markdown(render_metric_card("SENSEX", f"{s_v:,}" if s_v else "N/A", s_p, s_pc), unsafe_allow_html=True)
    with c3: st.markdown(render_metric_card("BANK NIFTY", f"{b_v:,}" if b_v else "N/A", b_p, b_pc), unsafe_allow_html=True)
    with c4: st.markdown(render_metric_card("NIFTY IT", f"{i_v:,}" if i_v else "N/A", i_p, i_pc), unsafe_allow_html=True)

    st.markdown("##### 🌍 Global Indices")
    c1, c2, c3, c4 = st.columns(4)
    sp_v, sp_p, sp_pc = get_delta(yf.Ticker("^GSPC").history(period="2d"))
    nq_v, nq_p, nq_pc = get_delta(yf.Ticker("^IXIC").history(period="2d"))
    dw_v, dw_p, dw_pc = get_delta(yf.Ticker("^DJI").history(period="2d"))
    ft_v, ft_p, ft_pc = get_delta(yf.Ticker("^FTSE").history(period="2d"))
    with c1: st.markdown(render_metric_card("S&P 500", f"{sp_v:,}" if sp_v else "N/A", sp_p, sp_pc), unsafe_allow_html=True)
    with c2: st.markdown(render_metric_card("NASDAQ", f"{nq_v:,}" if nq_v else "N/A", nq_p, nq_pc), unsafe_allow_html=True)
    with c3: st.markdown(render_metric_card("DOW JONES", f"{dw_v:,}" if dw_v else "N/A", dw_p, dw_pc), unsafe_allow_html=True)
    with c4: st.markdown(render_metric_card("FTSE 100", f"{ft_v:,}" if ft_v else "N/A", ft_p, ft_pc), unsafe_allow_html=True)

    st.markdown("##### 🛢️ Commodities & Forex")
    c1, c2, c3, c4 = st.columns(4)
    g_v, g_p, g_pc = get_delta(yf.Ticker("GC=F").history(period="5d"))
    o_v, o_p, o_pc = get_delta(yf.Ticker("CL=F").history(period="5d"))
    r_v, r_p, r_pc = get_delta(yf.Ticker("INR=X").history(period="5d"))
    sv_v, sv_p, sv_pc = get_delta(yf.Ticker("SI=F").history(period="5d"))
    with c1: st.markdown(render_metric_card("🥇 GOLD $/oz", f"${g_v}", g_p, g_pc), unsafe_allow_html=True)
    with c2: st.markdown(render_metric_card("🛢️ CRUDE $/bbl", f"${o_v}", o_p, o_pc), unsafe_allow_html=True)
    with c3: st.markdown(render_metric_card("💱 USD/INR", f"₹{r_v}", r_p, r_pc), unsafe_allow_html=True)
    with c4: st.markdown(render_metric_card("🥈 SILVER $/oz", f"${sv_v}", sv_p, sv_pc), unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)
    st.divider()

    # Sector Heatmap
    st.markdown("### 📈 Sector Performance")
    st.plotly_chart(create_sector_heatmap(nifty_data), width="stretch", config={"displayModeBar": False})

    st.divider()
    st.markdown("""<div class="glass-card" style="text-align:center;padding:30px;">
        <div style="font-size:18px;color:#888;">👈 Select sectors from the sidebar</div>
        <div style="font-size:14px;color:#666;margin-top:8px;">Click <b>Generate Report</b> to run the Hybrid ML Analysis</div>
        <div style="margin-top:16px;display:flex;justify-content:center;gap:20px;">
            <span style="color:#00e676;">🧠 FinBERT NLP</span>
            <span style="color:#2979ff;">⚙️ RSI + MA + Volume</span>
            <span style="color:#7c4dff;">⚡ Hybrid Combiner</span>
        </div>
    </div>""", unsafe_allow_html=True)

# Force Streamlit reload to clear cached imported modules
