import streamlit as st
import yfinance as yf
import requests
import plotly.graph_objects as go
from groq import Groq
from google import genai as google_genai
from datetime import datetime
import pytz
import streamlit.components.v1 as components

# ── Local ML modules ──
from sentiment_engine import SentimentEngine
from technical_guardrails import TechnicalGuardrails
from momentum_signal_combiner import HybridSignalCombiner
from deep_dive_briefs import build_deep_dive_briefs

# ── API Keys (prefer Streamlit secrets, fallback to .env) ──
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

def get_secret(name: str, default: str = "") -> str:
    try:
        return st.secrets.get(name, os.environ.get(name, default))
    except Exception:
        return os.environ.get(name, default)

FINNHUB_API_KEY = get_secret("FINNHUB_API_KEY")
GROQ_API_KEY = get_secret("GROQ_API_KEY")
NEWSDATA_API_KEY = get_secret("NEWSDATA_API_KEY")
MARKETAUX_API_KEY = get_secret("MARKETAUX_API_KEY")
GNEWS_API_KEY = get_secret("GNEWS_API_KEY")
GEMINI_API_KEY = get_secret("GEMINI_API_KEY")

client = Groq(api_key=GROQ_API_KEY)
gemini_client = google_genai.Client(api_key=GEMINI_API_KEY)

# ── ML Engine Singletons (cached) ──
@st.cache_resource
def load_sentiment_engine():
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
if _os.path.exists(_logo_path):
    with open(_logo_path, "rb") as _f:
        _logo_b64 = base64.b64encode(_f.read()).decode()

# ── Header ──
if _logo_b64:
    _header_logo = f'<img src="data:image/png;base64,{_logo_b64}" style="width:60px;height:60px;border-radius:14px;margin-right:14px;vertical-align:middle;">'
else:
    _header_logo = '<span style="font-size:50px;margin-right:10px;">🌍</span>'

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
_sidebar_logo_html = f'<img src="data:image/png;base64,{_logo_b64}" style="width:36px;height:36px;border-radius:8px;vertical-align:middle;margin-right:8px;">' if _os.path.exists(_logo_path) else '🌍'
st.sidebar.markdown(f'{_sidebar_logo_html} <span style="font-size:18px;font-weight:700;vertical-align:middle;">GeoAlpha</span>', unsafe_allow_html=True)
st.sidebar.markdown("### Select Sectors")
all_sectors = {
    "💻 IT": "IT", "⛽ Oil & Gas": "Oil & Gas", "🏦 Banking": "Banking",
    "🛒 FMCG": "FMCG", "⚙️ Metals": "Metals", "💊 Pharma": "Pharma",
    "🏗️ Infrastructure": "Infrastructure", "🥇 Gold": "Gold"
}
selected = [v for l, v in all_sectors.items() if st.sidebar.checkbox(l, value=False)]

st.sidebar.divider()
st.sidebar.markdown("### News Display")
show_global = st.sidebar.checkbox("🌐 Show Global News", value=True)
show_indian = st.sidebar.checkbox("📰 Show Indian News", value=True)

st.sidebar.divider()
st.sidebar.markdown("### Analysis Depth")
deep_dive = st.sidebar.checkbox("🔬 Deep Dive Mode", value=False)
st.sidebar.caption("Institutional-grade report with Gemini 2.5 Flash")

st.sidebar.divider()
generate = st.sidebar.button("🔍 Generate Report", width="stretch")
# ══════════════════════════════════════════════════════════════
# DATA FETCHING FUNCTIONS
# ══════════════════════════════════════════════════════════════

@st.cache_data(ttl=900)
def get_commodity_prices():
    def safe_price(ticker):
        try:
            hist = yf.Ticker(ticker).history(period="5d")
            return round(hist['Close'].iloc[-1], 2) if len(hist) >= 1 else "N/A"
        except:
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
        "Metals": "^CNXMETAL", "Infra": "^CNXINFRA", "Gold": "GOLDBEES.NS"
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
        except:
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
        except:
            changes[name] = 0.0
    return changes

def coerce_text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, dict):
        preferred = [
            value.get("headline"),
            value.get("title"),
            value.get("summary"),
            value.get("description"),
            value.get("content"),
            value.get("text"),
            value.get("name"),
        ]
        joined = " ".join(coerce_text(item).strip() for item in preferred if item).strip()
        if joined:
            return joined
    if isinstance(value, (list, tuple, set)):
        return " ".join(coerce_text(item).strip() for item in value if item).strip()
    return str(value)

@st.cache_data(ttl=900)
def get_all_news():
    global_articles, indian_articles, seen = [], [], set()

    def article_key(headline):
        return " ".join(coerce_text(headline).lower().split())

    for cat in ["general", "forex", "merger"]:
        try:
            r = requests.get(
                "https://finnhub.io/api/v1/news",
                params={"category": cat, "token": FINNHUB_API_KEY},
                timeout=5,
            )
            for a in r.json():
                h = coerce_text(a.get('headline', ''))
                key = article_key(h)
                if h and key not in seen:
                    seen.add(key)
                    global_articles.append({
                        "headline": h,
                        "summary": coerce_text(a.get('summary', '')),
                        "url": a.get('url', ''),
                        "image": a.get('image', ''),
                        "source": "Finnhub",
                    })
        except: continue
    try:
        r = requests.get(
            "https://newsdata.io/api/1/news",
            params={
                "apikey": NEWSDATA_API_KEY,
                "country": "in",
                "category": "business",
                "language": "en",
            },
            timeout=5,
        )
        for a in r.json().get('results', []):
            h = coerce_text(a.get('title', ''))
            key = article_key(h)
            if h and key not in seen:
                seen.add(key)
                indian_articles.append({
                    "headline": h,
                    "summary": coerce_text(a.get('description', '') or a.get('content', '')),
                    "url": a.get('link', ''),
                    "image": a.get('image_url', ''),
                    "source": "NewsData",
                })
    except: pass
    try:
        r = requests.get(
            "https://api.marketaux.com/v1/news/all",
            params={
                "api_token": MARKETAUX_API_KEY,
                "countries": "in",
                "filter_entities": "true",
                "language": "en",
                "limit": 10,
            },
            timeout=5,
        )
        for a in r.json().get('data', []):
            h = coerce_text(a.get('title', ''))
            key = article_key(h)
            if h and key not in seen:
                seen.add(key)
                global_articles.append({
                    "headline": h,
                    "summary": coerce_text(a.get('description', '')),
                    "url": a.get('url', ''),
                    "image": a.get('image_url', ''),
                    "source": "MarketAux",
                })
    except: pass
    try:
        r = requests.get(
            "https://gnews.io/api/v4/search",
            params={
                "q": "oil OPEC war sanctions crude geopolitical",
                "lang": "en",
                "max": 10,
                "apikey": GNEWS_API_KEY,
            },
            timeout=5,
        )
        for a in r.json().get('articles', []):
            h = coerce_text(a.get('title', ''))
            key = article_key(h)
            if h and key not in seen:
                seen.add(key)
                global_articles.append({
                    "headline": h,
                    "summary": coerce_text(a.get('description', '')),
                    "url": a.get('url', ''),
                    "image": a.get('image', ''),
                    "source": "GNews",
                })
    except: pass
    return global_articles[:15], indian_articles[:15]

SECTOR_QUERY_CONFIG = {
    "Metals": [
        "India metals steel aluminium copper Tata Steel Hindalco JSW Steel",
        "iron ore LME china manufacturing steel demand India metals",
    ],
    "Banking": [
        "India banking RBI repo rate HDFC Bank ICICI SBI credit growth",
        "NBFC deposit growth bond yield banking sector India",
    ],
    "IT": [
        "India IT services TCS Infosys Wipro HCLTech outsourcing software",
        "enterprise technology cloud digital transformation India IT",
    ],
    "Pharma": [
        "India pharma USFDA drug approval Sun Pharma Cipla Dr Reddy",
        "generic drugs clinical trial API India pharma sector",
    ],
    "Oil & Gas": [
        "India oil gas crude OPEC ONGC Reliance BPCL HPCL IOC",
        "refining GRM natural gas LNG petroleum India energy sector",
    ],
    "Gold": [
        "India gold bullion jewellery Titan Kalyan Jewellers Senco Gold",
        "gold ETF gold import precious metals India jewellery demand",
    ],
    "Infrastructure": [
        "India infrastructure capex L&T highway railway construction order book",
        "ports metro EPC power transmission infrastructure India",
    ],
    "FMCG": [
        "India FMCG HUL ITC Nestle Britannia Dabur rural demand",
        "consumer goods volume growth pricing power India FMCG",
    ],
}

@st.cache_data(ttl=900)
def get_sector_news(sector_name):
    queries = SECTOR_QUERY_CONFIG.get(sector_name, [])
    articles, seen = [], set()

    def article_key(headline):
        return " ".join(coerce_text(headline).lower().split())

    for query in queries[:2]:
        try:
            r = requests.get(
                "https://api.marketaux.com/v1/news/all",
                params={
                    "api_token": MARKETAUX_API_KEY,
                    "search": query,
                    "language": "en",
                    "filter_entities": "true",
                    "limit": 4,
                },
                timeout=5,
            )
            for a in r.json().get('data', []):
                h = coerce_text(a.get('title', ''))
                key = article_key(h)
                if h and key not in seen:
                    seen.add(key)
                    articles.append({
                        "headline": h,
                        "summary": coerce_text(a.get('description', '')),
                        "source": "MarketAux",
                        "url": a.get('url', ''),
                        "image": a.get('image_url', ''),
                        "sector_origin": sector_name,
                    })
        except: pass

        try:
            r = requests.get(
                "https://gnews.io/api/v4/search",
                params={
                    "q": query,
                    "lang": "en",
                    "max": 4,
                    "apikey": GNEWS_API_KEY,
                },
                timeout=5,
            )
            for a in r.json().get('articles', []):
                h = coerce_text(a.get('title', ''))
                key = article_key(h)
                if h and key not in seen:
                    seen.add(key)
                    articles.append({
                        "headline": h,
                        "summary": coerce_text(a.get('description', '')),
                        "source": "GNews",
                        "url": a.get('url', ''),
                        "image": a.get('image', ''),
                        "sector_origin": sector_name,
                    })
        except: pass

    return articles

def filter_sector_articles(sector_name, articles, engine, limit=8):
    ranked = []
    seen = set()

    for article in articles:
        headline = coerce_text(article.get("headline", "")).strip()
        if not headline:
            continue

        dedupe_key = " ".join(headline.lower().split())
        if dedupe_key in seen:
            continue

        context_text = " ".join(
            part for part in [headline, coerce_text(article.get("summary", ""))] if part
        )
        relevance = engine.classify_sector_relevance(context_text, sector_name)
        if not relevance["is_relevant"] or relevance["confidence"] < 0.68:
            continue

        seen.add(dedupe_key)
        ranked.append({
            **article,
            "relevance_score": round(
                relevance["confidence"] +
                (0.05 if relevance["relevance_type"] == "direct" else 0.0),
                4,
            ),
        })

    ranked.sort(
        key=lambda item: (
            item.get("relevance_score", 0.0),
            len(item.get("summary", "")),
        ),
        reverse=True,
    )

    cleaned = []
    for article in ranked[:limit]:
        cleaned.append({k: v for k, v in article.items() if k != "relevance_score"})
    return cleaned

# ══════════════════════════════════════════════════════════════
# SLIMMED LLM ANALYSIS (Prompt reduced ~70%)
# ══════════════════════════════════════════════════════════════

@st.cache_data(ttl=900)
def analyze_with_llm(prices, nifty_data, selected_sectors, hybrid_results,
                     global_sentiment, deep_dive=False, sector_news=None):
    """
    The LLM now EXPLAINS pre-computed hybrid signals. It no longer decides them.
    Prompt reduced from ~750 lines to ~100 lines.
    """
    sectors_text = ", ".join(selected_sectors)

    # Build hybrid signal context for the LLM
    signal_context = ""
    for sector, hs in hybrid_results.items():
        signal_context += f"\n--- {sector} ---\n"
        signal_context += f"Signal: {hs.signal} (confidence: {hs.confidence:.0%})\n"
        signal_context += f"Technical: {hs.technical_direction} ({hs.technical_confidence:.0%})\n"
        signal_context += f"Sentiment: {hs.sentiment_label} ({hs.sentiment_score:.0%})\n"
        signal_context += f"Agreement: {hs.agreement}\n"
        for r in hs.reasoning:
            signal_context += f"  {r}\n"
        if hs.crash_warning:
            signal_context += "  \U0001f6a8 CRASH WARNING ACTIVE\n"
        if hs.rally_alert:
            signal_context += "  \U0001f680 RALLY ALERT ACTIVE\n"

        # Subsector divergence data
        tech_details = hs.technical_details
        if tech_details.get("has_divergence"):
            signal_context += "  \u26a0\ufe0f SUBSECTOR DIVERGENCE DETECTED:\n"
            for sub_name, sub_data in tech_details.get("subsectors", {}).items():
                signal_context += f"    {sub_data['label']}: {sub_data['direction']} (score {sub_data['score']})\n"
                extra = sub_data.get('extra', {})
                if 'crude_impact' in extra:
                    signal_context += f"      Crude impact: {extra['crude_impact']} — {extra.get('logic', '')}\n"
                if 'driver' in extra:
                    signal_context += f"      Key driver: {extra['driver']}\n"

        # Macro relevance weights
        macro_w = tech_details.get("macro_weights", {})
        if macro_w:
            irrelevant = [k for k, v in macro_w.items() if v < 0.2]
            critical = [k for k, v in macro_w.items() if v >= 0.7]
            if irrelevant:
                signal_context += f"  IRRELEVANT macro factors (DO NOT use): {', '.join(irrelevant)}\n"
            if critical:
                signal_context += f"  CRITICAL macro factors (MUST use): {', '.join(critical)}\n"

        # Stock picks with reasons
        top_picks = tech_details.get("top_picks", [])
        avoid_picks = tech_details.get("avoid_picks", [])
        if top_picks:
            signal_context += "  TOP PICKS (with reasoning):\n"
            for p in top_picks:
                signal_context += f"    \U0001f7e2 {p['name']}: {p['reason']}\n"
        if avoid_picks:
            signal_context += "  STOCKS TO AVOID (with reasoning):\n"
            for p in avoid_picks:
                signal_context += f"    \U0001f534 {p['name']}: {p['reason']}\n"

    # Global sentiment summary
    sent_summary = (
        f"Overall News Sentiment: {global_sentiment.get('aggregate_label', 'neutral')} "
        f"(score: {global_sentiment.get('aggregate_score', 0.5):.0%}, "
        f"{global_sentiment.get('headline_count', 0)} headlines analyzed)\n"
        f"Positive: {global_sentiment.get('positive_pct', 0):.0f}% | "
        f"Negative: {global_sentiment.get('negative_pct', 0):.0f}% | "
        f"Neutral: {global_sentiment.get('neutral_pct', 0):.0f}%"
    )

    nifty_text = "\n".join(f"- Nifty {k}: {v}" for k, v in nifty_data.items())

    try:
        nq_hist = yf.Ticker("^IXIC").history(period="2d")
        nq_change = round(((nq_hist['Close'].iloc[-1] - nq_hist['Close'].iloc[-2]) / nq_hist['Close'].iloc[-2]) * 100, 2)
        nasdaq_text = f"{'+' if nq_change > 0 else ''}{nq_change}%"
    except:
        nasdaq_text = "N/A"

    sector_news_text = ""
    if deep_dive and sector_news:
        for sector, articles in sector_news.items():
            if articles:
                headlines = "\n".join(f"  - {a['headline']}" for a in articles)
                sector_news_text += f"\n{sector.upper()} NEWS:\n{headlines}\n"

    if deep_dive:
        output_instructions = """
For each sector provide:
### [Sector] | Nifty: [exact %] | Signal: [use the pre-computed signal above]

Formatting is mandatory:
- Put each section on its own block.
- Leave one blank line between sections.
- Never merge multiple headings into one paragraph.
- Use this exact markdown structure:

**Quick Brief**
- one short bullet summarizing direction, confidence, and top driver

**Macro Picture**
- ONLY use macro factors marked CRITICAL above

**Geopolitical Analysis**
- only if FinBERT flagged relevant geo headlines

**Fundamental Analysis**
- company-level impact, margins, supply chains
- if SUBSECTOR DIVERGENCE is flagged, explain which subsector benefits and which suffers, and WHY
- for Oil & Gas, always separate upstream vs downstream impact

**News Sentiment**
- reference the FinBERT scores
- cite specific bullish/bearish headlines

**Signal Explanation**
- explain why the hybrid system produced this signal
- if the signal is Hold, NEVER call it high conviction
- if momentum/technicals are bullish but volume or sentiment are weak, explicitly say those factors cap the signal at Hold
- cover technical reasoning, sentiment reasoning, top picks, avoid names, and one key risk for tomorrow
"""
    else:
        output_instructions = """
For each sector provide:
### [Sector] | Nifty: [exact %] | Signal: [use the pre-computed signal above]
- Reasoning: [3 points — technical + sentiment + ONLY relevant macro factors]
- IMPORTANT: Only reference macro factors marked as CRITICAL. Do NOT use IRRELEVANT factors.
- If SUBSECTOR DIVERGENCE flagged: Explain which subsector benefits vs suffers.
- Top Picks: Use the provided picks with their specific reasons. Explain WHY each stock benefits/suffers today.
"""

    system_prompt = f"""You are a data-driven Indian stock market analyst. Your role is to EXPLAIN
pre-computed hybrid signals, NOT to decide them.

RULES:
1. The signal (\U0001f7e2/\U0001f7e1/\U0001f534) has been computed by a hybrid ML system. Use it exactly.
2. Explain the reasoning using the technical and sentiment data provided.
3. Use ONLY the data provided. Never invent news or data.
4. Use exact prices and percentages from the data.
5. For moves < 1%: acknowledge normal volatility.
6. Only reference currently listed NSE companies.
7. MACRO RELEVANCE: Each sector has CRITICAL and IRRELEVANT macro factors listed.
   - NEVER mention IRRELEVANT factors (e.g., do NOT mention Nasdaq for Oil & Gas).
   - ALWAYS reference CRITICAL factors with exact values.
8. SUBSECTOR DIVERGENCE: When flagged, you MUST explain the split.
   - For Oil & Gas: Upstream (ONGC) benefits from high crude, Downstream (BPCL/HPCL) suffers.
   - For Metals: Ferrous (Tata Steel) driven by China demand, Non-Ferrous (Hindalco) by LME prices.
9. STOCK PICKS: Use the pre-computed picks with their specific reasons.
   - Explain WHY that specific stock benefits/suffers based on the mechanism provided.
   - Never just list stock names without explaining the specific reason.
10. FORMATTING: Every titled section must start on a new line with a blank line before the next section.
11. CONVICTION LANGUAGE: If the final signal is Hold, describe conviction as reduced, capped, or moderate. Never call a Hold signal high conviction.

{output_instructions}

End with: \u26a0\ufe0f This is not financial advice. For educational purposes only."""

    user_prompt = f"""
LIVE DATA:
- Crude Oil: ${prices['oil']}/barrel | Gold: ${prices['gold']}/oz | USD/INR: {prices['usd_inr']}
- US 10Y Yield: {prices.get('bond_10y', 'N/A')}% | India G-Sec: {prices.get('india_gsec', 'N/A')}%
- Copper: ${prices.get('copper', 'N/A')}/lb | Steel: ${prices.get('steel', 'N/A')}
- Nasdaq: {nasdaq_text}

NIFTY SECTORS:
{nifty_text}

FINBERT ML SENTIMENT:
{sent_summary}

HYBRID SIGNAL RESULTS (USE THESE — DO NOT OVERRIDE):
{signal_context}
{sector_news_text}
Analyze: {sectors_text}"""

    if deep_dive:
        try:
            response = gemini_client.models.generate_content(
                model="models/gemini-2.5-flash", contents=f"{system_prompt}\n\n{user_prompt}")
            return response.text
        except Exception as e:
            return f"⚠️ Gemini error: {str(e)}"
    else:
        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant", temperature=0.0, max_tokens=1000,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}])
            return response.choices[0].message.content
        except Exception as e:
            if "rate_limit" in str(e).lower():
                return "⚠️ Groq rate limit hit. Please wait 60 seconds."
            return f"⚠️ Analysis failed: {str(e)}"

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

    reasoning_html = ""
    for r in hs.reasoning[:5]:
        reasoning_html += f'<div style="color:#aaa;font-size:12px;padding:2px 0;">  {r}</div>'

    alert_html = ""
    if hs.crash_warning:
        alert_html = '<div style="background:rgba(255,23,68,0.15);border:1px solid rgba(255,23,68,0.3);border-radius:8px;padding:8px;margin-top:8px;color:#ff6b6b;font-weight:600;text-align:center;">🚨 CRASH WARNING — Both layers agree bearish</div>'
    elif hs.rally_alert:
        alert_html = '<div style="background:rgba(0,230,118,0.15);border:1px solid rgba(0,230,118,0.3);border-radius:8px;padding:8px;margin-top:8px;color:#69f0ae;font-weight:600;text-align:center;">🚀 RALLY ALERT — Both layers agree bullish</div>'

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
        <div style="display:flex;gap:12px;margin-top:12px;">
            <div style="flex:1;background:rgba(255,255,255,0.03);border-radius:8px;padding:8px;">
                <div style="font-size:10px;color:#888;text-transform:uppercase;">Technical</div>
                <div style="font-size:14px;font-weight:600;color:#e8e8f0;">{hs.technical_direction}</div>
                <div style="font-size:11px;color:#aaa;">{hs.technical_confidence:.0%} conf</div>
            </div>
            <div style="flex:1;background:rgba(255,255,255,0.03);border-radius:8px;padding:8px;">
                <div style="font-size:10px;color:#888;text-transform:uppercase;">Sentiment</div>
                <div style="font-size:14px;font-weight:600;color:#e8e8f0;">{hs.sentiment_label.title()}</div>
                <div style="font-size:11px;color:#aaa;">{hs.sentiment_score:.0%} score</div>
            </div>
            <div style="flex:1;background:rgba(255,255,255,0.03);border-radius:8px;padding:8px;">
                <div style="font-size:10px;color:#888;text-transform:uppercase;">Agreement</div>
                <div style="font-size:14px;font-weight:600;color:#e8e8f0;">{hs.agreement}</div>
            </div>
        </div>
        {reasoning_html}
        {alert_html}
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
        except:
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
except:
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
            if deep_dive:
                for sector in selected:
                    sector_news[sector] = get_sector_news(sector)

        # Step 2: Run FinBERT sentiment analysis
        with st.spinner("🧠 Running FinBERT sentiment analysis..."):
            engine = load_sentiment_engine()
            if deep_dive:
                for sector in selected:
                    sector_news[sector] = filter_sector_articles(
                        sector, sector_news.get(sector, []), engine
                    )
            all_headlines = [a["headline"] for a in global_articles + indian_articles]
            global_sentiment = engine.analyze_batch(all_headlines)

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
            for sector in selected:
                # Get sector-specific headlines + sentiment
                all_sector_headlines = list(global_articles + indian_articles)
                if deep_dive and sector in sector_news:
                    all_sector_headlines += sector_news[sector]
                sector_sentiment = engine.analyze_sector_headlines(all_sector_headlines, sector)

                daily_change = sector_changes.get(sector, 0.0)
                hybrid_results[sector] = combiner.combine_signals(
                    technical=technical_results[sector],
                    sentiment=sector_sentiment,
                    sector=sector,
                    daily_change_pct=daily_change,
                )

            # Fear & Greed
            fg_data = combiner.compute_fear_greed(
                list(hybrid_results.values()), global_sentiment)
            sector_briefs = build_deep_dive_briefs(hybrid_results) if deep_dive else []

        # ── RENDER: Signal Cards ──
        st.markdown("""<div style="text-align:center;margin:20px 0;">
            <h2 style="font-size:28px;font-weight:800;color:#e8e8f0;">⚡ Hybrid Signal Dashboard</h2>
            <p style="color:#888;font-size:13px;">FinBERT NLP + Technical Guardrails + ML Signal Combiner</p>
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

        if deep_dive and sector_briefs:
            st.markdown("### 🧾 Quick Sector Briefs")
            for brief in sector_briefs:
                st.markdown(f"""
                <div class="glass-card" style="padding:14px 16px;">
                    <div style="font-size:16px;font-weight:700;color:#e8e8f0;">{brief['sector']}</div>
                    <div style="font-size:13px;color:#d7d7e0;margin-top:4px;">{brief['summary']}</div>
                    <div style="font-size:12px;color:#9fa3b5;margin-top:6px;">{brief['details']}</div>
                </div>
                """, unsafe_allow_html=True)

            st.divider()

        # AI Deep Analysis
        with st.expander("🤖 AI Analysis Report" if not deep_dive else "🔬 Deep Institutional Report", expanded=True):
            with st.spinner("🤖 Generating analysis..." if not deep_dive else "🔬 Compiling institutional report..."):
                report = analyze_with_llm(
                    prices, nifty_data, selected, hybrid_results,
                    global_sentiment, deep_dive,
                    sector_news=sector_news if deep_dive else None)
            st.markdown(report.replace("$", "\\$"))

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
