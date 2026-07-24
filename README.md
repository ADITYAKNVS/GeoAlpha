<div align="center">

<img src="./geoalpha_logo.png" alt="GeoAlpha Logo" width="180" />

# 🌍 GeoAlpha
### Real-Time Momentum-First Market Intelligence Engine for Indian Equities

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Groq](https://img.shields.io/badge/Groq-Llama%203.1-f36c00?style=for-the-badge)](https://groq.com/)
[![Gemini](https://img.shields.io/badge/Google-Gemini%202.5-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![Tests](https://img.shields.io/badge/Pytest-27%20Passed-brightgreen?style=for-the-badge&logo=pytest&logoColor=white)](#testing)

</div>

---

## 📌 Overview

**GeoAlpha** is a state-of-the-art market intelligence platform designed for the Indian Stock Market (NSE/BSE). By combining **multi-timeframe price momentum**, **technical indicator guardrails**, **volume confirmation aggregation**, and **FinBERT NLP sentiment analysis**, GeoAlpha synthesizes real-time market signals and generates anti-hallucinatory AI market reports.

Unlike traditional sentiment models that suffer from market lag or generate false signals on noisy news, GeoAlpha prioritizes **price momentum as the primary vector** while leveraging FinBERT sentiment to detect critical **Sentiment-Price Divergences** (e.g., identifying institutional accumulation when negative news coincides with rising price action).

---

## 📐 Architecture (v2.9)

```mermaid
flowchart TD
    subgraph Data Layer
        A[yFinance API] -->|OHLCV Data| B[Technical & Momentum Engine]
        C[Multi-Source News APIs<br/>Finnhub, NewsData, MarketAux, GNews] -->|News Articles| D[FinBERT NLP Sentiment Engine]
    end

    subgraph Signal Synthesis Layer
        B -->|40% Multi-TF Momentum| E[Signal Combiner]
        B -->|25% RSI / MA Technicals| E
        B -->|20% Volume Confirmation| E
        D -->|15% FinBERT Sentiment| E
        
        E -->|Divergence Check| F[Institutional Accumulation / Distribution Detector]
        E -->|Granular Matrix| G[Subsector Divergence Filter]
        E -->|Composite Calculation| H[Market Fear & Greed Index]
    end

    subgraph Anti-Hallucination LLM Layer
        E & F & G & H -->|Grounding Constraints| I[Analysis Writer LLM<br/>Groq Llama 3.1 / Gemini 2.5]
        I -->|Evaluation Snapshots| J[evaluation_cases.jsonl]
        J -->|Automated Scoring| K[Explanation Evaluator]
    end

    subgraph Presentation Layer
        I --> L[Glassmorphic Streamlit Dashboard]
        L --> M[4-Panel Signal Cards & Stock Spotlight]
    end
```

---

## ⚡ Key Features

- 🎯 **Momentum-First Hybrid Scoring Matrix**:
  - **40% Multi-Timeframe Momentum**: Daily (25%), Weekly (35%), Monthly (25%), and MA Trend Bias (15%).
  - **25% Technical Guardrails**: Trend alignment, moving average ribbons, and expanded RSI threshold zones (30-40 bearish leaning, 60-70 bullish leaning).
  - **20% Volume Confirmation**: Aggregates stock-level volume metrics when sector index volume is missing.
  - **15% FinBERT Sentiment Analysis**: Powered by HuggingFace Transformers specifically tuned for financial domain NLP.

- 🔍 **Sentiment-Price Divergence Engine**:
  - Automatically identifies institutional accumulation (e.g., bad news flow coupled with strong upward price action) or distribution (good news flow coupled with declining price action).

- 🏢 **Granular Subsector Divergence**:
  - Differentiates upstream vs. downstream Oil & Gas, Ferrous vs. Non-Ferrous Metals, and IT Services vs. Products to isolate intra-sector rotation.

- 🛡️ **LLM Anti-Hallucination Guardrails**:
  - Custom prompt framing enforces strict factual boundaries, preventing LLMs from fabricating financial metrics, quarterly earnings, or non-existent fundamental drivers.

- 😱 **Market Mood / Fear & Greed Composite**:
  - Real-time gauge combining volume-weighted price momentum and technical breath across major benchmark sector indices.

- 📊 **Stock Spotlight Analysis**:
  - Stock-specific news prioritization, relative strength index tracking, gap detection, and breakout confirmation.

- 🧪 **Evaluation Pipeline**:
  - Live execution snapshots can be logged directly to `evaluation_cases.jsonl` and evaluated using `explanation_evaluator.py` to benchmark LLM explanation precision against market movement.

- 🎨 **Glassmorphic Streamlit UI**:
  - Modern, dark-mode design with glowing signal status cards, dynamic Plotly charts, and interactive deep-dive panels.

---

## 🛠️ Tech Stack

| Domain | Technology / Library |
| :--- | :--- |
| **Frontend UI** | Streamlit, Custom Glassmorphic CSS |
| **Visualizations** | Plotly Express & Graph Objects |
| **NLP & Sentiment** | HuggingFace Transformers, FinBERT (`ProsusAI/finbert`), PyTorch |
| **Data Engine** | `yfinance`, NumPy, Python `requests` |
| **LLM Inference** | Groq (`llama-3.1-70b-versatile`), Google Gemini (`gemini-2.5-flash`) |
| **Environment & Config** | `python-dotenv`, `pytz` |
| **Testing & Evaluation** | Pytest (27 Unit Tests), Custom Evaluation Pipeline |

---

## 🚀 Quickstart & Setup

### Prerequisites
- Python 3.10 or higher
- Git

### 1. Clone Repository
```bash
git clone https://github.com/ADITYAKNVS/geoalpha.git
cd geoalpha
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure API Keys
Copy `.env.example` to `.env` and enter your relevant API credentials:

```bash
cp .env.example .env
```

```env
# Supported API Keys
FINNHUB_API_KEY=your_finnhub_key
GROQ_API_KEY=your_groq_key
NEWSDATA_API_KEY=your_newsdata_key
MARKETAUX_API_KEY=your_marketaux_key
GNEWS_API_KEY=your_gnews_key
GEMINI_API_KEY=your_gemini_key
```

### 4. Run the Streamlit Dashboard
```bash
streamlit run app.py
```

---

## 📊 Signal Breakdown & Scoring Weights

$$\text{GeoAlpha Score} = 0.40 \cdot \mathcal{M} + 0.25 \cdot \mathcal{T} + 0.20 \cdot \mathcal{V} + 0.15 \cdot \mathcal{S}$$

Where:
- $\mathcal{M}$ = Multi-Timeframe Momentum Score
- $\mathcal{T}$ = Technical Analysis & Trend Alignment Score
- $\mathcal{V}$ = Volume Confirmation Ratio
- $\mathcal{S}$ = FinBERT Sentiment Confidence Score

---

## 🔬 Evaluation & Benchmarking Workflow

GeoAlpha includes an end-to-end evaluation benchmark to continuously score LLM explanation accuracy against real-world market outcomes.

1. **Capture Live Snapshots**: While running the Streamlit app, click **"Save Evaluation Snapshot"** to store current market context and AI explanations in `evaluation_cases.jsonl`.
2. **Label Cases**: Review recorded cases in `evaluation_cases.jsonl` and annotate true directional drivers.
3. **Run Benchmark Evaluator**:
```bash
python3 explanation_evaluator.py evaluation_cases.jsonl
```

---

## 🧪 Testing

Run the automated test suite powered by `pytest`:

```bash
pytest -v
```

All 27 unit tests verify signal calculation, technical guardrails, sentiment parser logic, and evaluator components.

---

## 📂 Repository Structure

```
geoalpha/
├── app.py                            # Streamlit Application & Dashboard UI
├── signal_combiner.py                # 4-Factor Weighted Signal Synthesis Engine
├── sentiment_engine.py               # FinBERT NLP Pipeline & News Fetchers
├── technical_guardrails.py           # Technical Indicators, RSI Zones & Volume Aggregation
├── analysis_writer.py                # LLM Anti-Hallucination Report Generator (Groq/Gemini)
├── explanation_evaluator.py          # Benchmark Evaluator for AI Explanation Accuracy
├── evaluation_cases.jsonl            # Evaluation Benchmark Dataset
├── test_signal_combiner.py           # Unit tests for Signal Combiner logic
├── test_explanation_evaluator.py     # Unit tests for Explanation Evaluator
├── test_sector_relevance_filter.py   # Unit tests for Sector Filtering logic
├── requirements.txt                  # Python dependencies
├── geoalpha_logo.png                 # Project Branding Logo
└── README.md                         # Project Documentation
```

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for details.

---

<div align="center">
  <sub>Built with ❤️ for Quantitative & Technical Traders in the Indian Stock Market.</sub>
</div>
