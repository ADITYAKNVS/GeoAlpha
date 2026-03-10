# 🌍 GeoAlpha — Hybrid ML Market Intelligence

Real-time Indian stock market intelligence powered by a **hybrid ML/NLP system** combining FinBERT sentiment analysis, hard-coded technical guardrails (RSI, MA, Volume), and a signal combiner.

## Architecture

```
News APIs → 🧠 FinBERT Sentiment → ⚡ Hybrid Combiner → AI Report
yfinance  → ⚙️ RSI/MA/Volume     ↗
```

## Features

- **FinBERT NLP Engine** — ProsusAI/FinBERT for financial headline sentiment
- **Technical Guardrails** — RSI, 20/50 MA crossover, volume anomaly detection
- **Subsector Divergence** — Upstream vs downstream Oil & Gas detection
- **Signal Combiner** — Confidence-gated signals with crash/rally auto-detection
- **Fear & Greed Index** — Composite market mood gauge
- **Premium Dark UI** — Glassmorphic design with animated signal cards

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # Fill in your API keys
streamlit run app.py
```

## Environment Variables

Create a `.env` file with your API keys (see `.env.example`).

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit + Custom CSS |
| ML/NLP | FinBERT (HuggingFace Transformers) |
| Technical Analysis | NumPy + yfinance |
| Charts | Plotly |
| LLM | Groq (Llama 3.1) + Google Gemini 2.5 Flash |
