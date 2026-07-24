<div align="center">

<img src="./geoalpha_logo.png" alt="GeoAlpha Logo" width="180" />

# GeoAlpha
### Real-Time Momentum-First Market Intelligence Engine for Indian Equities

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Groq](https://img.shields.io/badge/Groq-Llama%203.1-f36c00?style=for-the-badge)](https://groq.com/)
[![Gemini](https://img.shields.io/badge/Google-Gemini%202.5-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![Tests](https://img.shields.io/badge/Pytest-27%20Passed-brightgreen?style=for-the-badge&logo=pytest&logoColor=white)](#automated-testing)

</div>

---

## Overview

**GeoAlpha** is a market intelligence platform engineered for the Indian Equity Market (NSE/BSE). By integrating **multi-timeframe price momentum**, **technical indicator guardrails**, **volume confirmation metrics**, and **FinBERT NLP sentiment analysis**, GeoAlpha synthesizes real-time market signals and generates anti-hallucinatory AI analytical reports.

Unlike traditional sentiment models that suffer from lag or generate false signals during market volatility, GeoAlpha treats **price momentum as the primary signal vector** while utilizing FinBERT sentiment to identify **Sentiment-Price Divergences** (e.g., detecting institutional accumulation when adverse news coincides with positive price action).

---

## System Architecture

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

## Key Features

* **Momentum-First Hybrid Scoring Matrix**:
  * **40% Multi-Timeframe Momentum**: Integrates Daily (25%), Weekly (35%), Monthly (25%), and Moving Average Trend Bias (15%).
  * **25% Technical Guardrails**: Evaluates trend alignment, moving average ribbons, and expanded RSI threshold zones (30–40 bearish leaning, 60–70 bullish leaning).
  * **20% Volume Confirmation**: Aggregates stock-level volume metrics when sector index volume is unavailable.
  * **15% FinBERT Sentiment Analysis**: Utilizes domain-adapted HuggingFace Transformers for financial natural language processing.

* **Sentiment-Price Divergence Detection**:
  * Automatically flags institutional accumulation (adverse news flow accompanied by upward price action) and distribution (favorable news flow accompanied by price degradation).

* **Granular Subsector Divergence**:
  * Distinguishes between upstream vs. downstream Oil & Gas, Ferrous vs. Non-Ferrous Metals, and IT Services vs. Products to track intra-sector capital rotation.

* **LLM Anti-Hallucination Guardrails**:
  * Enforces strict prompt boundaries to prevent LLMs from fabricating financial metrics, quarterly figures, or ungrounded catalysts.

* **Market Fear & Greed Composite Index**:
  * Computes a real-time composite index leveraging volume-weighted price momentum and technical breadth across sector benchmarks.

* **Stock Spotlight Analysis**:
  * Prioritizes stock-specific news, relative strength indices, gap detection, and breakout confirmation.

* **Evaluation & Benchmarking Framework**:
  * Records execution snapshots to `evaluation_cases.jsonl` and evaluates explanation fidelity against price action via `explanation_evaluator.py`.

* **Streamlit Dashboard**:
  * Designed with dark-mode aesthetic, structured 4-panel signal status cards, dynamic Plotly visualizations, and interactive analytical controls.

---

## Tech Stack

| Domain | Technology / Library |
| :--- | :--- |
| **Frontend UI** | Streamlit, Custom CSS |
| **Visualizations** | Plotly Express & Graph Objects |
| **NLP & Sentiment** | HuggingFace Transformers, FinBERT (`ProsusAI/finbert`), PyTorch |
| **Data Engine** | `yfinance`, NumPy, `requests` |
| **LLM Inference** | Groq (`llama-3.1-70b-versatile`), Google Gemini (`gemini-2.5-flash`) |
| **Environment & Config** | `python-dotenv`, `pytz` |
| **Testing & Evaluation** | Pytest (27 Unit Tests), Custom Evaluation Pipeline |

---

## Getting Started

### Prerequisites
* Python 3.10 or higher
* Git

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/ADITYAKNVS/geoalpha.git
   cd geoalpha
   ```

2. Set up virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Configure environment variables:
   Copy `.env.example` to `.env` and populate your API credentials:
   ```bash
   cp .env.example .env
   ```

   Example `.env` configuration:
   ```env
   FINNHUB_API_KEY=your_finnhub_key
   GROQ_API_KEY=your_groq_key
   NEWSDATA_API_KEY=your_newsdata_key
   MARKETAUX_API_KEY=your_marketaux_key
   GNEWS_API_KEY=your_gnews_key
   GEMINI_API_KEY=your_gemini_key
   ```

4. Launch the application:
   ```bash
   streamlit run app.py
   ```

---

## Signal Formulation

$$\text{GeoAlpha Score} = 0.40 \cdot \mathcal{M} + 0.25 \cdot \mathcal{T} + 0.20 \cdot \mathcal{V} + 0.15 \cdot \mathcal{S}$$

Where:
* $\mathcal{M}$ = Multi-Timeframe Momentum Score
* $\mathcal{T}$ = Technical Analysis & Trend Alignment Score
* $\mathcal{V}$ = Volume Confirmation Ratio
* $\mathcal{S}$ = FinBERT Sentiment Confidence Score

---

## Evaluation & Benchmarking Workflow

GeoAlpha includes an end-to-end evaluation pipeline to score LLM explanation precision against real-world market behavior.

1. **Record Execution Snapshots**: Click **"Save Evaluation Snapshot"** in the Streamlit application to record current market indicators and AI outputs into `evaluation_cases.jsonl`.
2. **Annotate Ground Truth**: Review cases in `evaluation_cases.jsonl` and assign directional labels.
3. **Execute Evaluator**:
   ```bash
   python3 explanation_evaluator.py evaluation_cases.jsonl
   ```

---

## Automated Testing

Run the automated test suite using `pytest`:

```bash
pytest -v
```

The test suite covers signal calculation algorithms, technical guardrails, sentiment parser logic, and evaluator assertions.

---

## Project Structure

```
geoalpha/
├── app.py                            # Streamlit Dashboard UI & Application Entry point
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

## License

Distributed under the MIT License. See `LICENSE` for details.

---

<div align="center">
  <sub>Designed for Quantitative and Technical Analysis of Indian Equities.</sub>
</div>
