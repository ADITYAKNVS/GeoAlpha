"""
GeoAlpha Sentiment Engine — FinBERT-powered financial NLP
=========================================================
Uses ProsusAI/finbert (fine-tuned BERT for financial text) to:
  1. Classify headline sentiment (positive / negative / neutral)
  2. Score confidence 0.0–1.0
  3. Aggregate batch sentiment across multiple headlines
  4. Detect geopolitical relevance per sector
"""

import re
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ── Sector-headline relevance keywords ────────────────────────────
SECTOR_RELEVANCE = {
    "Metals": [
        "steel", "copper", "aluminium", "aluminum", "iron ore", "metal",
        "china manufacturing", "china pmi", "lme", "hindalco", "tata steel",
        "jsw", "sail", "mining", "coking coal", "zinc", "nickel",
        "china stimulus", "china property", "china demand"
    ],
    "Banking": [
        "rbi", "rate cut", "rate hike", "interest rate", "credit growth",
        "npa", "fii", "bank", "hdfc", "icici", "sbi", "kotak", "axis",
        "liquidity", "monetary policy", "g-sec", "bond yield", "nbfc",
        "deposit", "lending"
    ],
    "IT": [
        "it services", "tech spending", "nasdaq", "infosys", "tcs",
        "wipro", "hcl tech", "outsourcing", "ai contract", "cloud",
        "digital transformation", "enterprise tech", "silicon valley",
        "us recession", "tech layoff", "software"
    ],
    "Pharma": [
        "usfda", "fda", "drug approval", "pharma", "generic", "sun pharma",
        "dr reddy", "lupin", "cipla", "biotech", "clinical trial",
        "pharma export", "api", "drug", "healthcare"
    ],
    "Oil & Gas": [
        "crude oil", "opec", "oil price", "refining", "grm", "ongc",
        "reliance", "hpcl", "bpcl", "iocl", "petroleum", "natural gas",
        "oil sanction", "oil import", "fuel", "petrol", "diesel",
        "oil production"
    ],
    "Gold": [
        "gold price", "jewellery", "jewelry", "titan", "kalyan",
        "senco gold", "gold import", "gold etf", "wedding season",
        "festival", "precious metal", "bullion", "gold demand"
    ],
    "Infrastructure": [
        "infrastructure", "capex", "road project", "railway", "l&t",
        "larsen", "irb", "gmr", "smart city", "highway", "port",
        "construction", "cement", "real estate", "housing"
    ],
    "FMCG": [
        "fmcg", "rural demand", "consumer spending", "hul", "itc",
        "nestle", "britannia", "dabur", "marico", "colgate",
        "volume growth", "inflation", "consumer goods", "retail"
    ],
}

# Geopolitical keywords (sector-agnostic macro events)
GEO_KEYWORDS = [
    "war", "conflict", "sanction", "tariff", "trade war", "missile",
    "military", "invasion", "ceasefire", "treaty", "nato", "un security",
    "embargo", "nuclear", "border tension", "coup", "election",
    "geopolitical", "diplomatic", "alliance"
]


class SentimentEngine:
    """FinBERT-based financial sentiment analyzer."""

    def __init__(self):
        self._model = None
        self._tokenizer = None
        self._labels = ["positive", "negative", "neutral"]

    def _load_model(self):
        """Lazy-load FinBERT model (called once, then cached)."""
        if self._model is None:
            model_name = "ProsusAI/finbert"
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self._model.eval()
        return self._model, self._tokenizer

    # ── Core sentiment analysis ───────────────────────────────────
    def analyze_headline(self, text: str) -> dict:
        """
        Analyze a single headline.
        Returns: {"headline": str, "label": str, "score": float, "scores": dict}
        """
        model, tokenizer = self._load_model()

        inputs = tokenizer(
            text, return_tensors="pt",
            truncation=True, max_length=512, padding=True
        )

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

        scores = {
            self._labels[i]: round(probs[0][i].item(), 4)
            for i in range(3)
        }
        best_idx = probs[0].argmax().item()

        return {
            "headline": text,
            "label": self._labels[best_idx],
            "score": round(probs[0][best_idx].item(), 4),
            "scores": scores,
        }

    def analyze_batch(self, headlines: list[str]) -> dict:
        """
        Analyze multiple headlines and return aggregated sentiment.
        Returns:
          {
            "individual": [list of per-headline results],
            "aggregate_label": str,
            "aggregate_score": float,
            "positive_pct": float,
            "negative_pct": float,
            "neutral_pct": float,
            "headline_count": int,
            "bullish_headlines": [top positive],
            "bearish_headlines": [top negative],
          }
        """
        if not headlines:
            return {
                "individual": [],
                "aggregate_label": "neutral",
                "aggregate_score": 0.5,
                "positive_pct": 0.0,
                "negative_pct": 0.0,
                "neutral_pct": 100.0,
                "headline_count": 0,
                "bullish_headlines": [],
                "bearish_headlines": [],
            }

        results = [self.analyze_headline(h) for h in headlines]

        # Aggregate
        pos_scores = [r["scores"]["positive"] for r in results]
        neg_scores = [r["scores"]["negative"] for r in results]
        neu_scores = [r["scores"]["neutral"] for r in results]

        avg_pos = np.mean(pos_scores)
        avg_neg = np.mean(neg_scores)
        avg_neu = np.mean(neu_scores)

        # Determine aggregate direction
        if avg_pos > avg_neg and avg_pos > avg_neu:
            agg_label = "positive"
            agg_score = avg_pos
        elif avg_neg > avg_pos and avg_neg > avg_neu:
            agg_label = "negative"
            agg_score = avg_neg
        else:
            agg_label = "neutral"
            agg_score = avg_neu

        # Label counts
        total = len(results)
        pos_count = sum(1 for r in results if r["label"] == "positive")
        neg_count = sum(1 for r in results if r["label"] == "negative")
        neu_count = sum(1 for r in results if r["label"] == "neutral")

        # Top bullish / bearish headlines
        sorted_pos = sorted(results, key=lambda r: r["scores"]["positive"], reverse=True)
        sorted_neg = sorted(results, key=lambda r: r["scores"]["negative"], reverse=True)

        return {
            "individual": results,
            "aggregate_label": agg_label,
            "aggregate_score": round(float(agg_score), 4),
            "positive_pct": round(pos_count / total * 100, 1),
            "negative_pct": round(neg_count / total * 100, 1),
            "neutral_pct": round(neu_count / total * 100, 1),
            "headline_count": total,
            "bullish_headlines": [
                r for r in sorted_pos[:3] if r["scores"]["positive"] > 0.5
            ],
            "bearish_headlines": [
                r for r in sorted_neg[:3] if r["scores"]["negative"] > 0.5
            ],
        }

    # ── Sector relevance detection ────────────────────────────────
    def classify_sector_relevance(self, headline: str, sector: str) -> dict:
        """
        Determine if a headline is actually relevant to a specific sector.
        Uses keyword matching + NLP context — replaces the "NO FORCED
        CONNECTIONS" prompt engineering rule.
        
        Returns:
          {
            "is_relevant": bool,
            "relevance_type": "direct" | "indirect" | "none",
            "is_geopolitical": bool,
            "confidence": float,
          }
        """
        text_lower = headline.lower()
        sector_kws = SECTOR_RELEVANCE.get(sector, [])

        # Direct keyword match
        direct_matches = [kw for kw in sector_kws if kw in text_lower]
        is_geopolitical = any(kw in text_lower for kw in GEO_KEYWORDS)

        if direct_matches:
            return {
                "is_relevant": True,
                "relevance_type": "direct",
                "is_geopolitical": is_geopolitical,
                "confidence": min(0.95, 0.6 + len(direct_matches) * 0.1),
                "matched_keywords": direct_matches,
            }

        # Geopolitical but not directly relevant to sector
        if is_geopolitical:
            # Only some sectors are affected by geopolitics
            geo_sensitive_sectors = {"Oil & Gas", "Gold", "Banking"}
            if sector in geo_sensitive_sectors:
                return {
                    "is_relevant": True,
                    "relevance_type": "indirect",
                    "is_geopolitical": True,
                    "confidence": 0.5,
                    "matched_keywords": [],
                }
            else:
                return {
                    "is_relevant": False,
                    "relevance_type": "none",
                    "is_geopolitical": True,
                    "confidence": 0.2,
                    "matched_keywords": [],
                }

        return {
            "is_relevant": False,
            "relevance_type": "none",
            "is_geopolitical": False,
            "confidence": 0.1,
            "matched_keywords": [],
        }

    def analyze_sector_headlines(
        self, headlines: list[str], sector: str
    ) -> dict:
        """
        Filter headlines relevant to a sector, then run sentiment on them.
        Returns combined relevance + sentiment analysis.
        """
        relevant = []
        irrelevant = []

        for h in headlines:
            rel = self.classify_sector_relevance(h, sector)
            if rel["is_relevant"]:
                sent = self.analyze_headline(h)
                relevant.append({**sent, "relevance": rel})
            else:
                irrelevant.append({"headline": h, "relevance": rel})

        # Aggregate only relevant headlines
        if relevant:
            pos_scores = [r["scores"]["positive"] for r in relevant]
            neg_scores = [r["scores"]["negative"] for r in relevant]

            avg_pos = np.mean(pos_scores)
            avg_neg = np.mean(neg_scores)

            if avg_pos > avg_neg + 0.1:
                sector_sentiment = "positive"
                sector_score = float(avg_pos)
            elif avg_neg > avg_pos + 0.1:
                sector_sentiment = "negative"
                sector_score = float(avg_neg)
            else:
                sector_sentiment = "neutral"
                sector_score = 0.5
        else:
            sector_sentiment = "neutral"
            sector_score = 0.5

        geo_count = sum(
            1 for r in relevant if r.get("relevance", {}).get("is_geopolitical")
        )

        return {
            "sector": sector,
            "sector_sentiment": sector_sentiment,
            "sector_score": round(sector_score, 4),
            "relevant_count": len(relevant),
            "total_count": len(headlines),
            "geo_headlines": geo_count,
            "relevant_headlines": relevant,
            "irrelevant_count": len(irrelevant),
        }
