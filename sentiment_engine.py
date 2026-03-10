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

# ── Sector-headline relevance rules ───────────────────────────────
SECTOR_RELEVANCE = {
    "Metals": {
        "primary": [
            "steel", "iron ore", "aluminium", "aluminum", "copper", "zinc",
            "nickel", "mining", "coking coal", "metal prices", "lme",
        ],
        "secondary": [
            "china manufacturing", "china pmi", "china stimulus",
            "china property", "china demand", "smelter", "ferrous",
            "non ferrous", "non-ferrous",
        ],
        "companies": [
            "tata steel", "hindalco", "jsw steel", "sail", "vedanta",
            "jindal steel", "nalco", "national aluminium",
        ],
    },
    "Banking": {
        "primary": [
            "bank", "banking", "rbi", "repo rate", "reverse repo",
            "credit growth", "deposit growth", "interest rate", "npa",
            "liquidity", "bond yield", "g sec", "g-sec", "nbfc",
            "loan growth", "net interest margin", "nim", "casa",
        ],
        "secondary": [
            "monetary policy", "slippages", "provisioning", "lending",
            "borrowing cost", "treasury yield",
        ],
        "companies": [
            "hdfc bank", "icici bank", "sbi", "state bank of india",
            "kotak bank", "axis bank", "indusind bank", "pnb",
        ],
    },
    "IT": {
        "primary": [
            "it services", "software", "cloud", "outsourcing",
            "digital transformation", "enterprise tech", "tech spending",
            "artificial intelligence", "genai", "ai spending",
            "data center", "deal win",
        ],
        "secondary": [
            "nasdaq", "us recession", "tech layoffs", "discretionary spending",
            "automation", "consulting", "platform engineering",
        ],
        "companies": [
            "tcs", "infosys", "wipro", "hcl tech", "hcltech",
            "tech mahindra", "ltimindtree", "persistent systems",
        ],
    },
    "Pharma": {
        "primary": [
            "usfda", "fda", "drug approval", "pharma", "generic",
            "clinical trial", "api", "formulation", "drug pricing",
            "healthcare", "anda", "warning letter",
        ],
        "secondary": [
            "biotech", "specialty drug", "inspection", "manufacturing plant",
            "patent challenge", "therapy",
        ],
        "companies": [
            "sun pharma", "dr reddy", "dr. reddy", "cipla", "lupin",
            "aurobindo", "zydus", "torrent pharma",
        ],
    },
    "Oil & Gas": {
        "primary": [
            "crude oil", "oil price", "brent", "wti", "opec",
            "refining", "natural gas", "petroleum", "petrol", "diesel",
            "grm", "oil import", "lng", "gas price", "refinery",
        ],
        "secondary": [
            "upstream", "downstream", "exploration", "production",
            "fuel marketing", "oil marketing", "middle east", "red sea",
        ],
        "companies": [
            "ongc", "oil india", "reliance", "bpcl", "hpcl",
            "hindustan petroleum", "iocl", "ioc", "gail",
        ],
    },
    "Gold": {
        "primary": [
            "gold price", "bullion", "precious metal", "gold etf",
            "gold import", "jewellery", "jewelry", "safe haven",
            "gold demand", "central bank gold",
        ],
        "secondary": [
            "wedding season", "festival demand", "hallmarking",
            "gold loan", "store of value",
        ],
        "companies": [
            "titan", "kalyan jewellers", "senco gold", "pc jeweller",
            "muthoot finance", "manappuram",
        ],
    },
    "Infrastructure": {
        "primary": [
            "infrastructure", "capex", "road project", "railway",
            "highway", "port", "construction", "cement", "order book",
            "epc", "metro project", "power transmission",
        ],
        "secondary": [
            "smart city", "housing", "industrial corridor",
            "government spending", "public works",
        ],
        "companies": [
            "l&t", "larsen & toubro", "irb", "gmr", "nbcc",
            "rvnl", "kec international", "afcons",
        ],
    },
    "FMCG": {
        "primary": [
            "fmcg", "consumer goods", "rural demand", "consumer spending",
            "volume growth", "retail demand", "pricing power",
            "packaged foods", "staples", "input cost", "palm oil",
        ],
        "secondary": [
            "inflation", "urban demand", "premiumization", "distribution",
            "household spending",
        ],
        "companies": [
            "hul", "hindustan unilever", "itc", "nestle", "britannia",
            "dabur", "marico", "colgate", "godrej consumer",
        ],
    },
}

SECTOR_EXCLUSIONS = {
    "Gold": ["gold medal", "golden globe", "golden visa"],
    "Banking": ["blood bank", "river bank"],
    "IT": ["railway ai", "defence ai", "healthcare ai"],
}

# Geopolitical keywords (sector-agnostic macro events)
GEO_KEYWORDS = [
    "war", "conflict", "sanction", "tariff", "trade war", "missile",
    "military", "invasion", "ceasefire", "treaty", "nato", "un security",
    "embargo", "nuclear", "border tension", "coup", "election",
    "geopolitical", "diplomatic", "alliance"
]

GEO_SENSITIVE_SECTORS = {"Oil & Gas", "Gold", "Banking", "Metals"}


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

    @staticmethod
    def _coerce_text(text) -> str:
        if text is None:
            return ""
        if isinstance(text, str):
            return text
        if isinstance(text, (int, float, bool)):
            return str(text)
        if isinstance(text, dict):
            preferred = [
                text.get("headline"),
                text.get("title"),
                text.get("summary"),
                text.get("description"),
                text.get("content"),
                text.get("text"),
                text.get("name"),
            ]
            joined = " ".join(
                SentimentEngine._coerce_text(item).strip()
                for item in preferred
                if item
            ).strip()
            if joined:
                return joined
        if isinstance(text, (list, tuple, set)):
            return " ".join(
                SentimentEngine._coerce_text(item).strip()
                for item in text
                if item
            ).strip()
        return str(text)

    @staticmethod
    def _normalize_text(text: str) -> str:
        raw_text = SentimentEngine._coerce_text(text)
        normalized = re.sub(r"[^a-z0-9&.+/\-\s]", " ", raw_text.lower())
        return re.sub(r"\s+", " ", normalized).strip()

    @classmethod
    def _contains_term(cls, text: str, term: str) -> bool:
        normalized_term = cls._normalize_text(term)
        if not normalized_term:
            return False

        pattern = re.escape(normalized_term).replace(r"\ ", r"\s+")
        if normalized_term[0].isalnum():
            pattern = r"(?<![a-z0-9])" + pattern
        if normalized_term[-1].isalnum():
            pattern = pattern + r"(?![a-z0-9])"
        return re.search(pattern, text) is not None

    @classmethod
    def _match_terms(cls, text: str, terms: list[str]) -> list[str]:
        matched = []
        for term in terms:
            if cls._contains_term(text, term):
                matched.append(term)
        return matched

    # ── Core sentiment analysis ───────────────────────────────────
    def analyze_headline(self, text: str) -> dict:
        """
        Analyze a single headline.
        Returns: {"headline": str, "label": str, "score": float, "scores": dict}
        """
        text = self._coerce_text(text).strip()
        if not text:
            return {
                "headline": "",
                "label": "neutral",
                "score": 0.5,
                "scores": {"positive": 0.0, "negative": 0.0, "neutral": 1.0},
            }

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
        Determine if a headline or article context is actually relevant to
        a specific sector. Uses boundary-aware phrase matching so short
        tokens do not trigger false positives.

        Replaces the "NO FORCED
        CONNECTIONS" prompt engineering rule.
        
        Returns:
          {
            "is_relevant": bool,
            "relevance_type": "direct" | "indirect" | "none",
            "is_geopolitical": bool,
            "confidence": float,
          }
        """
        text_normalized = self._normalize_text(headline)
        rules = SECTOR_RELEVANCE.get(sector, {})
        primary_matches = self._match_terms(text_normalized, rules.get("primary", []))
        secondary_matches = self._match_terms(text_normalized, rules.get("secondary", []))
        company_matches = self._match_terms(text_normalized, rules.get("companies", []))
        exclusion_matches = self._match_terms(
            text_normalized, SECTOR_EXCLUSIONS.get(sector, [])
        )
        geo_matches = self._match_terms(text_normalized, GEO_KEYWORDS)
        is_geopolitical = bool(geo_matches)

        generic_primary_only = bool(primary_matches) and all(
            match in {"bank", "banking"} for match in primary_matches
        )

        if exclusion_matches and (
            (not primary_matches and not company_matches) or
            (generic_primary_only and not company_matches and not secondary_matches)
        ):
            return {
                "is_relevant": False,
                "relevance_type": "none",
                "is_geopolitical": is_geopolitical,
                "confidence": 0.05,
                "matched_keywords": [],
            }

        evidence_score = (
            len(primary_matches) * 0.38 +
            len(company_matches) * 0.34 +
            len(secondary_matches) * 0.16
        )

        matched_keywords = primary_matches + company_matches + secondary_matches

        if primary_matches or company_matches:
            confidence = 0.68 + min(0.27, evidence_score * 0.08)
            if len(primary_matches) + len(company_matches) >= 2:
                confidence += 0.05
            return {
                "is_relevant": True,
                "relevance_type": "direct",
                "is_geopolitical": is_geopolitical,
                "confidence": round(min(0.97, confidence), 4),
                "matched_keywords": matched_keywords,
            }

        if len(secondary_matches) >= 2:
            return {
                "is_relevant": True,
                "relevance_type": "indirect",
                "is_geopolitical": is_geopolitical,
                "confidence": round(min(0.79, 0.54 + len(secondary_matches) * 0.08), 4),
                "matched_keywords": matched_keywords,
            }

        # Geopolitical but not directly relevant to sector
        if is_geopolitical:
            if sector in GEO_SENSITIVE_SECTORS and (secondary_matches or primary_matches):
                return {
                    "is_relevant": True,
                    "relevance_type": "indirect",
                    "is_geopolitical": True,
                    "confidence": 0.52,
                    "matched_keywords": matched_keywords + geo_matches,
                }
            else:
                return {
                    "is_relevant": False,
                    "relevance_type": "none",
                    "is_geopolitical": True,
                    "confidence": 0.2,
                    "matched_keywords": geo_matches,
                }

        return {
            "is_relevant": False,
            "relevance_type": "none",
            "is_geopolitical": False,
            "confidence": 0.1,
            "matched_keywords": matched_keywords,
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

        for item in headlines:
            if isinstance(item, dict):
                headline = item.get("headline", "").strip()
                summary = item.get("summary", "").strip()
                context_text = " ".join(part for part in [headline, summary] if part)
                source_bias = 1.12 if item.get("sector_origin") == sector else 1.0
                relevance_threshold = 0.52 if item.get("sector_origin") == sector else 0.66
                source_name = item.get("source", "")
            else:
                headline = str(item).strip()
                context_text = headline
                source_bias = 1.0
                relevance_threshold = 0.66
                source_name = ""

            if not headline:
                continue

            rel = self.classify_sector_relevance(context_text, sector)
            if rel["is_relevant"]:
                if rel["confidence"] < relevance_threshold:
                    irrelevant.append({"headline": headline, "relevance": rel})
                    continue

                sent = self.analyze_headline(headline)
                weight = rel["confidence"] * source_bias
                if rel["relevance_type"] == "direct":
                    weight *= 1.08
                relevant.append({
                    **sent,
                    "headline": headline,
                    "source": source_name,
                    "relevance": rel,
                    "weight": round(weight, 4),
                })
            else:
                irrelevant.append({"headline": headline, "relevance": rel})

        # Aggregate only relevant headlines
        if relevant:
            weights = np.array([r["weight"] for r in relevant], dtype=float)
            pos_scores = np.array([r["scores"]["positive"] for r in relevant], dtype=float)
            neg_scores = np.array([r["scores"]["negative"] for r in relevant], dtype=float)
            neu_scores = np.array([r["scores"]["neutral"] for r in relevant], dtype=float)
            avg_relevance_conf = float(np.mean([r["relevance"]["confidence"] for r in relevant]))

            weighted_total = float(np.sum(weights)) if len(weights) else 0.0
            positive_weight = sum(r["weight"] for r in relevant if r["label"] == "positive")
            negative_weight = sum(r["weight"] for r in relevant if r["label"] == "negative")
            neutral_weight = sum(r["weight"] for r in relevant if r["label"] == "neutral")

            avg_pos = float(np.average(pos_scores, weights=weights))
            avg_neg = float(np.average(neg_scores, weights=weights))
            avg_neu = float(np.average(neu_scores, weights=weights))

            if len(relevant) == 1 and avg_relevance_conf < 0.78:
                sector_sentiment = "neutral"
                sector_score = 0.5
            elif avg_pos > avg_neg + 0.08 and avg_pos > avg_neu + 0.04:
                sector_sentiment = "positive"
                sector_score = float(avg_pos * (0.85 + avg_relevance_conf * 0.15))
            elif avg_neg > avg_pos + 0.08 and avg_neg > avg_neu + 0.04:
                sector_sentiment = "negative"
                sector_score = float(avg_neg * (0.85 + avg_relevance_conf * 0.15))
            else:
                sector_sentiment = "neutral"
                sector_score = 0.5
        else:
            sector_sentiment = "neutral"
            sector_score = 0.5
            avg_relevance_conf = 0.0
            weighted_total = 0.0
            positive_weight = 0.0
            negative_weight = 0.0
            neutral_weight = 0.0

        geo_count = sum(
            1 for r in relevant if r.get("relevance", {}).get("is_geopolitical")
        )

        relevant_sorted = sorted(
            relevant,
            key=lambda item: (item.get("weight", 0), item.get("score", 0)),
            reverse=True,
        )

        return {
            "sector": sector,
            "sector_sentiment": sector_sentiment,
            "sector_score": round(sector_score, 4),
            "relevant_count": len(relevant),
            "total_count": len(headlines),
            "geo_headlines": geo_count,
            "relevance_confidence": round(avg_relevance_conf, 4),
            "coverage_ratio": round(len(relevant) / max(len(headlines), 1), 4),
            "positive_pct": round((positive_weight / weighted_total) * 100, 1) if weighted_total else 0.0,
            "negative_pct": round((negative_weight / weighted_total) * 100, 1) if weighted_total else 0.0,
            "neutral_pct": round((neutral_weight / weighted_total) * 100, 1) if weighted_total else 100.0,
            "bullish_headlines": [
                item for item in relevant_sorted[:3]
                if item["scores"]["positive"] >= 0.5
            ],
            "bearish_headlines": [
                item for item in relevant_sorted[:3]
                if item["scores"]["negative"] >= 0.5
            ],
            "relevant_headlines": relevant_sorted,
            "irrelevant_count": len(irrelevant),
        }
