"""
GeoAlpha Hybrid Signal Combiner
================================
Merges technical guardrail signals + FinBERT ML sentiment
into a final, reliable market signal.

The Winning Logic:
  - Guardrails AGREE with Brain → High-confidence signal
  - Guardrails DISAGREE with Brain → Hold (explain conflict)
  - Only Guardrails available → Medium-confidence technical signal
  - Only Brain available → Medium-confidence sentiment signal
"""

from dataclasses import dataclass, field


@dataclass
class HybridSignal:
    """The final output of the hybrid system."""
    sector: str
    signal: str            # "🟢 Strong Invest" / "🟡 Hold" / "🔴 Strong Avoid"
    confidence: float      # 0.0 – 1.0
    technical_direction: str
    technical_confidence: float
    sentiment_label: str
    sentiment_score: float
    agreement: str         # "ALIGNED" / "CONFLICT" / "PARTIAL"
    reasoning: list = field(default_factory=list)
    crash_warning: bool = False
    rally_alert: bool = False
    technical_details: dict = field(default_factory=dict)
    sentiment_details: dict = field(default_factory=dict)


class HybridSignalCombiner:
    """
    Combines technical guardrails + ML sentiment into final signal.
    
    Signal Matrix:
    ┌──────────────┬───────────┬───────────┬───────────┐
    │ Tech / Sent  │ Positive  │ Neutral   │ Negative  │
    ├──────────────┼───────────┼───────────┼───────────┤
    │ BULLISH      │ 🟢 STRONG │ 🟢 INVEST │ 🟡 HOLD   │
    │ NEUTRAL      │ 🟢 INVEST │ 🟡 HOLD   │ 🟡 HOLD   │
    │ BEARISH      │ 🟡 HOLD   │ 🔴 AVOID  │ 🔴 STRONG │
    └──────────────┴───────────┴───────────┴───────────┘
    """

    # Signal matrix: (technical_direction, sentiment_label) → signal
    SIGNAL_MATRIX = {
        ("BULLISH",  "positive"): ("🟢 Strong Invest", 0.90, "ALIGNED"),
        ("BULLISH",  "neutral"):  ("🟢 Invest",        0.70, "PARTIAL"),
        ("BULLISH",  "negative"): ("🟡 Hold",          0.50, "CONFLICT"),
        ("NEUTRAL",  "positive"): ("🟢 Invest",        0.60, "PARTIAL"),
        ("NEUTRAL",  "neutral"):  ("🟡 Hold",          0.50, "ALIGNED"),
        ("NEUTRAL",  "negative"): ("🟡 Hold",          0.55, "PARTIAL"),
        ("BEARISH",  "positive"): ("🟡 Hold",          0.50, "CONFLICT"),
        ("BEARISH",  "neutral"):  ("🔴 Avoid",         0.65, "PARTIAL"),
        ("BEARISH",  "negative"): ("🔴 Strong Avoid",  0.90, "ALIGNED"),
    }

    def combine_signals(
        self,
        technical: dict,
        sentiment: dict,
        sector: str,
        daily_change_pct: float = 0.0,
    ) -> HybridSignal:
        """
        Core hybrid combination logic.
        
        Args:
            technical: from TechnicalGuardrails.analyze_sector()
              {"direction": str, "confidence": float, "score": float, "reasons": list}
            sentiment: from SentimentEngine.analyze_sector_headlines()
              {"sector_sentiment": str, "sector_score": float, ...}
            sector: sector name
            daily_change_pct: Nifty sector % change today
        
        Returns:
            HybridSignal with final signal, confidence, reasoning
        """
        tech_dir = technical.get("direction", "NEUTRAL")
        tech_conf = technical.get("confidence", 0.3)
        tech_reasons = technical.get("reasons", [])

        raw_sent_label = sentiment.get("sector_sentiment", "neutral")
        sent_score = sentiment.get("sector_score", 0.5)
        relevant_count = sentiment.get("relevant_count", 0)

        # ── Fix: Reclassify weak sentiment scores ──
        # A "positive" label with only 30% score is actually neutral/mixed.
        # Thresholds: >60% = strong, 40-60% = neutral, <40% = weak/opposite
        if raw_sent_label == "positive" and sent_score < 0.40:
            sent_label = "neutral"  # 30% positive is NOT positive
        elif raw_sent_label == "negative" and sent_score < 0.40:
            sent_label = "neutral"  # weak negative is neutral
        else:
            sent_label = raw_sent_label

        # ── Volatility override ──
        # Move < 1% → cap at Hold regardless of other signals
        if abs(daily_change_pct) < 1.0:
            return HybridSignal(
                sector=sector,
                signal="🟡 Hold",
                confidence=0.60,
                technical_direction=tech_dir,
                technical_confidence=tech_conf,
                sentiment_label=sent_label,
                sentiment_score=sent_score,
                agreement="VOLATILITY_CAP",
                reasoning=[
                    f"Daily move {daily_change_pct:+.2f}% — under 1% threshold",
                    "Normal daily volatility — signal capped at Hold",
                    *tech_reasons[:2],
                ],
                technical_details=technical,
                sentiment_details=sentiment,
            )

        # ── Look up signal matrix ──
        key = (tech_dir, sent_label)
        base_signal, base_conf, agreement = self.SIGNAL_MATRIX.get(
            key, ("🟡 Hold", 0.50, "PARTIAL")
        )

        # ── Confidence adjustment ──
        # Weight: 50% technical + 35% sentiment + 15% news volume
        news_conf = min(1.0, relevant_count / 5.0) if relevant_count else 0.3
        final_conf = (
            tech_conf * 0.50 +
            sent_score * 0.35 +
            news_conf * 0.15
        )

        # Boost confidence when both layers strongly agree
        if agreement == "ALIGNED" and tech_conf > 0.6 and sent_score > 0.6:
            final_conf = min(1.0, final_conf * 1.2)

        # Decrease confidence on conflict
        if agreement == "CONFLICT":
            final_conf *= 0.7

        # ── Build reasoning chain ──
        reasoning = []

        # Technical reasoning
        reasoning.append(
            f"⚙️ Technical: {tech_dir} (confidence {tech_conf:.0%})"
        )
        for r in tech_reasons[:3]:
            reasoning.append(f"   → {r}")

        # Sentiment reasoning
        reasoning.append(
            f"🧠 Sentiment: {sent_label} (score {sent_score:.0%}, "
            f"{relevant_count} relevant headlines)"
        )

        # Agreement status
        if agreement == "ALIGNED":
            reasoning.append(
                "✅ Guardrails and Brain AGREE — high-confidence signal"
            )
        elif agreement == "CONFLICT":
            reasoning.append(
                "⚠️ Guardrails and Brain DISAGREE — defaulting to Hold"
            )
        elif agreement == "PARTIAL":
            reasoning.append(
                "🔄 Partial alignment — moderate confidence"
            )

        # ── Sentiment-Price Mismatch Detection ──
        # If sentiment says positive but price is falling, or vice versa,
        # flag a sentiment lag warning and reduce confidence.
        if sent_label == "positive" and daily_change_pct < -0.5:
            reasoning.append(
                f"⚠️ SENTIMENT LAG: Sentiment is positive ({sent_score:.0%}) "
                f"but price fell {daily_change_pct:+.2f}%. "
                f"Likely: (1) headlines lag price action, or "
                f"(2) headlines are broad market, not sector-specific. "
                f"Confidence reduced."
            )
            final_conf *= 0.80  # 20% confidence penalty
        elif sent_label == "negative" and daily_change_pct > 0.5:
            reasoning.append(
                f"⚠️ SENTIMENT LAG: Sentiment is negative ({sent_score:.0%}) "
                f"but price rose {daily_change_pct:+.2f}%. "
                f"Likely: (1) market pricing in recovery ahead of news, or "
                f"(2) institutional buying despite negative headlines. "
                f"Confidence reduced."
            )
            final_conf *= 0.80

        # ── Crash / Rally detection ──
        crash_warning = (
            tech_dir == "BEARISH" and
            sent_label == "negative" and
            abs(daily_change_pct) > 2.0 and
            daily_change_pct < 0
        )
        rally_alert = (
            tech_dir == "BULLISH" and
            sent_label == "positive" and
            abs(daily_change_pct) > 2.0 and
            daily_change_pct > 0
        )

        if crash_warning:
            reasoning.append(
                "🚨 CRASH WARNING: Technicals bearish + Negative sentiment + "
                f"Large drop ({daily_change_pct:+.2f}%)"
            )
            base_signal = "🔴 Strong Avoid"
            final_conf = max(final_conf, 0.85)

        if rally_alert:
            reasoning.append(
                "🚀 RALLY ALERT: Technicals bullish + Positive sentiment + "
                f"Large rally ({daily_change_pct:+.2f}%)"
            )
            base_signal = "🟢 Strong Invest"
            final_conf = max(final_conf, 0.85)

        # ── Fix: Confidence-gated signal downgrade ──
        # Signal strength MUST match confidence level.
        # Strong signals require high confidence; low confidence caps at weaker signals.
        #   <50% confidence → Hold / Neutral (never Invest or Avoid)
        #   50-65% confidence → Invest / Avoid (never Strong)
        #   >65% confidence → Strong Invest / Strong Avoid
        final_conf_clamped = round(min(1.0, final_conf), 2)

        if final_conf_clamped < 0.50:
            # Low confidence → cap at Hold regardless of matrix output
            if "Invest" in base_signal or "Avoid" in base_signal:
                original_signal = base_signal
                base_signal = "🟡 Hold"
                reasoning.append(
                    f"📉 Confidence downgrade: {original_signal} → Hold "
                    f"(confidence {final_conf_clamped:.0%} < 50% threshold)"
                )
        elif final_conf_clamped < 0.65:
            # Medium confidence → cap at regular Invest/Avoid
            if "Strong Invest" in base_signal:
                base_signal = "🟢 Invest"
                reasoning.append(
                    f"📉 Confidence cap: Strong Invest → Invest "
                    f"(confidence {final_conf_clamped:.0%} < 65% threshold)"
                )
            elif "Strong Avoid" in base_signal:
                base_signal = "🔴 Avoid"
                reasoning.append(
                    f"📉 Confidence cap: Strong Avoid → Avoid "
                    f"(confidence {final_conf_clamped:.0%} < 65% threshold)"
                )

        return HybridSignal(
            sector=sector,
            signal=base_signal,
            confidence=final_conf_clamped,
            technical_direction=tech_dir,
            technical_confidence=tech_conf,
            sentiment_label=sent_label,
            sentiment_score=sent_score,
            agreement=agreement,
            reasoning=reasoning,
            crash_warning=crash_warning,
            rally_alert=rally_alert,
            technical_details=technical,
            sentiment_details=sentiment,
        )

    # ── Fear & Greed Index ────────────────────────────────────
    @staticmethod
    def compute_fear_greed(
        sector_signals: list,
        global_sentiment: dict,
    ) -> dict:
        """
        Compute a market-wide Fear & Greed score (0-100).
        0 = Extreme Fear, 100 = Extreme Greed
        
        Components:
          - Sector signal consensus (40%)
          - Global news sentiment (30%)
          - Average technical score (30%)
        """
        if not sector_signals:
            return {"score": 50, "label": "Neutral", "components": {}}

        # Sector consensus
        bullish = sum(1 for s in sector_signals if "Invest" in s.signal)
        bearish = sum(1 for s in sector_signals if "Avoid" in s.signal)
        total = len(sector_signals) or 1
        sector_score = ((bullish - bearish) / total + 1) / 2 * 100  # 0-100

        # Sentiment score
        sent_score_raw = global_sentiment.get("aggregate_score", 0.5)
        sent_label = global_sentiment.get("aggregate_label", "neutral")
        if sent_label == "negative":
            sent_score = (1 - sent_score_raw) * 100
        elif sent_label == "positive":
            sent_score = sent_score_raw * 100
        else:
            sent_score = 50

        # Technical average
        tech_scores = [s.technical_confidence for s in sector_signals]
        tech_dirs = [1 if s.technical_direction == "BULLISH" else -1 if s.technical_direction == "BEARISH" else 0 for s in sector_signals]
        avg_tech = sum(d * c for d, c in zip(tech_dirs, tech_scores)) / total
        tech_score = (avg_tech + 1) / 2 * 100  # normalize to 0-100

        # Weighted composite
        composite = (
            sector_score * 0.40 +
            sent_score * 0.30 +
            tech_score * 0.30
        )
        composite = max(0, min(100, composite))

        # Label
        if composite >= 75:
            label = "Extreme Greed"
        elif composite >= 60:
            label = "Greed"
        elif composite >= 40:
            label = "Neutral"
        elif composite >= 25:
            label = "Fear"
        else:
            label = "Extreme Fear"

        return {
            "score": round(composite),
            "label": label,
            "components": {
                "sector_consensus": round(sector_score),
                "news_sentiment": round(sent_score),
                "technical_avg": round(tech_score),
            },
        }
