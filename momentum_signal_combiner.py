"""
GeoAlpha Momentum Signal Combiner
=================================
Momentum leads, technicals confirm, volume validates, sentiment filters.
This keeps sector signals responsive to price action while still rejecting
weak or low-relevance news.
"""

from dataclasses import dataclass, field


@dataclass
class HybridSignal:
    sector: str
    signal: str
    confidence: float
    technical_direction: str
    technical_confidence: float
    sentiment_label: str
    sentiment_score: float
    agreement: str
    reasoning: list = field(default_factory=list)
    crash_warning: bool = False
    rally_alert: bool = False
    technical_details: dict = field(default_factory=dict)
    sentiment_details: dict = field(default_factory=dict)
    momentum_score: float = 0.5
    volume_score: float = 0.5
    breadth: str = "UNKNOWN"


class HybridSignalCombiner:
    """Momentum-first hybrid signal engine."""

    @staticmethod
    def _daily_to_score(change_pct: float) -> float:
        if change_pct >= 3.0:
            return 0.95
        if change_pct >= 2.0:
            return 0.85
        if change_pct >= 1.0:
            return 0.70
        if change_pct >= 0.5:
            return 0.58
        if change_pct >= -0.5:
            return 0.50
        if change_pct >= -1.0:
            return 0.42
        if change_pct >= -2.0:
            return 0.30
        if change_pct >= -3.0:
            return 0.15
        return 0.05

    @staticmethod
    def compute_momentum_score(
        daily_change_pct: float,
        weekly_change_pct: float = 0.0,
        ma_direction: str = "NEUTRAL",
    ) -> tuple[float, str]:
        daily_score = HybridSignalCombiner._daily_to_score(daily_change_pct)
        weekly_score = HybridSignalCombiner._daily_to_score(weekly_change_pct / 2.0)

        if ma_direction == "BULLISH":
            ma_score = 0.70
        elif ma_direction == "BEARISH":
            ma_score = 0.30
        else:
            ma_score = 0.50

        score = daily_score * 0.40 + weekly_score * 0.30 + ma_score * 0.30
        score = max(0.0, min(1.0, score))

        if score >= 0.80:
            label = "STRONG_BULLISH"
        elif score >= 0.65:
            label = "BULLISH"
        elif score >= 0.55:
            label = "MODERATE_BULLISH"
        elif score >= 0.52:
            label = "LEAN_BULLISH"
        elif score >= 0.48:
            label = "NEUTRAL"
        elif score >= 0.42:
            label = "LEAN_BEARISH"
        elif score >= 0.35:
            label = "MODERATE_BEARISH"
        elif score >= 0.20:
            label = "BEARISH"
        else:
            label = "STRONG_BEARISH"

        return round(score, 3), label

    @staticmethod
    def compute_volume_score(volume_data: dict, daily_change_pct: float) -> tuple[float, str]:
        ratio = volume_data.get("ratio", 1.0)
        is_anomaly = volume_data.get("is_anomaly", False)
        vol_signal = volume_data.get("signal", "NORMAL")
        data_valid = volume_data.get("data_valid", True)

        if not data_valid or vol_signal == "NO_DATA":
            return 0.50, "NO_DATA"

        if not is_anomaly:
            if ratio < 0.8:
                return 0.45, "VERY_WEAK"
            if ratio < 1.0:
                return 0.48, "WEAK"
            return 0.50, "NORMAL"

        if vol_signal in ("HIGH", "EXTREME", "ABOVE_AVERAGE"):
            if daily_change_pct > 0.5:
                score = min(0.95, 0.65 + max(0.0, ratio - 1.2) * 0.15)
                return round(score, 3), "INSTITUTIONAL_BUYING"
            if daily_change_pct < -0.5:
                score = max(0.05, 0.35 - max(0.0, ratio - 1.2) * 0.15)
                return round(score, 3), "INSTITUTIONAL_SELLING"
            return 0.50, "HIGH_VOL_FLAT"

        if vol_signal == "LOW":
            return 0.45, "VERY_WEAK_PARTICIPATION"

        return 0.50, "NORMAL"

    @staticmethod
    def compute_sentiment_score(sentiment: dict, daily_change_pct: float) -> tuple[float, str]:
        raw_label = sentiment.get("sector_sentiment", "neutral")
        raw_score = sentiment.get("sector_score", 0.5)
        relevant_count = sentiment.get("relevant_count", 0)
        relevance_conf = sentiment.get("relevance_confidence", 0.0)
        negative_pct = sentiment.get("negative_pct", 0.0)
        positive_pct = sentiment.get("positive_pct", 0.0)

        if raw_label == "positive" and raw_score < 0.40:
            label = "neutral"
        elif raw_label == "negative" and raw_score < 0.40:
            label = "neutral"
        else:
            label = raw_label

        if relevant_count < 2 or relevance_conf < 0.60:
            return 0.50, "INSUFFICIENT_DATA"

        relevance_factor = max(0.55, min(1.0, relevance_conf))
        dampener = 0.65 if relevant_count < 5 else 1.0

        if label == "negative" and daily_change_pct > 0.5 and negative_pct >= 55.0:
            divergence_boost = min(0.20, raw_score * 0.20 * relevance_factor)
            score = min(0.80, 0.58 + divergence_boost) * dampener + (1.0 - dampener) * 0.50
            return round(score, 3), "DIVERGENCE_BULLISH"

        if label == "positive" and daily_change_pct < -0.5 and positive_pct >= 55.0:
            divergence_penalty = min(0.20, raw_score * 0.20 * relevance_factor)
            score = max(0.20, 0.42 - divergence_penalty) * dampener + (1.0 - dampener) * 0.50
            return round(score, 3), "DIVERGENCE_BEARISH"

        if label == "positive":
            score = 0.55 + raw_score * 0.15 * relevance_factor
            return round(score * dampener + (1.0 - dampener) * 0.50, 3), "POSITIVE"

        if label == "negative":
            score = 0.45 - raw_score * 0.15 * relevance_factor
            return round(score * dampener + (1.0 - dampener) * 0.50, 3), "NEGATIVE"

        return 0.50, "NEUTRAL"

    @staticmethod
    def compute_technical_score(technical: dict) -> tuple[float, str]:
        direction = technical.get("direction", "NEUTRAL")
        raw_score = technical.get("score", 0.0)
        normalized = (raw_score + 1.0) / 2.0
        normalized = max(0.0, min(1.0, normalized))
        return round(normalized, 3), direction

    @staticmethod
    def compute_breadth_modifier(stock_consensus: str, has_divergence: bool) -> tuple[float, str]:
        if stock_consensus == "ALL_BULLISH":
            return 1.20, "STRONG_BREADTH"
        if stock_consensus == "MOSTLY_BULLISH":
            return 1.10, "GOOD_BREADTH"
        if stock_consensus == "ALL_BEARISH":
            return 1.20, "STRONG_BEARISH_BREADTH"
        if stock_consensus == "MOSTLY_BEARISH":
            return 1.10, "BEARISH_BREADTH"
        if stock_consensus == "SPLIT" or has_divergence:
            return 0.85, "SPLIT_BREADTH"
        return 1.0, "NEUTRAL_BREADTH"

    def combine_signals(
        self,
        technical: dict,
        sentiment: dict,
        sector: str,
        daily_change_pct: float = 0.0,
    ) -> HybridSignal:
        reasoning = []

        index_analysis = technical.get("index_analysis") or {}
        weekly_change = index_analysis.get("weekly_change", 0.0)
        if weekly_change == 0.0:
            stock_analyses = technical.get("stock_analyses", [])
            weekly_changes = [
                s.get("weekly_change", 0.0)
                for s in stock_analyses
                if s.get("weekly_change", 0.0) != 0.0
            ]
            if weekly_changes:
                weekly_change = sum(weekly_changes) / len(weekly_changes)

        ma_direction = index_analysis.get("ma", {}).get("signal", "NEUTRAL")
        momentum_score, momentum_label = self.compute_momentum_score(
            daily_change_pct, weekly_change, ma_direction
        )

        tech_score, tech_label = self.compute_technical_score(technical)
        tech_conf = technical.get("confidence", 0.3)
        tech_reasons = technical.get("reasons", [])

        volume_data = index_analysis.get(
            "volume",
            {"ratio": 1.0, "is_anomaly": False, "signal": "NORMAL", "data_valid": True},
        )
        volume_score, volume_label = self.compute_volume_score(volume_data, daily_change_pct)

        sentiment_score, sentiment_label = self.compute_sentiment_score(sentiment, daily_change_pct)
        raw_sent_label = sentiment.get("sector_sentiment", "neutral")
        raw_sent_score = sentiment.get("sector_score", 0.5)
        relevant_count = sentiment.get("relevant_count", 0)
        relevance_conf = sentiment.get("relevance_confidence", 0.0)

        if relevant_count < 5 or relevance_conf < 0.75:
            w_mom, w_tech, w_vol, w_sent = 0.50, 0.25, 0.20, 0.05
        else:
            w_mom, w_tech, w_vol, w_sent = 0.40, 0.25, 0.20, 0.15

        final_score = (
            momentum_score * w_mom +
            tech_score * w_tech +
            volume_score * w_vol +
            sentiment_score * w_sent
        )

        stock_consensus = technical.get("stock_consensus", "NO_DATA")
        has_divergence = technical.get("has_divergence", False)
        breadth_mult, breadth_label = self.compute_breadth_modifier(stock_consensus, has_divergence)

        if breadth_mult > 1.0:
            if final_score > 0.5:
                final_score = 0.5 + (final_score - 0.5) * breadth_mult
            elif final_score < 0.5:
                final_score = 0.5 - (0.5 - final_score) * breadth_mult
        elif breadth_mult < 1.0:
            final_score = 0.5 + (final_score - 0.5) * breadth_mult

        final_score = max(0.0, min(1.0, final_score))

        if final_score >= 0.70:
            signal = "🟢 Strong Invest"
        elif final_score >= 0.55:
            signal = "🟢 Invest"
        elif final_score >= 0.45:
            signal = "🟡 Hold"
        elif final_score >= 0.30:
            signal = "🔴 Avoid"
        else:
            signal = "🔴 Strong Avoid"

        if sentiment_label == "DIVERGENCE_BULLISH":
            agreement = "DIVERGENCE_BULLISH"
        elif sentiment_label == "DIVERGENCE_BEARISH":
            agreement = "DIVERGENCE_BEARISH"
        elif momentum_label in ("STRONG_BULLISH", "BULLISH", "MODERATE_BULLISH") and tech_label == "BULLISH":
            agreement = "ALIGNED"
        elif momentum_label in ("STRONG_BEARISH", "BEARISH", "MODERATE_BEARISH") and tech_label == "BEARISH":
            agreement = "ALIGNED"
        elif momentum_label in ("STRONG_BULLISH", "BULLISH", "MODERATE_BULLISH") and tech_label == "BEARISH":
            agreement = "CONFLICT"
        elif momentum_label in ("STRONG_BEARISH", "BEARISH", "MODERATE_BEARISH") and tech_label == "BULLISH":
            agreement = "CONFLICT"
        else:
            agreement = "PARTIAL"

        crash_warning = (
            final_score < 0.25 and
            daily_change_pct < -2.0 and
            volume_label == "INSTITUTIONAL_SELLING"
        )
        rally_alert = (
            final_score > 0.75 and
            daily_change_pct > 2.0 and
            volume_label == "INSTITUTIONAL_BUYING"
        )

        if crash_warning:
            signal = "🔴 Strong Avoid"
        if rally_alert:
            signal = "🟢 Strong Invest"

        reasoning.append(
            f"📈 Momentum: {momentum_label} (score {momentum_score:.2f}, daily {daily_change_pct:+.2f}%, weekly {weekly_change:+.2f}%)"
        )
        reasoning.append(
            f"⚙️ Technical: {tech_label} (score {tech_score:.2f}, confidence {tech_conf:.0%})"
        )
        for reason in tech_reasons[:2]:
            reasoning.append(f"   → {reason}")
        reasoning.append(
            f"📊 Volume: {volume_label} (score {volume_score:.2f}, ratio {volume_data.get('ratio', 1.0):.1f}x)"
        )
        reasoning.append(
            f"🧠 Sentiment: {sentiment_label} (score {sentiment_score:.2f}, raw {raw_sent_label} {raw_sent_score:.0%}, relevance {relevance_conf:.0%}, {relevant_count} headlines)"
        )

        if sentiment_label == "DIVERGENCE_BULLISH":
            reasoning.append(
                f"🔥 Price rose {daily_change_pct:+.2f}% despite negative sector news. That usually signals institutional accumulation."
            )
        elif sentiment_label == "DIVERGENCE_BEARISH":
            reasoning.append(
                f"⚠️ Price fell {daily_change_pct:+.2f}% despite positive sector news. That usually signals distribution."
            )

        if breadth_label != "NEUTRAL_BREADTH":
            reasoning.append(f"🏭 Breadth: {breadth_label} (consensus {stock_consensus})")

        if agreement == "ALIGNED":
            if signal == "🟡 Hold":
                reasoning.append(
                    "⚠️ Momentum and technicals agree, but weak volume and/or weak news keep conviction capped at Hold."
                )
            else:
                reasoning.append("✅ Momentum and technicals agree with strong enough confirmation.")
        elif agreement == "CONFLICT":
            reasoning.append("⚠️ Momentum and technicals conflict.")

        if crash_warning:
            reasoning.append("🚨 Crash warning: heavy downside with institutional selling.")
        if rally_alert:
            reasoning.append("🚀 Rally alert: strong upside with institutional buying.")

        reasoning.append(
            f"📐 Composite: {final_score:.2f} (M {momentum_score:.2f}×{w_mom:.2f}, T {tech_score:.2f}×{w_tech:.2f}, V {volume_score:.2f}×{w_vol:.2f}, S {sentiment_score:.2f}×{w_sent:.2f})"
        )

        confidence = final_score if final_score >= 0.5 else 1.0 - final_score
        confidence = round(confidence, 2)

        display_sentiment_label = raw_sent_label
        if raw_sent_label == "positive" and raw_sent_score < 0.40:
            display_sentiment_label = "neutral"
        elif raw_sent_label == "negative" and raw_sent_score < 0.40:
            display_sentiment_label = "neutral"

        return HybridSignal(
            sector=sector,
            signal=signal,
            confidence=confidence,
            technical_direction=tech_label,
            technical_confidence=tech_conf,
            sentiment_label=display_sentiment_label,
            sentiment_score=raw_sent_score,
            agreement=agreement,
            reasoning=reasoning,
            crash_warning=crash_warning,
            rally_alert=rally_alert,
            technical_details=technical,
            sentiment_details=sentiment,
            momentum_score=momentum_score,
            volume_score=volume_score,
            breadth=breadth_label,
        )

    @staticmethod
    def compute_fear_greed(sector_signals: list, global_sentiment: dict) -> dict:
        if not sector_signals:
            return {"score": 50, "label": "Neutral", "components": {}}

        bullish = sum(1 for signal in sector_signals if "Invest" in signal.signal)
        bearish = sum(1 for signal in sector_signals if "Avoid" in signal.signal)
        total = len(sector_signals) or 1
        sector_score = ((bullish - bearish) / total + 1) / 2 * 100

        sent_score_raw = global_sentiment.get("aggregate_score", 0.5)
        sent_label = global_sentiment.get("aggregate_label", "neutral")
        if sent_label == "negative":
            sent_score = (1 - sent_score_raw) * 100
        elif sent_label == "positive":
            sent_score = sent_score_raw * 100
        else:
            sent_score = 50

        tech_dirs = [
            1 if signal.technical_direction == "BULLISH"
            else -1 if signal.technical_direction == "BEARISH"
            else 0
            for signal in sector_signals
        ]
        tech_scores = [signal.technical_confidence for signal in sector_signals]
        avg_tech = sum(direction * score for direction, score in zip(tech_dirs, tech_scores)) / total
        tech_score = (avg_tech + 1) / 2 * 100

        momentum_avg = sum(signal.momentum_score for signal in sector_signals) / total * 100

        composite = (
            sector_score * 0.35 +
            sent_score * 0.25 +
            tech_score * 0.20 +
            momentum_avg * 0.20
        )
        composite = max(0, min(100, composite))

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
                "momentum": round(momentum_avg),
            },
        }
