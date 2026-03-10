import unittest

from momentum_signal_combiner import HybridSignalCombiner
from sentiment_engine import SentimentEngine


def make_technical(
    direction="NEUTRAL",
    confidence=0.5,
    score=0.0,
    consensus="NO_DATA",
    has_divergence=False,
    volume_ratio=1.0,
    volume_anomaly=False,
    volume_signal="NORMAL",
    volume_data_valid=True,
    daily_change_pct=0.0,
    weekly_change=0.0,
    ma_signal="NEUTRAL",
):
    return {
        "direction": direction,
        "confidence": confidence,
        "score": score,
        "reasons": ["RSI 50 - neutral zone", "MA trend check"],
        "stock_consensus": consensus,
        "has_divergence": has_divergence,
        "index_analysis": {
            "status": "ok",
            "volume": {
                "ratio": volume_ratio,
                "is_anomaly": volume_anomaly,
                "signal": volume_signal,
                "data_valid": volume_data_valid,
            },
            "daily_change": {"change_pct": daily_change_pct},
            "weekly_change": weekly_change,
            "ma": {"signal": ma_signal, "strength": 0.5, "spread_pct": 1.0},
        },
        "stock_analyses": [],
        "subsectors": {},
        "top_picks": [],
        "avoid_picks": [],
        "macro_weights": {},
    }


def make_sentiment(
    label="neutral",
    score=0.5,
    relevant_count=5,
    relevance_confidence=0.8,
    negative_pct=0.0,
    positive_pct=0.0,
):
    if label == "negative" and negative_pct == 0.0:
        negative_pct = score * 100
    if label == "positive" and positive_pct == 0.0:
        positive_pct = score * 100

    return {
        "sector_sentiment": label,
        "sector_score": score,
        "relevant_count": relevant_count,
        "relevance_confidence": relevance_confidence,
        "negative_pct": negative_pct,
        "positive_pct": positive_pct,
    }


class MomentumCombinerTests(unittest.TestCase):
    def setUp(self):
        self.combiner = HybridSignalCombiner()

    def test_negative_sentiment_rising_price_is_divergence_bullish(self):
        technical = make_technical(
            direction="NEUTRAL",
            confidence=0.2,
            score=0.05,
            consensus="MOSTLY_BULLISH",
            weekly_change=2.5,
            ma_signal="BULLISH",
        )
        sentiment = make_sentiment(
            label="negative",
            score=0.83,
            relevant_count=6,
            relevance_confidence=0.86,
            negative_pct=78.0,
        )

        result = self.combiner.combine_signals(
            technical=technical,
            sentiment=sentiment,
            sector="Metals",
            daily_change_pct=1.26,
        )

        self.assertIn("Invest", result.signal)
        self.assertEqual(result.agreement, "DIVERGENCE_BULLISH")

    def test_small_move_is_not_forced_hold(self):
        technical = make_technical(
            direction="BULLISH",
            confidence=0.8,
            score=0.5,
            consensus="ALL_BULLISH",
            volume_ratio=2.0,
            volume_anomaly=True,
            volume_signal="HIGH",
            daily_change_pct=0.5,
            weekly_change=3.0,
            ma_signal="BULLISH",
        )
        sentiment = make_sentiment(
            label="positive",
            score=0.7,
            relevant_count=7,
            relevance_confidence=0.88,
            positive_pct=71.0,
        )

        result = self.combiner.combine_signals(
            technical=technical,
            sentiment=sentiment,
            sector="IT",
            daily_change_pct=0.5,
        )

        self.assertNotEqual(result.signal, "🟡 Hold")

    def test_aligned_hold_explains_capped_conviction(self):
        technical = make_technical(
            direction="BULLISH",
            confidence=0.6,
            score=0.15,
            consensus="MOSTLY_BULLISH",
            volume_ratio=0.8,
            volume_anomaly=False,
            volume_signal="NORMAL",
            daily_change_pct=0.5,
            weekly_change=0.0,
            ma_signal="BULLISH",
        )
        sentiment = make_sentiment(
            label="negative",
            score=0.55,
            relevant_count=6,
            relevance_confidence=0.8,
            negative_pct=55.0,
        )

        result = self.combiner.combine_signals(
            technical=technical,
            sentiment=sentiment,
            sector="Metals",
            daily_change_pct=0.5,
        )

        self.assertEqual(result.signal, "🟡 Hold")
        self.assertTrue(any("capped at Hold" in reason for reason in result.reasoning))
        self.assertFalse(any("high conviction" in reason.lower() for reason in result.reasoning))


class SectorRelevanceTests(unittest.TestCase):
    def setUp(self):
        self.engine = SentimentEngine()

    def test_river_bank_is_not_banking_news(self):
        result = self.engine.classify_sector_relevance(
            "River bank erosion worsens after heavy rain in Assam",
            "Banking",
        )
        self.assertFalse(result["is_relevant"])

    def test_cloud_deal_is_it_news(self):
        result = self.engine.classify_sector_relevance(
            "Infosys signs multi-year cloud transformation deal with global bank",
            "IT",
        )
        self.assertTrue(result["is_relevant"])
        self.assertGreaterEqual(result["confidence"], 0.75)

    def test_dict_payload_does_not_crash_relevance_filter(self):
        payload = {
            "title": "Infosys signs cloud deal",
            "description": {"text": "Large outsourcing contract with US client"},
        }
        result = self.engine.classify_sector_relevance(payload, "IT")
        self.assertTrue(result["is_relevant"])


if __name__ == "__main__":
    unittest.main()
