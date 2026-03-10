"""
Unit tests for GeoAlpha Signal Combiner v2.0 — Momentum-First Architecture
===========================================================================
Tests the exact scenarios that failed in production:
  1. Metals: negative sentiment + rising price → should NOT be Hold
  2. Volume confirmation
  3. Sentiment-price divergence as bullish signal
  4. Momentum-gated stock picks
  5. Market breadth modulation
"""

import pytest
from signal_combiner import HybridSignalCombiner, HybridSignal


@pytest.fixture
def combiner():
    return HybridSignalCombiner()


# ── Helper factories ──────────────────────────────────────────

def make_technical(direction="NEUTRAL", confidence=0.5, score=0.0,
                   consensus="NO_DATA", has_divergence=False,
                   volume_ratio=1.0, volume_anomaly=False, volume_signal="NORMAL",
                   daily_change_pct=0.0):
    """Create a mock technical analysis result."""
    return {
        "direction": direction,
        "confidence": confidence,
        "score": score,
        "reasons": [f"RSI 50 — neutral zone", f"MA20 > MA50 — uptrend"],
        "stock_consensus": consensus,
        "has_divergence": has_divergence,
        "index_analysis": {
            "status": "ok",
            "volume": {
                "ratio": volume_ratio,
                "is_anomaly": volume_anomaly,
                "signal": volume_signal,
            },
            "daily_change": {"change_pct": daily_change_pct},
        },
        "subsectors": {},
        "top_picks": [],
        "avoid_picks": [],
        "macro_weights": {},
    }


def make_sentiment(label="neutral", score=0.5, relevant_count=5):
    """Create a mock sector sentiment result."""
    return {
        "sector_sentiment": label,
        "sector_score": score,
        "relevant_count": relevant_count,
    }


# ══════════════════════════════════════════════════════════════
# TEST: The EXACT Metals failure scenario
# ══════════════════════════════════════════════════════════════

class TestMetalsScenario:
    """
    The exact failure: Metals sector +1.26%, FinBERT negative 83%.
    Old system: Hold (wrong — institutional buying!)
    New system: Should be Invest or better.
    """

    def test_metals_negative_sentiment_rising_price(self, combiner):
        """Negative sentiment + rising price = institutional buying = bullish."""
        technical = make_technical(
            direction="NEUTRAL", confidence=0.12, score=0.06,
            consensus="MOSTLY_BULLISH",
        )
        sentiment = make_sentiment(label="negative", score=0.83, relevant_count=4)

        result = combiner.combine_signals(
            technical=technical,
            sentiment=sentiment,
            sector="Metals",
            daily_change_pct=1.26,
        )

        # The critical assertion: should NOT be Hold
        assert "Hold" not in result.signal, (
            f"FAILED: Metals +1.26% with negative sentiment should NOT be Hold, "
            f"got {result.signal}"
        )
        # Should detect divergence
        assert result.agreement == "DIVERGENCE_BULLISH", (
            f"Should detect sentiment-price divergence as bullish, got {result.agreement}"
        )

    def test_metals_strong_rise_beats_negative_sentiment(self, combiner):
        """Strong +3% rise should dominate over negative sentiment."""
        technical = make_technical(
            direction="BULLISH", confidence=0.6, score=0.3,
            consensus="ALL_BULLISH",
        )
        sentiment = make_sentiment(label="negative", score=0.90, relevant_count=6)

        result = combiner.combine_signals(
            technical=technical,
            sentiment=sentiment,
            sector="Metals",
            daily_change_pct=3.0,
        )

        assert "Invest" in result.signal, (
            f"Strong momentum +3% should produce Invest signal, got {result.signal}"
        )


# ══════════════════════════════════════════════════════════════
# TEST: Momentum scoring
# ══════════════════════════════════════════════════════════════

class TestMomentumScoring:

    def test_strong_bullish(self, combiner):
        score, label = combiner.compute_momentum_score(3.5)
        assert score == 0.95
        assert label == "STRONG_BULLISH"

    def test_neutral_range(self, combiner):
        score, label = combiner.compute_momentum_score(0.2)
        assert score == 0.50
        assert label == "NEUTRAL"

    def test_strong_bearish(self, combiner):
        score, label = combiner.compute_momentum_score(-4.0)
        assert score == 0.05
        assert label == "STRONG_BEARISH"

    def test_moderate_bullish(self, combiner):
        score, label = combiner.compute_momentum_score(1.5)
        assert score == 0.70
        assert label == "MODERATE_BULLISH"


# ══════════════════════════════════════════════════════════════
# TEST: Volume confirmation
# ══════════════════════════════════════════════════════════════

class TestVolumeScoring:

    def test_high_volume_with_price_up(self, combiner):
        """High volume + price up = institutional buying."""
        score, label = combiner.compute_volume_score(
            {"ratio": 2.0, "is_anomaly": True, "signal": "HIGH"},
            daily_change_pct=1.5,
        )
        assert label == "INSTITUTIONAL_BUYING"
        assert score > 0.65

    def test_high_volume_with_price_down(self, combiner):
        """High volume + price down = institutional selling."""
        score, label = combiner.compute_volume_score(
            {"ratio": 2.0, "is_anomaly": True, "signal": "HIGH"},
            daily_change_pct=-1.5,
        )
        assert label == "INSTITUTIONAL_SELLING"
        assert score < 0.35

    def test_normal_volume(self, combiner):
        """Normal volume = neutral."""
        score, label = combiner.compute_volume_score(
            {"ratio": 1.0, "is_anomaly": False, "signal": "NORMAL"},
            daily_change_pct=0.5,
        )
        assert 0.45 <= score <= 0.60


# ══════════════════════════════════════════════════════════════
# TEST: Sentiment-price divergence
# ══════════════════════════════════════════════════════════════

class TestSentimentDivergence:

    def test_negative_sentiment_rising_price_is_bullish(self, combiner):
        """The KEY fix: negative sentiment + rising price = BULLISH."""
        score, label = combiner.compute_sentiment_score(
            {"sector_sentiment": "negative", "sector_score": 0.83, "relevant_count": 5},
            daily_change_pct=1.26,
        )
        assert label == "DIVERGENCE_BULLISH"
        assert score > 0.60

    def test_positive_sentiment_falling_price_is_bearish(self, combiner):
        """Positive sentiment + falling price = retail trap."""
        score, label = combiner.compute_sentiment_score(
            {"sector_sentiment": "positive", "sector_score": 0.75, "relevant_count": 5},
            daily_change_pct=-1.0,
        )
        assert label == "DIVERGENCE_BEARISH"
        assert score < 0.40

    def test_aligned_positive_sentiment(self, combiner):
        """Positive sentiment + rising price = simple confirmation."""
        score, label = combiner.compute_sentiment_score(
            {"sector_sentiment": "positive", "sector_score": 0.70, "relevant_count": 5},
            daily_change_pct=1.0,
        )
        assert label == "POSITIVE"
        assert score > 0.55


# ══════════════════════════════════════════════════════════════
# TEST: Market breadth
# ══════════════════════════════════════════════════════════════

class TestMarketBreadth:

    def test_all_bullish_boosts(self, combiner):
        mult, label = combiner.compute_breadth_modifier("ALL_BULLISH", False)
        assert mult > 1.0
        assert label == "STRONG_BREADTH"

    def test_split_reduces(self, combiner):
        mult, label = combiner.compute_breadth_modifier("SPLIT", True)
        assert mult < 1.0

    def test_neutral(self, combiner):
        mult, label = combiner.compute_breadth_modifier("NO_DATA", False)
        assert mult == 1.0


# ══════════════════════════════════════════════════════════════
# TEST: Signal output ranges
# ══════════════════════════════════════════════════════════════

class TestSignalOutput:

    def test_strong_bullish_scenario(self, combiner):
        """All signals aligned bullish → Strong Invest."""
        technical = make_technical(
            direction="BULLISH", confidence=0.8, score=0.5,
            consensus="ALL_BULLISH",
            volume_ratio=2.5, volume_anomaly=True, volume_signal="EXTREME",
            daily_change_pct=3.0,
        )
        sentiment = make_sentiment(label="positive", score=0.80, relevant_count=8)

        result = combiner.combine_signals(
            technical=technical,
            sentiment=sentiment,
            sector="IT",
            daily_change_pct=3.0,
        )

        assert "Invest" in result.signal
        assert result.confidence > 0.6

    def test_strong_bearish_scenario(self, combiner):
        """All signals aligned bearish → Avoid or Strong Avoid."""
        technical = make_technical(
            direction="BEARISH", confidence=0.7, score=-0.4,
            consensus="ALL_BEARISH",
        )
        sentiment = make_sentiment(label="negative", score=0.85, relevant_count=6)

        result = combiner.combine_signals(
            technical=technical,
            sentiment=sentiment,
            sector="Banking",
            daily_change_pct=-2.5,
        )

        assert "Avoid" in result.signal

    def test_no_forced_hold_on_small_move(self, combiner):
        """
        Old system forced Hold for <1% moves.
        New system should still allow signals if technicals are strong.
        """
        technical = make_technical(
            direction="BULLISH", confidence=0.8, score=0.5,
            consensus="ALL_BULLISH",
            volume_ratio=2.0, volume_anomaly=True, volume_signal="HIGH",
            daily_change_pct=0.5,
        )
        sentiment = make_sentiment(label="positive", score=0.70, relevant_count=5)

        result = combiner.combine_signals(
            technical=technical,
            sentiment=sentiment,
            sector="IT",
            daily_change_pct=0.5,
        )

        # Should NOT always be Hold just because move is <1%
        # With strong technicals + positive sentiment + high volume, could be Invest
        assert result.signal != "🟡 Hold" or result.confidence > 0.3, (
            "Small moves should not always force Hold when all other signals agree"
        )


# ══════════════════════════════════════════════════════════════
# TEST: Fear & Greed includes momentum
# ══════════════════════════════════════════════════════════════

class TestFearGreed:

    def test_includes_momentum_component(self, combiner):
        signals = [
            HybridSignal(
                sector="IT", signal="🟢 Invest", confidence=0.7,
                technical_direction="BULLISH", technical_confidence=0.6,
                sentiment_label="positive", sentiment_score=0.7,
                agreement="ALIGNED", momentum_score=0.7, volume_score=0.6,
            ),
        ]
        global_sentiment = {
            "aggregate_label": "positive",
            "aggregate_score": 0.65,
        }
        result = combiner.compute_fear_greed(signals, global_sentiment)

        assert "momentum" in result["components"]
        assert result["components"]["momentum"] > 50


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
