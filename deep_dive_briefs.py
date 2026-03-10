"""Concise sector summaries for deep-dive mode."""


def _format_headline_count(count: int) -> str:
    return f"{count} headline" if count == 1 else f"{count} headlines"


def build_deep_dive_briefs(hybrid_results: dict) -> list[dict]:
    briefs = []

    for sector, signal in hybrid_results.items():
        sentiment = signal.sentiment_details or {}
        technical = signal.technical_details or {}
        relevant_count = sentiment.get("relevant_count", 0)
        relevance_conf = sentiment.get("relevance_confidence", 0.0)
        top_pick = (technical.get("top_picks") or [{}])[0]
        risk_pick = (technical.get("avoid_picks") or [{}])[0]
        subsectors = technical.get("subsectors") or {}

        drivers = [
            f"{signal.technical_direction.lower()} technicals",
            f"{signal.sentiment_label.lower()} news",
        ]

        if signal.agreement == "DIVERGENCE_BULLISH":
            drivers.append("bullish price-news divergence")
        elif signal.agreement == "DIVERGENCE_BEARISH":
            drivers.append("bearish price-news divergence")
        elif technical.get("has_divergence"):
            drivers.append("subsector divergence")

        summary = (
            f"{signal.signal} at {signal.confidence:.0%} confidence, driven by "
            f"{', '.join(drivers[:3])}."
        )

        detail_parts = [
            f"News quality: {relevance_conf:.0%} relevance across {_format_headline_count(relevant_count)}."
        ]

        if subsectors:
            split = [
                f"{data['label']} {data['direction'].lower()}"
                for data in subsectors.values()
                if data.get("direction") != "NEUTRAL"
            ]
            if split:
                detail_parts.append("Subsectors: " + "; ".join(split[:2]) + ".")

        if top_pick.get("name"):
            detail_parts.append(f"Leader: {top_pick['name']}.")
        if risk_pick.get("name"):
            detail_parts.append(f"Risk pocket: {risk_pick['name']}.")

        briefs.append({
            "sector": sector,
            "summary": summary,
            "details": " ".join(detail_parts),
        })

    return briefs
