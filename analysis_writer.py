"""
Compact writer prompts plus deterministic report rendering/validation.
The LLM polishes structured payloads; Python owns report structure and facts.
"""

from __future__ import annotations

import re


FORBIDDEN_PATTERNS = [
    r"\bcaused by\b",
    r"\bbecause of\b",
    r"\binstitutional buying\b",
    r"\binstitutional selling\b",
]


def render_market_context(context: dict) -> str:
    return (
        f"Market context: crude {context['oil']}, gold {context['gold']}, USD/INR {context['usd_inr']}, "
        f"US10Y {context['bond_10y']}, India G-Sec {context['india_gsec']}, Nasdaq {context['nasdaq']}. "
        f"Global news sentiment: {context['global_sentiment_label']} ({context['global_sentiment_score']})."
    )


def _join_or_default(values: list[str], default: str) -> str:
    cleaned = [value for value in values if value]
    return "; ".join(cleaned) if cleaned else default


def render_sector_report(payloads: list[dict], deep_dive: bool) -> str:
    sections = []
    for payload in payloads:
        heading = f"### {payload.get('sector', 'UNKNOWN')} | Nifty: {payload.get('nifty_label', 'N/A')} | Signal: {payload.get('signal', 'NEUTRAL')}"
        
        primary = payload.get('primary_driver')
        secondary = payload.get('secondary_driver')
        driver_text = "None."
        if primary:
            driver_text = f"Primary ({primary.get('label', 'unknown')}): {primary.get('headline', '')} (score: {primary.get('score', 0.0):.2f})."
        if secondary:
            driver_text += f" Secondary ({secondary.get('label', 'unknown')}): {secondary.get('headline', '')} (score: {secondary.get('score', 0.0):.2f})."
            
        tech_state = payload.get('technical_state', {})
        tech_text = (
            f"MA trend {tech_state.get('ma_trend', 'NEUTRAL')} (spread {tech_state.get('ma_spread_pct', 0.0):+.2f}%), "
            f"volume {tech_state.get('volume_label', 'NORMAL')} ({tech_state.get('volume_ratio', 1.0):.1f}x), "
            f"weekly {tech_state.get('weekly_change', 0.0):+.2f}%, monthly {tech_state.get('monthly_change', 0.0):+.2f}%"
        )
        
        sent_state = payload.get('sentiment_state', {})
        sent_text = f"{sent_state.get('label', 'Neutral')}, agreement {sent_state.get('agreement', 'UNKNOWN')}, breadth {sent_state.get('breadth', 'UNKNOWN')}"
        
        rel_strength = payload.get('relative_strength', {})
        rel_text = f"{rel_strength.get('sector_return', 0.0):+.2f}% today vs peer average (relative strength {rel_strength.get('vs_other_sectors', 0.0):+.2f}%)."
        
        pick_lines = []
        for pick in payload.get('picks', []):
            pick_lines.append(f"{pick.get('type', '')} {pick.get('name', '')}: {pick.get('reason', '')}")
            
        move_type = payload.get('move_type', 'MIXED')
        ev_state = payload.get('evidence_state', 'SUFFICIENT_EVIDENCE')
        conf_tier = payload.get('confidence_tier', 'Low')
        
        base_lines = [
            heading,
            f"Move Type: {move_type} | Evidence State: {ev_state} | Confidence: {str(conf_tier).title()}",
            f"Drivers: {driver_text}",
            f"Causality: {payload.get('causality_note', '')}",
            f"Technicals: {tech_text}. Pressure: {tech_state.get('pressure_note', '')}",
            f"Sentiment: {sent_text}",
            f"Peers: {payload.get('peer_snapshot', '')}",
            f"Relative Strength: {rel_text}",
            f"Picks: {_join_or_default(pick_lines, 'No additional stock pick note.')}",
            f"Risk: {payload.get('risk', '')}",
        ]

        if deep_dive:
            news_lines = []
            for bucket, articles in payload.get('news_buckets', {}).items():
                if articles:
                    news_lines.append(f"{bucket}: {'; '.join(articles)}")
                    
            deep_lines = [
                "",
                f"**Macro Focus:** {_join_or_default(payload.get('macro_focus', []), 'No critical macro factor supplied.')}",
                f"**Ignore:** {_join_or_default(payload.get('macro_ignore', []), 'No explicit irrelevant factor list.')}",
                f"**Taxonomy:** {_join_or_default(payload.get('taxonomy', []), 'none')}",
                f"**Subsector Notes:** {_join_or_default(payload.get('subsector_notes', []), 'No subsector split supplied.')}",
                f"**News Buckets:** {_join_or_default(news_lines, 'No bucketed news lines available.')}",
                ""
            ]
            base_lines[2:2] = deep_lines

        sections.append("\n".join(base_lines))

    return "\n\n".join(sections)


def render_stock_report(payload: dict) -> str:
    primary = payload.get('primary_driver')
    secondary = payload.get('secondary_driver')
    driver_text = "None."
    if primary:
        driver_text = f"Primary ({primary.get('label', 'unknown')}): {primary.get('headline', '')} (score: {primary.get('score', 0.0):.2f})."
    if secondary:
        driver_text += f" Secondary ({secondary.get('label', 'unknown')}): {secondary.get('headline', '')} (score: {secondary.get('score', 0.0):.2f})."
        
    tech_state = payload.get('technical_state', {})
    tech_text = (
        f"MA trend {tech_state.get('ma_trend', 'NEUTRAL')} (spread {tech_state.get('ma_spread_pct', 0.0):+.2f}%), "
        f"volume {tech_state.get('volume_label', 'NORMAL')} ({tech_state.get('volume_ratio', 1.0):.1f}x), "
        f"weekly {tech_state.get('weekly_change', 0.0):+.2f}%, monthly {tech_state.get('monthly_change', 0.0):+.2f}%"
    )
    
    rel_strength = payload.get('relative_strength', {})
    
    return "\n".join([
        f"### {payload.get('stock_name', 'UNKNOWN')} ({payload.get('ticker', 'UNKNOWN')}) | Signal Context: {payload.get('move_type', 'MIXED')}",
        f"Evidence State: {payload.get('evidence_state', 'UNKNOWN')} | Daily Move: {payload.get('daily_change', 0.0):+.2f}%",
        f"Drivers: {driver_text}",
        f"Causality: {payload.get('causality_note', '')}",
        f"Technicals: {tech_text}. Pressure: {tech_state.get('pressure_note', '')}",
        f"Relative Strength: vs sector {rel_strength.get('vs_sector', 0.0):+.2f}%, vs Nifty {rel_strength.get('vs_nifty', 0.0):+.2f}%",
        f"Peers: {payload.get('peer_snapshot', '')}",
        f"Risk: {payload.get('risk', '')}",
    ])


def sector_writer_prompts(market_context: dict, deterministic_report: str, deep_dive: bool) -> tuple[str, str]:
    system_prompt = (
        "Rewrite the supplied deterministic Indian market report into clean analyst prose. "
        "Preserve every markdown heading exactly. Do not add sectors, claims, or data. "
        "Keep causal language probabilistic, keep volume language as buying/selling pressure, "
        "and keep insufficient-evidence caveats intact."
    )
    style = (
        "Write 5-8 sentences per sector with clear section flow."
        if deep_dive else
        "Write 3-5 concise sentences per sector."
    )
    user_prompt = (
        f"{render_market_context(market_context)}\n"
        f"{style}\n"
        "Polish the following deterministic report without changing headings or factual meaning:\n\n"
        f"{deterministic_report}"
    )
    return system_prompt, user_prompt


def stock_writer_prompts(stock_payload: dict, deterministic_report: str) -> tuple[str, str]:
    system_prompt = (
        "Rewrite the supplied deterministic stock note into clean analyst prose. "
        "Preserve the heading exactly. Do not add facts. "
        "Use likely-driver wording, not hard causation, and do not convert pressure into institutional-flow claims."
    )
    user_prompt = (
        f"Stock context: {stock_payload['stock_name']} in {stock_payload['sector']}. "
        f"Move type {stock_payload['move_type']}, evidence state {stock_payload['evidence_state']}.\n"
        "Polish the following deterministic note without changing meaning:\n\n"
        f"{deterministic_report}"
    )
    return system_prompt, user_prompt


def validate_sector_report(report: str, payloads: list[dict], deep_dive: bool) -> tuple[bool, list[str]]:
    issues = []
    for payload in payloads:
        heading = f"### {payload['sector']} |"
        if heading not in report:
            issues.append(f"missing heading: {payload['sector']}")

    for pattern in FORBIDDEN_PATTERNS:
        if re.search(pattern, report, flags=re.IGNORECASE):
            issues.append(f"forbidden wording: {pattern}")

    if deep_dive:
        for marker in ("Drivers:", "Technicals:", "Risk:"):
            if report.count(marker) < len(payloads):
                issues.append(f"missing marker count: {marker}")

    return (len(issues) == 0, issues)


def validate_stock_report(report: str, payload: dict) -> tuple[bool, list[str]]:
    issues = []
    heading = f"### {payload['stock_name']} ({payload['ticker']})"
    if heading not in report:
        issues.append("missing stock heading")

    for pattern in FORBIDDEN_PATTERNS:
        if re.search(pattern, report, flags=re.IGNORECASE):
            issues.append(f"forbidden wording: {pattern}")

    for marker in ("Drivers:", "Technicals:", "Risk:"):
        if marker not in report:
            issues.append(f"missing marker: {marker}")

    return (len(issues) == 0, issues)
