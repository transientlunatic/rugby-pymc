"""Mock-up: social media graphics (Instagram-sized SVG/PNG cards) for match
predictions and stats. See ``cards.py`` and ``render.py``."""

from rugby_ranking.social.cards import (
    MatchCardData,
    StatRow,
    prediction_card,
    stats_card,
    margin_card,
    prediction_card_landscape,
)
from rugby_ranking.social.render import svg_to_png

__all__ = ["MatchCardData", "StatRow", "prediction_card", "stats_card", "margin_card", "prediction_card_landscape", "svg_to_png"]
