from __future__ import annotations

FACTORS = [
    "relevance",
    "difference",
    "diversity",
    "novelty",
    "quality",
    "unpopularity",
]

FACTOR_TOKENS = {
    "relevance": "<|F_REL|>",
    "difference": "<|F_DIFF|>",
    "diversity": "<|F_DIV|>",
    "novelty": "<|F_NOV|>",
    "quality": "<|F_QUAL|>",
    "unpopularity": "<|F_UNPOP|>",
}

LEVEL_NAMES = ["low", "medium-low", "medium", "medium-high", "high"]
LEVEL_VALUES = [0.1, 0.3, 0.5, 0.7, 0.9]

FACTOR_DESCRIPTIONS = {
    "relevance": (
        "Factor: relevance. Relevance measures how well the candidate matches "
        "the user's long-term and recent preferences. Useful evidence includes "
        "user-item embedding similarity and similarity to previously consumed items."
    ),
    "difference": (
        "Factor: difference. Difference measures how far the candidate is from "
        "the user's recent history. It is mainly informed by the maximum and "
        "average similarity between the candidate and historical items."
    ),
    "diversity": (
        "Factor: diversity. Diversity measures how much adding the candidate "
        "expands the semantic spread of the user's recent item list. It is a "
        "marginal list-level property rather than simple item rarity."
    ),
    "novelty": (
        "Factor: novelty. Novelty measures how new or unfamiliar the candidate "
        "is at the target time. Useful evidence includes first-observed time, "
        "item age, and whether the user has seen the item before."
    ),
    "quality": (
        "Factor: quality. Quality measures general satisfaction potential from "
        "objective rating evidence, including mean rating, rating count, "
        "rating variance, and positive-feedback ratio."
    ),
    "unpopularity": (
        "Factor: unpopularity. Unpopularity measures how rarely the candidate "
        "appears in interactions. Useful evidence includes interaction count "
        "and unique-user count before the target time."
    ),
}

SOFT_RELATION_MATRIX = [
    [1.0, 0.2, 0.1, 0.1, 0.4, 0.1],
    [0.2, 1.0, 0.3, 0.1, 0.1, 0.2],
    [0.1, 0.3, 1.0, 0.2, 0.1, 0.2],
    [0.1, 0.1, 0.2, 1.0, 0.1, 0.3],
    [0.4, 0.1, 0.1, 0.1, 1.0, 0.1],
    [0.1, 0.2, 0.2, 0.3, 0.1, 1.0],
]
