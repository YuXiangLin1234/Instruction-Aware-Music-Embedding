"""Tag-set similarity used to derive pseudo ground truth from metadata.

NOTE: an empty tag set means "unknown", not "dissimilar" (tags are weak labels), so
builders never use an aspect on items whose tags for that aspect are empty.
"""

from __future__ import annotations

from ..data.base import Item

OVERALL = "overall"  # pseudo-aspect: union of all aspects' tags (cf. the paper's "overall" condition)


def aspect_set(item: Item, aspect: str, strict_overall: bool = True) -> frozenset[str]:
    """Tags of `item` for `aspect`; empty = unknown.

    OVERALL is the union over all aspects. With strict_overall=True (used for building
    labels and judging relevance) it is "unknown" unless the item is tagged in EVERY
    aspect -- otherwise a genre-only track would look overall-dissimilar to a fully
    tagged one merely because its other tags are missing."""
    if aspect == OVERALL:
        if strict_overall and not all(item.labels.values()):
            return frozenset()
        return frozenset(f"{a}:{t}" for a, ts in item.labels.items() for t in ts)
    return frozenset(item.labels.get(aspect, ()))


def jaccard(x: frozenset, y: frozenset) -> float:
    if not x or not y:
        return 0.0
    return len(x & y) / len(x | y)
