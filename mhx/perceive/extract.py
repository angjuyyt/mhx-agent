"""Generic OCR text normalization and three-stage fuzzy keyword matching."""

from __future__ import annotations

import re
from typing import Sequence, Tuple

OCR_CANONICAL_REPLACEMENTS: Tuple[Tuple[str, str], ...] = ()


def normalize_ocr_text(
    raw: str,
    replacements: Sequence[Tuple[str, str]] = OCR_CANONICAL_REPLACEMENTS,
) -> str:
    """Strip whitespace and apply optional canonical OCR substitution pairs."""
    s = re.sub(r"\s+", "", str(raw or "").strip())
    for wrong, right in replacements:
        if wrong in s:
            s = s.replace(wrong, right)
    return s


def _char_overlap_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    common = sum(1 for ch in set(a) if ch in b)
    return common / float(max(len(set(a)), len(set(b))))


def fuzzy_match_keyword(
    text: str,
    keywords: Sequence[str],
    *,
    exclude: Sequence[str] = (),
    min_similarity: float = 0.72,
) -> bool:
    """Three-stage keyword matcher: exact -> normalized -> high-overlap fuzzy (with exclude guard)."""
    raw = str(text or "").strip()
    if not raw:
        return False
    norm = normalize_ocr_text(raw)
    for bad in exclude:
        if bad in raw or bad in norm:
            return False

    for kw in keywords:
        if not kw:
            continue
        if kw in raw or kw in norm:
            return True

    for kw in keywords:
        if len(kw) < 3 or len(norm) < 2:
            continue
        if abs(len(norm) - len(kw)) > 2:
            continue
        if _char_overlap_ratio(norm, kw) >= min_similarity:
            return True
    return False
