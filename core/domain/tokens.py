"""Canonical token normalization (Rule I15). Pure, single source of truth.

Every token (perception guess, correction target, mastery key, acoustic token_id) must pass
through `normalize_token` so identity is consistent system-wide. Presentation/casing for
speech output is a separate concern (ResponseEngine), not identity.
"""
from __future__ import annotations

import re

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize_token(raw: str) -> str:
    """Trim, lowercase, strip punctuation/whitespace → canonical token id.

    Examples: ' A. ' → 'a',  'Apple!' → 'apple',  'ba' → 'ba'.
    """
    return _NON_ALNUM.sub("", raw.strip().lower())
