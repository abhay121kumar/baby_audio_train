"""Grammar-constrained letter recognition (alphabet mode).

Whisper is open-vocabulary and unreliable on isolated letters. In alphabet mode we constrain
its output to A-Z by mapping common spoken letter-names / phonetic variants to the canonical
letter token. If nothing maps, the caller treats it as "not caught" (ask again) rather than
accepting an open-vocabulary hallucination.

Pure stdlib + core. Canonical token = lowercase single letter (Rule I15).
"""
from __future__ import annotations

from core.domain.tokens import normalize_token

# canonical letter -> spoken-form variants (already normalized: lowercase, no punctuation)
_VARIANTS: dict[str, tuple[str, ...]] = {
    "a": ("a", "ay", "aye", "eh"),
    "b": ("b", "bee", "be", "bi"),
    "c": ("c", "see", "sea", "cee"),
    "d": ("d", "dee", "de"),
    "e": ("e", "ee"),
    "f": ("f", "ef", "eff"),
    "g": ("g", "gee", "jee"),
    "h": ("h", "aitch", "aych", "haitch"),
    "i": ("i", "eye", "ai"),
    "j": ("j", "jay", "jai"),
    "k": ("k", "kay", "cay"),
    "l": ("l", "el", "ell"),
    "m": ("m", "em", "emm"),
    "n": ("n", "en", "enn"),
    "o": ("o", "oh", "owe"),
    "p": ("p", "pee", "pea"),
    "q": ("q", "cue", "queue", "kew"),
    "r": ("r", "ar", "are", "arr"),
    "s": ("s", "es", "ess"),
    "t": ("t", "tee", "tea"),
    "u": ("u", "you", "yu", "ewe"),
    "v": ("v", "vee", "ve"),
    "w": ("w", "doubleu", "doubleyou", "dub"),
    "x": ("x", "ex", "ecks", "eks"),
    "y": ("y", "why", "wy", "wye"),
    "z": ("z", "zee", "zed"),
}

_REVERSE: dict[str, str] = {variant: letter for letter, forms in _VARIANTS.items() for variant in forms}


def map_to_letter(text: str) -> str | None:
    """Map a recognized utterance to a canonical A-Z token, or None if it doesn't map.

    Only single-token utterances map (multi-word output is treated as a hallucination/phrase and
    rejected), so "thank you" -> None while "ay" -> "a" and "double u" -> "w".
    """
    words = [normalize_token(w) for w in (text or "").split()]
    words = [w for w in words if w]
    if not words:
        return None
    joined = "".join(words)
    if joined in _REVERSE:                 # handles "double u" -> "doubleu" -> w
        return _REVERSE[joined]
    if len(words) == 1:
        w = words[0]
        if w in _REVERSE:
            return _REVERSE[w]
        if len(w) == 1 and "a" <= w <= "z":
            return w
    return None
