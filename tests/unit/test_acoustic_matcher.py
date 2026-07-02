"""MFCC+DTW matcher discrimination (Rule L4). Needs numpy (venv)."""
import pytest

pytest.importorskip("numpy")
import numpy as np  # noqa: E402

from core.dto import AcousticTemplateDTO, UtteranceDTO  # noqa: E402
from core.enums import FeatureType  # noqa: E402
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402


def _chirp(f0, f1, dur=0.4, sr=16000) -> UtteranceDTO:
    t = np.arange(int(dur * sr)) / sr
    phase = 2 * np.pi * (f0 * t + (f1 - f0) / (2 * dur) * t ** 2)
    sig = (0.5 * np.sin(phase) * 32767).astype(np.int16)
    return UtteranceDTO("u", sig.tobytes(), sr, 0, int(dur * 1000), int(dur * 1000))


def _tpl(m, utt, token, tid) -> AcousticTemplateDTO:
    return AcousticTemplateDTO(tid, token, FeatureType.MFCC, 1, m.extract_features(utt), 1.0, "normal", 0)


def test_matcher_discriminates_tokens():
    m = MfccDtwMatcher()
    ta = _tpl(m, _chirp(300, 900), "a", "ta")
    tb = _tpl(m, _chirp(900, 300), "b", "tb")
    assert m.match(m.extract_features(_chirp(310, 890)), [ta, tb]).token_id == "a"
    assert m.match(m.extract_features(_chirp(880, 320)), [ta, tb]).token_id == "b"


def test_self_match_is_near_zero_distance():
    m = MfccDtwMatcher()
    ta = _tpl(m, _chirp(300, 900), "a", "ta")
    assert m.match(m.extract_features(_chirp(300, 900)), [ta]).distance < 1.0


def test_cmn_default_is_on():
    assert MfccDtwMatcher()._use_cmn is True            # CMN stays ON by default (words/sentences)


def test_cmn_toggle_changes_features():
    # off vs on must produce different feature blobs for the same clip (proves the toggle is live)
    utt = _chirp(300, 900)
    on = MfccDtwMatcher(use_cmn=True).extract_features(utt)
    off = MfccDtwMatcher(use_cmn=False).extract_features(utt)
    assert on != off


def test_cmn_off_separates_sustained_tones_better():
    # a steady (sustained) tone: CMN strips the static structure, so OFF must separate two distinct
    # sustained tones by a wider margin than ON (the vowel-mode rationale, in miniature).
    def tone(f, dur=0.4, sr=16000):
        t = np.arange(int(dur * sr)) / sr
        sig = (0.5 * np.sin(2 * np.pi * f * t) * 32767).astype(np.int16)
        return UtteranceDTO("u", sig.tobytes(), sr, 0, int(dur * 1000), int(dur * 1000))

    for use_cmn, name in ((True, "on"), (False, "off")):
        m = MfccDtwMatcher(use_cmn=use_cmn)
        ta = _tpl(m, tone(300), "a", "ta")
        tb = _tpl(m, tone(700), "b", "tb")
        q = m.extract_features(tone(300))
        d_self, d_other = m.distance(q, ta.vector_blob), m.distance(q, tb.vector_blob)
        margin = d_other - d_self
        if name == "on":
            margin_on = margin
        else:
            margin_off = margin
    assert margin_off > margin_on                       # OFF separates sustained tones more
