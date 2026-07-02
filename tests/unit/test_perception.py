"""PerceptionEngine fusion + classification + flags (LLD §8.3, Rule 58)."""
from core.dto import MatchResultDTO, STTResultDTO, UtteranceDTO
from core.enums import FeatureType, SignalType
from infrastructure.clock import FakeClock
from modules.perception import PerceptionEngine


class FakeSTT:
    def __init__(self, text, conf):
        self.text, self.conf = text, conf

    def transcribe(self, utterance):
        return STTResultDTO(self.text, self.conf, 0, 5)


class FakeMatcher:
    def __init__(self, token, conf):
        self.token, self.conf = token, conf

    def extract_features(self, utterance):
        return b"feat"

    def match(self, features, templates):
        return MatchResultDTO(self.token, 0.1, self.conf, "tpl1", FeatureType.MFCC, 1)


def _utt(duration_ms=500) -> UtteranceDTO:
    return UtteranceDTO("u1", b"\x00\x00", 16000, 0, duration_ms, duration_ms)


def test_valid_speech_with_acoustic_match():
    pe = PerceptionEngine(stt=FakeSTT("A", 0.8), matcher=FakeMatcher("a", 0.9), clock=FakeClock(0))
    dto = pe.process(_utt(), templates=[object()])     # truthy templates → matcher runs
    assert dto.signal_type is SignalType.VALID_SPEECH   # fusion 0.4*0.8 + 0.6*0.9 = 0.86
    assert dto.token_guess == "a"
    assert dto.acoustic_match is not None


def test_noise_below_threshold():
    pe = PerceptionEngine(stt=FakeSTT("x", 0.1), clock=FakeClock(0))
    assert pe.process(_utt()).signal_type is SignalType.NOISE


def test_short_clear_speech_is_valid_without_matcher():
    # REGRESSION: a clear single letter (no acoustic matcher wired) must reach VALID, not get
    # stuck at AMBIGUOUS. This is the bug that made the live app only ever say "Again?".
    pe = PerceptionEngine(stt=FakeSTT("a", 0.7), clock=FakeClock(0))
    dto = pe.process(_utt())
    assert dto.signal_type is SignalType.VALID_SPEECH
    assert dto.token_guess == "a"


def test_ambiguous_band():
    pe = PerceptionEngine(stt=FakeSTT("a", 0.5), clock=FakeClock(0))   # STT-only 0.5 → boundary
    assert pe.process(_utt()).signal_type is SignalType.AMBIGUOUS_SPEECH


def test_correction_cue_flag():
    pe = PerceptionEngine(stt=FakeSTT("no", 0.8), clock=FakeClock(0))
    assert pe.process(_utt()).is_correction_cue is True


def test_new_lesson_intent_flag():
    pe = PerceptionEngine(stt=FakeSTT("now say B", 0.8), clock=FakeClock(0))
    dto = pe.process(_utt(duration_ms=1000))
    assert dto.is_new_lesson_intent is True
    assert dto.token_guess is None                      # multi-word, no acoustic match


def test_single_word_token_guess_normalized():
    pe = PerceptionEngine(stt=FakeSTT("A.", 0.9), clock=FakeClock(0))
    assert pe.process(_utt()).token_guess == "a"


# ── alphabet mode (grammar-constrained) ──────────────────────────────────────
def test_alphabet_mode_maps_letter_even_at_low_conf():
    pe = PerceptionEngine(stt=FakeSTT("ay", 0.3), clock=FakeClock(0), alphabet_mode=True)
    dto = pe.process(_utt())
    assert dto.signal_type is SignalType.VALID_SPEECH     # accepted by grammar
    assert dto.token_guess == "a"


def test_alphabet_mode_rejects_hallucinated_phrase():
    pe = PerceptionEngine(stt=FakeSTT("thank you", 0.3), clock=FakeClock(0), alphabet_mode=True)
    dto = pe.process(_utt(duration_ms=1000))
    assert dto.signal_type is SignalType.AMBIGUOUS_SPEECH  # not a letter -> ask again
    assert dto.token_guess is None


def test_alphabet_mode_lets_correction_cue_through():
    pe = PerceptionEngine(stt=FakeSTT("no a", 0.8), clock=FakeClock(0), alphabet_mode=True)
    dto = pe.process(_utt(duration_ms=1000))
    assert dto.signal_type is SignalType.VALID_SPEECH      # cue → routes to correction
    assert dto.is_correction_cue is True


# ── alphabet mode driven by the shared acoustic PRODUCER (live Nexa, Rule 8) ──────
class FakeProducerMatcher:
    """extract_features + distance only — drives core.domain.recognition.recognize()."""

    def __init__(self, dist_by_blob):
        self._d = dist_by_blob

    def extract_features(self, utterance):
        return b"Q"

    def distance(self, query, b):
        return self._d[b]


def test_alphabet_acoustic_producer_accepts_nearest_letter():
    enrolled = {"a": [b"a1"], "m": [b"m1"], "o": [b"o1"]}
    matcher = FakeProducerMatcher({b"a1": 12.0, b"m1": 22.0, b"o1": 16.0})
    pe = PerceptionEngine(stt=FakeSTT("zzz", 0.1), matcher=matcher, enrolled=enrolled,
                          clock=FakeClock(0), alphabet_mode=True)   # STT is garbage on purpose
    dto = pe.process(_utt())
    assert dto.signal_type is SignalType.VALID_SPEECH      # acoustic accept overrides bad STT
    assert dto.token_guess == "a"                          # nearest template wins
    assert dto.match_ranking[0] == ("a", 12.0)            # ranking carried for the log


def test_alphabet_acoustic_producer_rejects_when_all_far():
    enrolled = {"a": [b"a1"], "m": [b"m1"]}
    matcher = FakeProducerMatcher({b"a1": 56.0, b"m1": 62.0})   # both > reject distance
    pe = PerceptionEngine(stt=FakeSTT("zzz", 0.1), matcher=matcher, enrolled=enrolled,
                          clock=FakeClock(0), alphabet_mode=True)
    dto = pe.process(_utt())
    assert dto.signal_type is SignalType.AMBIGUOUS_SPEECH   # too far → "say again", don't guess
    assert dto.token_guess is None


def test_alphabet_acoustic_producer_cue_still_routes_even_if_rejected():
    enrolled = {"a": [b"a1"]}
    matcher = FakeProducerMatcher({b"a1": 99.0})            # acoustic rejects
    pe = PerceptionEngine(stt=FakeSTT("no a", 0.8), matcher=matcher, enrolled=enrolled,
                          clock=FakeClock(0), alphabet_mode=True)
    dto = pe.process(_utt(duration_ms=1000))
    assert dto.is_correction_cue is True
    assert dto.signal_type is SignalType.VALID_SPEECH       # cue forces VALID so correction routes
