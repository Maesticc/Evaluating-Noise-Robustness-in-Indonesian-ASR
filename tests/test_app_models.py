"""Guards against Whisper repetition loops in the real-time app."""

from app.models import collapse_repeats, whisper_token_budget


def test_loop_is_capped():
    looped = ", ".join(["sato"] * 80)
    assert len(collapse_repeats(looped).split()) == 6


def test_real_repetition_is_kept():
    text = "satu satu satu satu satu"
    assert collapse_repeats(text) == text


def test_phrase_loop_is_capped():
    text = "terima kasih " * 20 + "sudah menonton"
    assert collapse_repeats(text).split().count("terima") == 6
    assert collapse_repeats(text).endswith("sudah menonton")


def test_normal_sentence_unchanged():
    text = "Hari ini kita membahas mesin empat tak, yaitu hisap, kompresi, usaha, dan buang."
    assert collapse_repeats(text) == text


def test_token_budget_grows_with_audio():
    assert whisper_token_budget(8000) == 16            # 0.5 s -> minimum
    assert whisper_token_budget(16000 * 10) == 88      # 10 s
    assert whisper_token_budget(16000 * 120) == 440    # capped
