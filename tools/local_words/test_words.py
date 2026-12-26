"""python -m pytest tools/local_words : the scoring, on made-up sound charts (no model needed)."""
import numpy as np

from words import LIMIT, SOUNDS, WORDS, Reader

TOKENS = ["<pad>"] + sorted({t for v in SOUNDS.values() for t in v.split()})
READER = Reader({t: i for i, t in enumerate(TOKENS)})


def said(*sounds, lead=5):
    frames = [0] * lead
    for s in sounds:
        frames += [TOKENS.index(s), 0]
    p = np.full((len(frames) + 5, len(TOKENS)), -9.0)
    for t, k in enumerate(frames + [0] * 5):
        p[t, k] = -0.01
    return p


def test_right_and_wrong_paiseh():
    assert READER.judge(said("p", "aɪ", "s", "eɪ"), "paiseh")["ok"]
    wrong = READER.judge(said("p", "a", "s", "eɪ"), "paiseh")
    assert not wrong["ok"] and '"AI"' in wrong["why"] and wrong["heard"] == "p a s eɪ"
    assert not READER.judge(said("p", "aɪ", "s", "i"), "paiseh")["ok"]


def test_extra_sound_swallowed_end_and_place():
    assert not READER.judge(said("k", "i", "a", "m", "s", "u"), "kiasu")["ok"]
    assert READER.judge(said("a", "l", "a", "m", "a"), "alamak")["ok"]
    found = READER.judge(said("p", "aɪ", "s", "eɪ", lead=50), "paiseh")
    assert abs(found["start_s"] - 1.0) < .05


def test_absent_word_says_so():
    assert READER.judge(said("n", "o", "n", "o", "n"), "paiseh")["why"] == "not heard in this clip"


def test_every_word_uses_known_sounds():
    assert all(s.rstrip("?") in SOUNDS for w in WORDS.values() for s in w.split()) and LIMIT == 2.0
