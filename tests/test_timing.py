"""Words timed on the transcript's own text, loops cut, sentences shared, windows cut at pauses.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from array import array

from qwen3_asr_addon import engine, timing
from qwen3_asr_addon.phrases import words_to_segments

W = engine.Word


def test_punctuation_stays_with_its_word():
    aligned = [W('And', 0.0, 0.2), W('so', 0.3, 0.5), W('Qué', 1.0, 1.2), W('tal', 1.3, 1.5)]
    words = timing.attach('And so, ¿Qué tal?', aligned, 10.0)
    assert [w['word'] for w in words] == ['And', 'so,', '¿Qué', 'tal?']
    assert (words[1]['start'], words[1]['end']) == (10.3, 10.5)


def test_accents_and_case_do_not_matter():
    words = timing.attach('ÉCOLE Straße', [W('ecole', 0.0, 0.4), W('strasse', 0.5, 0.9)])
    assert [(w['start'], w['end']) for w in words][0] == (0.0, 0.4)


def test_a_word_the_aligner_lost_gets_the_time_between_its_neighbours():
    words = timing.attach('one two three', [W('one', 0.0, 0.3), W('three', 1.0, 1.3)])
    assert words[1]['start'] == 0.3 and words[1]['end'] == 1.0


def test_chinese_follows_the_aligners_words():
    aligned = [W('我们', 0, .3), W('去', .3, .5), W('北京', .5, .9), W('吧', .9, 1.0), W('好', 1.2, 1.4)]
    words = timing.attach('我们去北京吧。好！', aligned)
    assert [w['word'] for w in words] == ['我们', '去', '北京', '吧。', '好！']
    rows = words_to_segments(words, 2.0)
    assert [r['text'] for r in rows] == ['我们去北京吧。', '好！']


def test_a_word_stretched_over_music_is_cut():
    words = timing.attach("I'm sorry", [W("I'm", 0.0, 13.0), W('sorry', 13.2, 13.8)])
    assert words[0]['end'] <= round(timing.longest("I'm"), 3)


def test_loops_are_cut_and_repeats_kept():
    assert timing.unloop('oh, oh, oh, oh, oh, oh, Are you ready?') == 'oh, oh, Are you ready?'
    assert timing.unloop('Go, go, go!') == 'Go, go, go!'
    assert timing.unloop('I love you I love you I love you I love you so') == 'I love you I love you so'


def test_interjections():
    assert timing.only_interjections('Oh.') and timing.only_interjections('Ah, oh!')
    assert not timing.only_interjections('Whoa! No!') and not timing.only_interjections('')


def test_sentences_share_their_stretch_by_length():
    rows = timing.spread('Hello there. How are you? Fine.', 2.0, 8.0)
    assert [r['text'] for r in rows] == ['Hello there.', 'How are you?', 'Fine.']
    assert rows[0]['start'] == 2.0 and rows[-1]['end'] == 8.0
    assert timing.sentences('他说：“你好。”我们走吧！') == ['他说：“你好。”', '我们走吧！']


def test_windows_cover_everything_and_end_in_pauses():
    rate = 100
    samples = array('f', [0.5]) * (65 * rate)
    spans = [(0, 900), (1400, 2500), (2700, 6500)]
    cuts = timing.windows(samples, spans, rate, 20.0, 10.0)
    assert cuts[0] == (0, 1150)                     # the pause at 9–14 s, from 10 s on
    assert cuts[0][1] == cuts[1][0] and cuts[-1][1] == len(samples)
    assert all(b - a <= 20 * rate for a, b in cuts)


def test_without_pauses_a_window_ends_where_it_is_quietest():
    rate = 100
    samples = array('f', [0.5]) * (30 * rate)
    samples[17 * rate] = 0.0
    for i in range(17 * rate - 10, 17 * rate + 10):
        samples[i] = 0.0
    cuts = timing.windows(samples, [], rate, 20.0, 10.0)
    assert abs(cuts[0][1] - 17 * rate) <= 10


def test_silence_and_speech_within():
    samples = array('f', [0.0]) * 1000
    assert timing.silent(samples, 0, 1000)
    for i in range(500, 520):
        samples[i] = 0.5
    assert not timing.silent(samples, 0, 1000)
    assert timing.speech_within([(100, 200), (600, 700)], 0, 1000) == (100, 700)
    assert timing.speech_within([], 0, 1000) == (0, 1000)
    assert timing.heard_speech([(100, 200)], 150, 300) and not timing.heard_speech([(100, 200)], 300, 400)
