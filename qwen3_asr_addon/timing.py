"""Put the aligner's times on the transcript's own words.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Qwen3 ForcedAligner times the words of a transcript with its punctuation
taken out, and splits Chinese and Japanese into words of its own. Subtitles
keep the text as Qwen3-ASR wrote it: here each word of that text, with the
punctuation around it, gets the times of the aligned words its letters are
in. Where the two cannot be matched, a word takes the times of its
neighbours.

Without the aligner (languages it does not know, or word timing turned off),
`spread` shares a stretch of speech among its sentences by their length.
"""

from __future__ import annotations

import unicodedata

from .phrases import PHRASE_TERMINATORS, TRAILING_CLOSERS, _unspaced


def _key(char: str) -> str:
    """A character as the aligner sees it: letters and digits, case- and accent-folded."""
    if not char.isalnum():
        return ''
    folded = unicodedata.normalize('NFKD', char.casefold())
    return ''.join(c for c in folded if not unicodedata.combining(c))


def words_of(text: str) -> list[str]:
    """The text's words: split at spaces, and each character of a script
    written without spaces on its own, punctuation kept on the word before
    it (or, at the start, the word after)."""
    words: list[str] = []
    current = ''
    for char in text:
        if char.isspace():
            if current:
                words.append(current)
            current = ''
        elif _unspaced(char) and char.isalnum():
            if current and any(c.isalnum() for c in current):
                words.append(current)
                current = ''
            current += char
        elif current and _unspaced(current[-1]) and current[-1].isalnum() and char.isalnum():
            words.append(current)
            current = char
        else:
            current += char
    if current:
        words.append(current)
    # Leading punctuation alone ("¿", "«") joins the word after it.
    merged: list[str] = []
    pending = ''
    for word in words:
        if not any(c.isalnum() for c in word):
            if merged and not pending and word[0] not in '¿¡«„“‘(\'"[':
                merged[-1] += word
            else:
                pending += word
            continue
        merged.append(pending + word)
        pending = ''
    if pending:
        if merged:
            merged[-1] += pending
        else:
            merged.append(pending)
    return merged


def attach(text: str, aligned: list, offset: float = 0.0) -> list[dict]:
    """[{word, start, end}] for the words of `text`, timed by `aligned`
    (items with .text, .start, .end, in seconds from `offset`)."""
    # Every letter of the aligned words, with the index of its word.
    stream: list[tuple[str, int]] = []
    for index, word in enumerate(aligned):
        for char in word.text:
            for key in _key(char):
                stream.append((key, index))
    tokens = words_of(text)
    spans: list[tuple[int, int] | None] = []
    cursor = 0
    for token in tokens:
        keys = [key for char in token for key in _key(char)]
        hit: list[int] = []
        at = cursor
        for key in keys:
            # Look a little ahead for the letter, so one the aligner
            # dropped or spelt otherwise does not stop the walk.
            for look in range(at, min(at + 8, len(stream))):
                if stream[look][0] == key:
                    hit.append(stream[look][1])
                    at = look + 1
                    break
        # A word whose letters are mostly not there was left out by the
        # aligner: it takes the times around it, and the walk stays put.
        if keys and len(hit) * 2 >= len(keys):
            spans.append((min(hit), max(hit)))
            cursor = at
        else:
            spans.append(None)
    # Characters of a script without spaces that the aligner took as one
    # word are one word here too.
    merged_tokens: list[str] = []
    merged_spans: list[tuple[int, int] | None] = []
    for token, span in zip(tokens, spans):
        if (merged_tokens and span is not None and span == merged_spans[-1]
                and _unspaced(token[0]) and merged_tokens[-1][-1].isalnum() and _unspaced(merged_tokens[-1][-1])):
            merged_tokens[-1] += token
            continue
        merged_tokens.append(token)
        merged_spans.append(span)
    tokens, spans = merged_tokens, merged_spans
    out: list[dict] = []
    for token, span in zip(tokens, spans):
        if span is None:
            out.append({'word': token, 'start': None, 'end': None})
        else:
            out.append({'word': token, 'start': round(offset + aligned[span[0]].start, 3),
                        'end': round(offset + aligned[span[1]].end, 3)})
    _fill(out, offset, offset + (aligned[-1].end if aligned else 0.0))
    return out


def longest(word: str) -> float:
    """How long a word can take to say: over music the aligner sometimes
    stretches one across seconds of it."""
    return 1.0 + 0.12 * len(word)


def _fill(words: list[dict], start: float, end: float) -> None:
    """Give a word with no times those between its neighbours, keep times in
    order, and cut a word that lasts longer than it can take to say."""
    previous_end = start
    for index, word in enumerate(words):
        if word['start'] is None:
            following = next((w['start'] for w in words[index + 1:] if w['start'] is not None), end)
            word['start'] = round(previous_end, 3)
            word['end'] = round(max(previous_end, following), 3)
        word['start'] = round(max(word['start'], previous_end if index else word['start']), 3)
        word['end'] = round(min(max(word['end'], word['start']), word['start'] + longest(word['word'])), 3)
        previous_end = word['end']


def sentences(text: str) -> list[str]:
    """`text` cut after sentence-final punctuation."""
    out: list[str] = []
    current = ''
    index = 0
    while index < len(text):
        char = text[index]
        current += char
        index += 1
        if char in PHRASE_TERMINATORS:
            while index < len(text) and text[index] in TRAILING_CLOSERS:
                current += text[index]
                index += 1
            if index == len(text) or text[index].isspace() or _unspaced(char) or char in '。！？':
                if current.strip():
                    out.append(current.strip())
                current = ''
    if current.strip():
        out.append(current.strip())
    return out


def spread(text: str, start: float, end: float) -> list[dict]:
    """Rows {start, end, text}: the sentences of `text`, sharing start..end by length."""
    parts = sentences(text)
    total = sum(len(p) for p in parts) or 1
    rows = []
    at = start
    for part in parts:
        length = (end - start) * len(part) / total
        rows.append({'start': round(at, 3), 'end': round(at + length, 3), 'text': part})
        at += length
    return rows



def _quietest(samples, start: int, end: int, rate: int) -> int:
    """The middle of the quietest tenth of a second in samples[start:end]."""
    frame = rate // 10
    best, best_at = None, (start + end) // 2
    view = memoryview(samples)
    for at in range(start, max(start + 1, end - frame), frame):
        chunk = view[at:at + frame]
        energy = sum(x * x for x in chunk[::4])
        if best is None or energy < best:
            best, best_at = energy, at + frame // 2
    return best_at


def windows(samples, spans: list[tuple[int, int]], rate: int, max_sec: float,
            min_sec: float) -> list[tuple[int, int]]:
    """The whole recording, cut into windows of at most `max_sec`.

    Silero VAD misses speech under music and effects, so it does not decide
    what is transcribed: every window goes to the recognizer, which hears
    what it hears. VAD's pauses (`spans` are its stretches of speech) only
    decide where a window ends, as late as one falls between `min_sec` and
    `max_sec`; where it found none, the quietest moment there.
    """
    total = len(samples)
    gaps = [(a_end, b_start) for (_a, a_end), (b_start, _b) in zip(spans, spans[1:])]
    if spans:
        gaps = [(0, spans[0][0])] + gaps + [(spans[-1][1], total)]
    else:
        gaps = []
    out: list[tuple[int, int]] = []
    start = 0
    longest, shortest = int(max_sec * rate), int(min_sec * rate)
    while start < total:
        if total - start <= longest:
            out.append((start, total))
            break
        low, high = start + shortest, start + longest
        inside = [(max(a, low), min(b, high)) for a, b in gaps if b > low and a < high]
        if inside:
            # The latest pause: cut in its middle, or as near as the range allows.
            a, b = max((g for g in gaps if g[1] > low and g[0] < high), key=lambda g: g[1])
            cut = min(max((a + b) // 2, low), high)
        else:
            cut = _quietest(samples, low + (high - low) // 2, high, rate)
        out.append((start, cut))
        start = cut
    return out


def silent(samples, start: int, end: int, floor: float = 1e-3) -> bool:
    """True when samples[start:end] is all but digital silence (under -60 dBFS)."""
    view = memoryview(samples)[start:end:8]
    return not any(abs(x) > floor for x in view)


def heard_speech(spans: list[tuple[int, int]], start: int, end: int) -> bool:
    """True when VAD heard any speech between start and end."""
    return any(b > start and a < end for a, b in spans)


def speech_within(spans: list[tuple[int, int]], start: int, end: int) -> tuple[int, int]:
    """The part of start..end where VAD heard speech, or all of it where it heard none."""
    inside = [(max(a, start), min(b, end)) for a, b in spans if b > start and a < end]
    if not inside:
        return start, end
    return inside[0][0], inside[-1][1]


# What a recognizer writes over music and effects when nobody speaks.
INTERJECTIONS = frozenset(('oh', 'ah', 'uh', 'um', 'hmm', 'mm', 'huh', 'ha', 'whoa', 'wow', 'eh', 'ooh', 'aah'))


def _plain(word: str) -> str:
    return ''.join(c for c in word.casefold() if c.isalnum())


def unloop(text: str, keep: int = 2, longer_than: int = 3) -> str:
    """`text` with any run of a word or phrase (up to four words) said more
    than `longer_than` times in a row cut to `keep`: over music a recognizer
    can write "oh, oh, oh, ..." until it runs out of tokens."""
    words = text.split()
    if len(words) <= longer_than:
        return text
    plain = [_plain(w) for w in words]
    for size in range(1, 5):
        out: list[int] = []      # indices of the words kept
        index = 0
        while index < len(words):
            unit = plain[index:index + size]
            repeats = 1
            while plain[index + repeats * size:index + (repeats + 1) * size] == unit and any(unit):
                repeats += 1
            if repeats > longer_than:
                out.extend(range(index, index + keep * size))
                index += repeats * size
            else:
                out.append(index)
                index += 1
        if len(out) < len(words):
            words = [words[i] for i in out]
            plain = [plain[i] for i in out]
    return ' '.join(words)


def only_interjections(text: str) -> bool:
    """True when `text` is nothing but a few exclamations ("Oh.", "Ah, oh!")."""
    words = [_plain(w) for w in text.split()]
    words = [w for w in words if w]
    return bool(words) and len(words) <= 3 and all(w in INTERJECTIONS for w in words)
