"""asr.transcribe and asr.align through the request handlers and the frame loop, with stand-in models.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import io
import json

from conftest import JFK, make_media, needs_ffmpeg
from qwen3_asr_addon import __main__ as addon
from qwen3_asr_addon import ADDON_ID, engine, spec


def _terminal(frames):
    final = [f for f in frames if f['type'] in ('result', 'error')]
    assert len(final) == 1, frames
    return final[0]


def test_missing_audio_is_refused(run, tmp_path):
    assert _terminal(run('asr.transcribe', {}))['code'] == 'bad_params'
    assert _terminal(run('asr.transcribe', {'audio_path': str(tmp_path / 'nope.wav')}))['code'] == 'bad_params'


def test_languages_it_does_not_know_are_refused(run):
    final = _terminal(run('asr.transcribe', {'audio_path': str(JFK), 'language': 'cy'}))
    assert final['code'] == 'unsupported_language'


def test_fourier_is_english_only(run, fake):
    final = _terminal(run('asr.transcribe', {'audio_path': str(JFK), 'language': 'pt-BR',
                                             'options': {'model': 'fourier'}}))
    assert final['code'] == 'unsupported_language' and 'English' in final['message']
    assert fake.loads == []


@needs_ffmpeg
def test_transcribes_with_timed_words(run, fake):
    frames = run('asr.transcribe', {'audio_path': str(JFK), 'language': 'en-US', 'options': {}})
    final = _terminal(frames)
    assert final['type'] == 'result', final
    data = final['data']
    assert data['language'] == 'en' and data['model'] == spec.DEFAULT_RECOGNIZER
    assert abs(data['duration_sec'] - 11.0) < 0.05
    segments = data['segments']
    assert [s['text'] for s in segments][:2] == ['Hello there.', 'How are you?']
    for segment in segments:
        assert segment['words'] and segment['words'][0]['start'] == segment['start']
        assert segment['words'][-1]['end'] == segment['end']
    assert [s['start'] for s in segments] == sorted(s['start'] for s in segments)
    partials = [f['data']['segment'] for f in frames if f['type'] == 'partial']
    assert partials == segments
    values = [f['value'] for f in frames if f['type'] == 'progress']
    assert values == sorted(values) and values[-1] == 1.0
    assert fake.loads == ['Qwen3-ASR 1.7B', 'Qwen3 ForcedAligner', 'Silero VAD']
    assert set(fake.aligned) == {'English'}


@needs_ffmpeg
def test_languages_the_aligner_does_not_know_are_timed_by_sentence(run, fake):
    fake.text = 'Hallo daar. Hoe gaat het?'
    final = _terminal(run('asr.transcribe', {'audio_path': str(JFK), 'language': 'nl'}))
    segments = final['data']['segments']
    assert [s['text'] for s in segments][:2] == ['Hallo daar.', 'Hoe gaat het?']
    assert 'words' not in segments[0] and fake.aligned == []
    assert 'Qwen3 ForcedAligner' not in fake.loads


@needs_ffmpeg
def test_word_timing_off_skips_the_aligner(run, fake):
    final = _terminal(run('asr.transcribe', {'audio_path': str(JFK), 'language': 'en',
                                             'options': {'word_timing': False}}))
    assert final['type'] == 'result' and fake.aligned == []
    assert 'Qwen3 ForcedAligner' not in fake.loads


@needs_ffmpeg
def test_the_language_heard_is_reported(run, fake):
    fake.language = 'Portuguese'
    fake.text = 'Olá, tudo bem?'
    final = _terminal(run('asr.transcribe', {'audio_path': str(JFK), 'language': 'auto'}))
    assert final['data']['language'] == 'pt' and fake.aligned[0] == 'Portuguese'


@needs_ffmpeg
def test_a_loop_over_music_is_cut(run, fake):
    fake.text = 'oh, ' * 40 + 'Are you ready?'
    segments = _terminal(run('asr.transcribe', {'audio_path': str(JFK), 'language': 'en'}))['data']['segments']
    assert all(s['text'].count('oh') <= 2 for s in segments)


@needs_ffmpeg
def test_a_long_recording_goes_through_in_windows(run, fake, tmp_path):
    media = make_media(tmp_path / 'clip.mkv', 45.0)
    final = _terminal(run('asr.transcribe', {'audio_path': str(media), 'language': 'en'}))
    assert final['type'] == 'result'
    assert len(fake.windows) == 3
    assert max(fake.windows) <= spec.WINDOW_MAX_SEC * spec.RATE
    assert abs(sum(fake.windows) - 45.0 * spec.RATE) < spec.RATE * 0.1


@needs_ffmpeg
def test_the_recognizer_is_swapped_not_doubled(run, fake):
    for model in ('qwen3-asr-0.6b', 'qwen3-asr-0.6b', 'qwen3-asr-1.7b'):
        assert _terminal(run('asr.transcribe', {'audio_path': str(JFK), 'language': 'en',
                                                'options': {'model': model}}))['type'] == 'result'
    assert fake.loads.count('Qwen3-ASR 0.6B') == 1 and fake.loads.count('Qwen3 ForcedAligner') == 1
    assert fake.closed == ['Qwen3-ASR 0.6B']


@needs_ffmpeg
def test_a_cancel_between_windows(run, fake, tmp_path):
    media = make_media(tmp_path / 'clip.mkv', 45.0)
    state = addon._Request('req-1')
    fake.on_window = lambda count: state.cancel.set() if count == 1 else None
    final = _terminal(run('asr.transcribe', {'audio_path': str(media), 'language': 'en'}, state))
    assert final['code'] == 'cancelled' and len(fake.windows) == 1


@needs_ffmpeg
def test_a_failing_model_is_one_error(run, fake, monkeypatch):
    def broken(*args):
        raise engine.EngineError('boom')
    monkeypatch.setattr(engine, 'transcribe', broken)
    final = _terminal(run('asr.transcribe', {'audio_path': str(JFK), 'language': 'en'}))
    assert final['code'] == 'internal' and 'boom' in final['message']


@needs_ffmpeg
def test_a_download_failure_is_retryable(run, fake, monkeypatch):
    monkeypatch.setattr(engine, 'weights_present', lambda weights: False)
    monkeypatch.setattr(engine, 'missing_bytes', lambda weights: weights.bytes)

    def offline(weights, progress, cancel):
        raise engine.DownloadError('no network')
    monkeypatch.setattr(engine, 'ensure_weights', offline)
    final = _terminal(run('asr.transcribe', {'audio_path': str(JFK), 'language': 'en'}))
    assert final['code'] == 'network_unavailable' and final['retryable'] is True


@needs_ffmpeg
def test_aligns_subtitles_already_written(run, fake):
    segments = [{'start': 0.3, 'end': 2.4, 'text': 'And so, my fellow Americans:'},
                {'start': 8.0, 'end': 10.8, 'text': 'ask what you can do for your country.'}]
    final = _terminal(run('asr.align', {'audio_path': str(JFK), 'language': 'en', 'segments': segments}))
    out = final['data']['segments']
    assert [s['text'] for s in out] == [s['text'] for s in segments]
    assert [w['text'] for w in out[0]['words']] == ['And', 'so,', 'my', 'fellow', 'Americans:']
    assert out[1]['words'][0]['start'] >= 8.0 - addon.ALIGN_PAD_SEC
    assert fake.loads == ['Qwen3 ForcedAligner'] and fake.windows == []


def test_align_refuses_what_the_aligner_does_not_know(run):
    final = _terminal(run('asr.align', {'audio_path': str(JFK), 'language': 'nl',
                                        'segments': [{'start': 0, 'end': 1, 'text': 'Hallo'}]}))
    assert final['code'] == 'unsupported_language'
    final = _terminal(run('asr.align', {'audio_path': str(JFK), 'segments': 'x'}))
    assert final['code'] == 'bad_params'


def test_options_come_from_the_request_or_the_environment(monkeypatch):
    for key in ('THREADS', 'MODEL', 'WORD_TIMING'):
        monkeypatch.delenv(f'{spec.ENV_PREFIX}_{key}', raising=False)
    assert addon._threads({}) == 0
    assert addon._threads({'threads': '6'}) == 6
    assert addon._threads({'threads': 1000}) == 256
    assert addon._threads({'threads': 'many'}) == 0
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_THREADS', '5')
    assert addon._threads({}) == 5
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_MODEL', 'fourier')
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_WORD_TIMING', 'false')
    options = addon._options({})
    assert options['model'] == 'fourier' and options['word_timing'] is False
    assert addon._options({'model': 'nonsense'})['model'] == spec.DEFAULT_RECOGNIZER


def test_language_codes():
    assert addon._language_code('pt-BR') == 'pt'
    assert addon._language_code('auto') == addon._language_code('') == ''
    assert addon._language_code('tl') == 'fil'
    assert addon._guess_language('すべての人間') == 'ja'
    assert addon._guess_language('我们') == 'zh'
    assert addon._guess_language('Hello') == 'en'


def test_the_frame_loop_answers_every_request(monkeypatch):
    frames: list[dict] = []
    monkeypatch.setattr(addon, '_emit', frames.append)
    started = []
    monkeypatch.setattr(addon, '_spawn', lambda req_id, target, params: started.append((req_id, target, params)))
    lines = [{'type': 'ready', 'host': 'test'},
             {'id': 'a', 'type': 'asr.transcribe', 'params': {'audio_path': 'x'}},
             {'id': 'b', 'type': 'asr.align', 'params': {'audio_path': 'y'}},
             {'id': 'c', 'type': 'asr.transcribe', 'params': []},
             {'id': 'd', 'type': 'tts.synthesize', 'params': {}},
             {'type': 'cancel', 'target': 'zzz'},
             {'type': 'shutdown'}]
    stream = io.BytesIO(b'not json\n' + b''.join(json.dumps(line).encode() + b'\n' for line in lines))
    monkeypatch.setattr(addon, '_PROTO_IN', stream)
    assert addon._main_loop() == 0
    assert started == [('a', addon._handle_transcribe, {'audio_path': 'x'}),
                       ('b', addon._handle_align, {'audio_path': 'y'})]
    assert [(f['id'], f['code']) for f in frames] == [('c', 'bad_params'), ('d', 'bad_params')]


def test_hello_names_the_tasks(monkeypatch):
    frames: list[dict] = []
    monkeypatch.setattr(addon, '_emit', frames.append)
    addon._send_hello()
    hello = frames[0]
    assert hello['addon'] == ADDON_ID and hello['version'] == addon.ADDON_VERSION
    assert [c['task'] for c in hello['capabilities']] == ['asr.transcribe', 'asr.align']
    assert hello['capabilities'][0]['languages'] == list(spec.LANGUAGES)
