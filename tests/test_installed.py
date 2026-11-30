"""The frozen binary, unpacked from its release archive the way Subtitld installs it.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

$QWEN3_ASR_TEST_BINARY names the binary; without it these tests skip. The
release workflow sets it on every platform. The self-test loads audio.cpp
from the bundle and runs Silero VAD. The tests marked `weights` transcribe
and align a real recording and have a transcription cancelled, through the
protocol, with ffmpeg on PATH, using Qwen3-ASR 0.6B (the smallest);
$QWEN3_ASR_TEST_MODELS_DIR is the model cache (as $SUBTITLD_MODELS_DIR would
be), where the models are fetched once:

    QWEN3_ASR_TEST_BINARY=... QWEN3_ASR_TEST_MODELS_DIR=~/.cache/subtitld/models pytest tests/test_installed.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen3_asr_addon import spec  # noqa: E402

ADDON_ID = 'qwen3-asr'
JFK = Path(__file__).resolve().parent / 'data' / 'jfk.wav'
BINARY = os.environ.get('QWEN3_ASR_TEST_BINARY', '')
MODELS = os.environ.get('QWEN3_ASR_TEST_MODELS_DIR', '')
pytestmark = pytest.mark.skipif(not BINARY, reason='QWEN3_ASR_TEST_BINARY is not set')
needs_models = pytest.mark.skipif(not shutil.which('ffmpeg') or not MODELS,
                                  reason='no ffmpeg, or QWEN3_ASR_TEST_MODELS_DIR is not set')
SMALL = {'model': spec.QWEN3_0_6B.key}


class Addon:
    """The binary on the protocol, with a watchdog so a hang fails instead of stalling CI."""

    def __init__(self, tmp_path: Path, timeout: float):
        env = dict(os.environ, SUBTITLD_TEMP_DIR=str(tmp_path),
                   SUBTITLD_MODELS_DIR=MODELS or str(tmp_path / 'models'))
        self.proc = subprocess.Popen([BINARY], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, env=env)
        self.timer = threading.Timer(timeout, self.proc.kill)
        self.timer.start()

    def send(self, frame: dict) -> None:
        self.proc.stdin.write((json.dumps(frame) + '\n').encode())
        self.proc.stdin.flush()

    def read(self) -> dict:
        line = self.proc.stdout.readline()
        assert line, 'the add-on closed its output (crashed or timed out)'
        return json.loads(line)

    def until_terminal(self, req_id: str, on_progress=None) -> dict:
        while True:
            frame = self.read()
            if frame.get('id') != req_id:
                continue
            if frame['type'] in ('result', 'error'):
                return frame
            if on_progress is not None:
                on_progress(frame)

    def close(self) -> int:
        try:
            self.send({'type': 'shutdown'})
        except (BrokenPipeError, OSError):
            pass
        try:
            return self.proc.wait(timeout=15)
        finally:
            self.timer.cancel()
            self.proc.kill()


def test_version():
    out = subprocess.run([BINARY, '--version'], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.startswith(f'{ADDON_ID}-addon ')


def test_self_test_loads_audiocpp():
    out = subprocess.run([BINARY, '--self-test'], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report['ok'] is True and report['runtime'].startswith('audio.cpp ')
    assert {spec.ASR_FAMILY, spec.ALIGN_FAMILY, spec.VAD_FAMILY} <= set(report['families'])
    assert report['vad_spans'] >= 0


def test_handshake_and_refusals(tmp_path):
    addon = Addon(tmp_path, timeout=120)
    try:
        hello = addon.read()
        assert hello['type'] == 'hello' and hello['addon'] == ADDON_ID
        assert [c['task'] for c in hello['capabilities']] == ['asr.transcribe', 'asr.align']
        addon.send({'type': 'ready', 'host': 'test'})
        addon.send({'id': 'a', 'type': 'asr.transcribe', 'params': {'audio_path': str(tmp_path / 'none.wav')}})
        assert addon.until_terminal('a')['code'] == 'bad_params'
        addon.send({'id': 'b', 'type': 'asr.transcribe',
                    'params': {'audio_path': str(JFK), 'language': 'de', 'options': {'model': 'fourier'}}})
        assert addon.until_terminal('b')['code'] == 'unsupported_language'
    finally:
        assert addon.close() == 0


@pytest.mark.weights
@needs_models
def test_transcribes_and_aligns(tmp_path):
    addon = Addon(tmp_path, timeout=3600)
    try:
        addon.read()
        addon.send({'id': 'a', 'type': 'asr.transcribe',
                    'params': {'audio_path': str(JFK), 'language': '', 'options': SMALL}})
        result = addon.until_terminal('a')
        assert result['type'] == 'result', result
        assert result['data']['language'] == 'en'
        text = ' '.join(s['text'] for s in result['data']['segments']).lower()
        assert 'ask not what your country can do for you' in text.replace(',', '').replace(';', '')
        first = result['data']['segments'][0]
        assert first['words'][0]['text'] == 'And' and first['start'] < 0.8
        addon.send({'id': 'b', 'type': 'asr.align',
                    'params': {'audio_path': str(JFK), 'language': 'en', 'options': SMALL,
                               'segments': [{'start': 8.0, 'end': 10.8,
                                             'text': 'Ask what you can do for your country.'}]}})
        aligned = addon.until_terminal('b')
        assert aligned['type'] == 'result', aligned
        words = aligned['data']['segments'][0]['words']
        assert [w['text'] for w in words][-1] == 'country.' and 7.6 < words[0]['start'] < 8.8
    finally:
        assert addon.close() == 0


@pytest.mark.weights
@needs_models
def test_cancel_stops_a_transcription(tmp_path):
    from conftest import make_media
    media = make_media(tmp_path / 'clip.mkv', 120.0)
    addon = Addon(tmp_path, timeout=3600)
    try:
        addon.read()
        cancelled = []

        def on_progress(frame):
            if frame.get('message') == 'Transcribing...' and not cancelled:
                cancelled.append(frame['value'])
                addon.send({'type': 'cancel', 'target': 'a'})

        addon.send({'id': 'a', 'type': 'asr.transcribe',
                    'params': {'audio_path': str(media), 'language': 'en', 'options': SMALL}})
        error = addon.until_terminal('a', on_progress)
        assert cancelled and error['type'] == 'error' and error['code'] == 'cancelled'
    finally:
        assert addon.close() == 0
