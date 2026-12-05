"""manifest.json agrees with the code: identity, version, settings, models.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from qwen3_asr_addon import ADDON_ID, __version__, engine, spec
from qwen3_asr_addon import __main__ as addon

REPO = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((REPO / 'manifest.json').read_text(encoding='utf-8'))
FIELDS = {field['key']: field for field in MANIFEST['config_schema']['fields']}


def test_identity_and_version():
    assert MANIFEST['id'] == ADDON_ID
    assert MANIFEST['executable'] == f'bin/{ADDON_ID}-addon'
    assert MANIFEST['tasks'] == ['asr.transcribe', 'asr.align']
    assert MANIFEST['languages'] == list(spec.LANGUAGES)
    pyproject = (REPO / 'pyproject.toml').read_text(encoding='utf-8')
    assert re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1) == __version__
    assert MANIFEST['version'] == __version__ == addon.ADDON_VERSION
    assert re.fullmatch(r'\d\d\.\d{1,2}\.\d+', __version__)


def test_the_settings_are_the_ones_the_code_reads():
    assert set(FIELDS) == {'model', 'word_timing', 'slice_by_phrases', 'threads'}
    assert [o['value'] for o in FIELDS['model']['options']] == list(spec.RECOGNIZERS)
    assert FIELDS['model']['default'] == spec.DEFAULT_RECOGNIZER
    assert addon._options({})['model'] == spec.DEFAULT_RECOGNIZER
    assert FIELDS['word_timing']['default'] is True and FIELDS['slice_by_phrases']['default'] is True
    field = FIELDS['threads']
    assert field['type'] == 'int' and field['min'] == 0 and field['default'] == 0 and field['max'] == 256


def test_the_model_entries_match_the_spec():
    models = {m['id']: m for m in MANIFEST['models']}
    for weights in (*spec.RECOGNIZERS.values(), spec.ALIGNER):
        entry = models[weights.key]
        assert entry['repo'] == weights.repo and entry['revision'] == weights.revision
        assert entry['size_mb'] == round(weights.bytes / 1e6) and entry['bundled'] is False
    assert models['silero-vad']['bundled'] is True
    assert models['fourier']['license'] == 'CC-BY-NC-4.0'
    assert MANIFEST['compute'] == 'cpu'
    assert MANIFEST['ram_required_mb'] >= max(spec.RAM_GB.values()) * 900


def test_the_licence_files_are_committed():
    folder = REPO / 'THIRD_PARTY_LICENSES' / 'models'
    for weights in (*spec.RECOGNIZERS.values(), spec.ALIGNER):
        assert (folder / weights.licence).is_file()
    for name in ('README.md', 'Silero-VAD-MIT.txt', 'nagisa-MIT.txt'):
        assert (folder / name).is_file()


def test_the_spec_is_consistent():
    assert set(spec.FOURIER_LANGUAGES) <= set(spec.LANGUAGES)
    assert set(spec.ALIGNED_LANGUAGES) <= set(spec.LANGUAGES)
    assert len(spec.LANGUAGES) == 30
    assert spec.WINDOW_MIN_SEC < spec.WINDOW_MAX_SEC
    assert re.fullmatch(r'[0-9a-f]{64}', spec.BUNDLED_SHA256)
    for weights in (*spec.RECOGNIZERS.values(), spec.ALIGNER):
        for _name, size, sha in weights.files:
            assert size > 0 and re.fullmatch(r'[0-9a-f]{64}', sha)


def test_cpu_lists_parse():
    assert engine._cpu_list('0-3,8,10-11\n') == [0, 1, 2, 3, 8, 10, 11]


def test_haiku_has_its_package_and_patches():
    assert 'haiku' in MANIFEST['platforms'] and MANIFEST['haiku_packages'] == ['python3.14']
    patches = sorted(p.name for p in (REPO / 'tools' / 'patches' / 'haiku').glob('*.patch'))
    assert [name[:4] for name in patches] == ['0001', '0002', '0003', '0004']
