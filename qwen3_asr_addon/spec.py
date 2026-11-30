"""What this add-on runs: Qwen3-ASR, Oruk's Fourier and Qwen3 ForcedAligner, through audio.cpp.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

ENV_PREFIX = 'QWEN3_ASR'             # options arrive as QWEN3_ASR_<KEY>

# audio.cpp: its targets in CMakeLists (AUDIOCPP_MODELS). Silero VAD is always
# compiled in.
CMAKE_MODEL = 'qwen3_asr;qwen3_forced_aligner'
ASR_FAMILY = 'qwen3_asr'
ALIGN_FAMILY = 'qwen3_forced_aligner'
VAD_FAMILY = 'silero_vad'

RATE = 16000

# Silero VAD's weights travel in the archive (tools/build_native.py copies them
# from the audio.cpp tree): (folder under assets/, file).
BUNDLED_WEIGHTS = ('framework/models/silero_vad', 'silero_vad_16k.safetensors')
BUNDLED_SHA256 = 'd7fb67a5b4de0414a0178270ee81439b9e3067c883c304aa758c247d50ffd79d'


@dataclass(frozen=True)
class Weights:
    """A model's files: downloaded on first use into the host's model cache,
    from `repo` at a pinned revision, each checked by sha256."""
    key: str
    name: str                        # for messages
    repo: str
    revision: str
    dirname: str                     # its folder in the model cache
    files: tuple                     # (path in the repository, bytes, sha256)
    load: str                        # what audio.cpp loads, in that folder: a file, or '' for the folder
    licence: str                     # in THIRD_PARTY_LICENSES/models/
    session_options: tuple = ()      # (key, value) for its audio.cpp session

    @property
    def bytes(self) -> int:
        return sum(size for _name, size, _sha in self.files)


GGUF_REPO = 'audio-cpp/audio.cpp-gguf'
GGUF_REVISION = '260c7cdefe0c7508190235869deae079782dd5e4'

QWEN3_1_7B = Weights(
    key='qwen3-asr-1.7b', name='Qwen3-ASR 1.7B', repo=GGUF_REPO, revision=GGUF_REVISION,
    dirname='Qwen3-ASR-1.7B-GGUF',
    files=(('Qwen3-ASR-1.7B-GGUF/qwen3-asr-1.7b-q8_0.gguf', 2473017600,
            '3bc2462eca3a3a8f56abcd860d0943ffdc0546547dde55a9d08589607d6f3936'),),
    load='qwen3-asr-1.7b-q8_0.gguf', licence='Apache-2.0.txt')

QWEN3_0_6B = Weights(
    key='qwen3-asr-0.6b', name='Qwen3-ASR 0.6B', repo=GGUF_REPO, revision=GGUF_REVISION,
    dirname='Qwen3-ASR-0.6B-GGUF',
    files=(('Qwen3-ASR-0.6B-GGUF/qwen3-asr-0.6b-q8_0.gguf', 1151279968,
            '5c53bbb9a6b2ade85c16c290c560658ca18b78a23c323378528f1f945683fcbe'),),
    load='qwen3-asr-0.6b-q8_0.gguf', licence='Apache-2.0.txt')

# Oruk publishes no GGUF audio.cpp reads; audio.cpp loads its native
# checkpoint and keeps the text decoder in 8 bits, as the GGUFs above are.
FOURIER = Weights(
    key='fourier', name='Fourier 2B', repo='oruk/oruk-fourier-2b',
    revision='8c2a8871f1304aa2f634da4fb95e24438c4945b9', dirname='Oruk-Fourier-2B',
    files=(
        ('config.json', 2479,
         '5bc1d99c141fc866b61efca97dcbc6412a38db25ff0934c38bf7b46fa09485a2'),
        ('generation_config.json', 836102,
         'c2952d2787ee983a289d8f921b0a67c4dfb4e75c4246479f5b1e0ff3be8af236'),
        ('processor_config.json', 487,
         'bc0b230081b44e629dd5b9045b78495615c1831b4b9f4cffe97bd37e82a6156a'),
        ('tokenizer_config.json', 1446,
         '940657ec4b19a2486cd8f95d2967a7a2acbeb6064663ece8ab3833ec455530b3'),
        ('tokenizer.json', 11429377, 'bd2a97b55c8f7f9c328c73ee9b9178771037e9f566dfca8e238a063d41cbac92'),
        ('model.safetensors', 4076193080, 'e64765ffdd90c83704c0951e0d88b7f2ed84499af5c208f7ddf8d922cf08441c'),
    ),
    load='', licence='CC-BY-NC-4.0.txt',
    session_options=(('qwen3_asr.text_decoder_weight_type', 'q8_0'),))

ALIGNER = Weights(
    key='aligner', name='Qwen3 ForcedAligner', repo=GGUF_REPO, revision=GGUF_REVISION,
    dirname='Qwen3-ForcedAligner-0.6B-GGUF',
    files=(('Qwen3-ForcedAligner-0.6B-GGUF/qwen3-forced-aligner-0.6b-q8_0.gguf', 1142622368,
            'd37d7be5f34ee71a495fe7f391267f1cab88e91b7b7b257df07061eecdea936e'),),
    load='qwen3-forced-aligner-0.6b-q8_0.gguf', licence='Apache-2.0.txt')

RECOGNIZERS = {w.key: w for w in (QWEN3_1_7B, QWEN3_0_6B, FOURIER)}
DEFAULT_RECOGNIZER = QWEN3_1_7B.key

# Subtitld's language codes, and the names Qwen3-ASR and the aligner take.
LANGUAGES = {
    'zh': 'Chinese', 'en': 'English', 'yue': 'Cantonese', 'ar': 'Arabic', 'de': 'German', 'fr': 'French',
    'es': 'Spanish', 'pt': 'Portuguese', 'id': 'Indonesian', 'it': 'Italian', 'ko': 'Korean', 'ru': 'Russian',
    'th': 'Thai', 'vi': 'Vietnamese', 'ja': 'Japanese', 'tr': 'Turkish', 'hi': 'Hindi', 'ms': 'Malay',
    'nl': 'Dutch', 'sv': 'Swedish', 'da': 'Danish', 'fi': 'Finnish', 'pl': 'Polish', 'cs': 'Czech',
    'fil': 'Filipino', 'fa': 'Persian', 'el': 'Greek', 'ro': 'Romanian', 'hu': 'Hungarian', 'mk': 'Macedonian',
}
CODES = {name.lower(): code for code, name in LANGUAGES.items()}
FOURIER_LANGUAGES = ('en',)
# What the forced aligner times word by word; elsewhere a cue keeps the
# times of the stretch of speech it came from.
ALIGNED_LANGUAGES = ('zh', 'en', 'yue', 'fr', 'de', 'it', 'ja', 'ko', 'pt', 'ru', 'es')

# The recording goes through the models in windows of WINDOW_MIN_SEC to
# WINDOW_MAX_SEC, cut where Silero VAD hears a pause (timing.windows): progress,
# a cancel between two, and memory that stays the same for a two-hour film.
WINDOW_MAX_SEC = 20.0
WINDOW_MIN_SEC = 10.0
MIN_SILENCE_MS = 300
# What the recognizer may write for a window, in tokens per second of it: far
# more than anyone says, and a cap on a loop over music.
TOKENS_PER_SEC = 8
TOKENS_MIN = 32
SPEECH_PAD_MS = 100

# Memory, for the messages: the recognizer and the aligner loaded together.
RAM_GB = {QWEN3_1_7B.key: 4.5, QWEN3_0_6B.key: 3.0, FOURIER.key: 5.5}
