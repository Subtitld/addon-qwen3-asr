# The models

One model is in this archive; the others are downloaded the first time they
are needed, each from Hugging Face at the revision `qwen3_asr_addon/spec.py`
pins, and checked against its sha256. You choose the recognizer in Configure;
only that one is downloaded.

| Model | Licence | Where it comes from | When it downloads |
|-------|---------|---------------------|-------------------|
| Silero VAD v6.2 (`silero_vad_16k.safetensors`, 1.2 MB): finds the pauses between which the sound is cut | MIT, by the Silero Team ([Silero-VAD-MIT.txt](Silero-VAD-MIT.txt)) | [snakers4/silero-vad](https://github.com/snakers4/silero-vad), as audio.cpp prepares and ships it | In this archive |
| Qwen3-ASR 1.7B (`Qwen3-ASR-1.7B-GGUF/qwen3-asr-1.7b-q8_0.gguf`, 2.47 GB): writes what is said, in 30 languages | Apache-2.0, by the Qwen team, Alibaba Cloud ([Apache-2.0.txt](Apache-2.0.txt)) | [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), converted to GGUF (8-bit) by the audio.cpp project in [audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf) | The first transcription with it (the default) |
| Qwen3-ASR 0.6B (`Qwen3-ASR-0.6B-GGUF/qwen3-asr-0.6b-q8_0.gguf`, 1.15 GB): the same, smaller and faster | Apache-2.0 ([Apache-2.0.txt](Apache-2.0.txt)) | [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B), as above | The first transcription with it |
| Fourier 2B (`Oruk-Fourier-2B/`, the checkpoint and its tokenizer and configuration, 4.09 GB): writes what is said, in English | CC BY-NC 4.0, by Oruk ([CC-BY-NC-4.0.txt](CC-BY-NC-4.0.txt)): for noncommercial use; hosted or API serving needs Oruk's permission | [oruk/oruk-fourier-2b](https://huggingface.co/oruk/oruk-fourier-2b), Oruk's own release, a fine-tune of Qwen3-ASR 1.7B | The first transcription with it |
| Qwen3 ForcedAligner 0.6B (`Qwen3-ForcedAligner-0.6B-GGUF/qwen3-forced-aligner-0.6b-q8_0.gguf`, 1.14 GB): times each word | Apache-2.0 ([Apache-2.0.txt](Apache-2.0.txt)) | [Qwen/Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B), converted to GGUF by the audio.cpp project, as above | The first transcription with word timing on, or the first alignment |

The ForcedAligner GGUF also carries the word segmenter it uses for Japanese,
from [nagisa](https://github.com/taishi-i/nagisa) (MIT, by Taishi Ikeda,
[nagisa-MIT.txt](nagisa-MIT.txt)), and the Korean dictionary Qwen's
aligner ships with.

Fourier 2B: Copyright Oruk, licensed under the Creative Commons
Attribution-NonCommercial 4.0 International licence. Subtitld runs it on your
computer only and changes nothing in it; audio.cpp keeps its text decoder in
8 bits in memory while it runs.
