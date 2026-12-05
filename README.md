# Qwen3-ASR & Fourier add-on for Subtitld

Subtitles from speech for [Subtitld](https://subtitld.org), offline, on the
CPU, with no PyTorch:

- [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (Apache-2.0) writes
  what is said in 30 languages, 1.7B or 0.6B, and tells the language itself
  when none is given;
- [Fourier 2B](https://huggingface.co/oruk/oruk-fourier-2b), Oruk's English
  fine-tune of Qwen3-ASR 1.7B, can take its place for English, for
  noncommercial use (CC BY-NC 4.0);
- [Qwen3 ForcedAligner](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B)
  (Apache-2.0) times each word in 11 of those languages, so subtitles start
  and end with the speech, and Subtitld can time a subtitle word by word.

It serves two tasks: `asr.transcribe` (a recording to subtitles) and
`asr.align` (the words of subtitles already written, timed against the
sound: "Align to the audio" in Subtitld's timing menu, from Subtitld 26.12).
Linux, macOS (Apple Silicon), Windows and Haiku.

## Languages

Qwen3-ASR: Arabic, Cantonese, Chinese, Czech, Danish, Dutch, English,
Filipino, Finnish, French, German, Greek, Hindi, Hungarian, Indonesian,
Italian, Japanese, Korean, Macedonian, Malay, Persian, Polish, Portuguese,
Romanian, Russian, Spanish, Swedish, Thai, Turkish and Vietnamese.

Word timing: Cantonese, Chinese, English, French, German, Italian, Japanese,
Korean, Portuguese, Russian and Spanish. In the others a subtitle is one
sentence, and the sentences of a stretch of speech share its time by length.

Fourier: English.

## What it needs

- **Disk:** each model downloads from Hugging Face the first time it is
  needed, at a pinned revision, checked by sha256, into Subtitld's model
  cache: Qwen3-ASR 1.7B 2.47 GB (the default), 0.6B 1.15 GB, Fourier
  4.09 GB, the aligner 1.14 GB. An interrupted download resumes.
  `HF_ENDPOINT` points it at a mirror; `QWEN3_ASR_<MODEL>_DIR`
  (`QWEN3_ASR_QWEN3_ASR_1_7B_DIR`, `..._0_6B_DIR`, `QWEN3_ASR_FOURIER_DIR`,
  `QWEN3_ASR_ALIGNER_DIR`) at a folder that already holds a model's files.
- **Memory:** with the aligner, about 5 GB for Qwen3-ASR 1.7B or Fourier,
  3.7 GB for 0.6B, for a 12-minute film; the decoded sound adds about 4 MB
  a minute.
- **Time:** on an Intel Core i7-13700T (8 performance cores), the 12-minute
  film *Tears of Steel*, music and effects included, with word timing: 4
  minutes 18 seconds with Qwen3-ASR 1.7B, 2 minutes 21 seconds with 0.6B.
  Against the film's own English subtitles, 84% of their words came out
  with 1.7B, 82% with 0.6B (shouts and lines under the music are what is
  missed).

After the downloads nothing leaves the machine.

## Settings

| Setting | Default | |
|---|---|---|
| Model | Qwen3-ASR 1.7B | or Qwen3-ASR 0.6B, or Fourier 2B (English only) |
| Time each word | on | the aligner; off saves its download and its time |
| One cue per sentence | on | off: a long sentence is cut at about two lines or 7 seconds |
| CPU threads | 0 | the performance cores on a CPU that has efficiency cores too, else one per core |

## How it works

ffmpeg (Subtitld's own) reads the first audio track at 16 kHz mono.
[Silero VAD](https://github.com/snakers4/silero-vad) (MIT, in the archive)
finds the pauses, and the recording is cut into windows of 10 to 20 seconds
that end in one. Every window goes to the recognizer, not only those where
Silero heard speech: it misses dialogue under music and effects, which the
recognizer does hear. The aligner then times the window's words, and they
are put back on the recognizer's text with its punctuation. Subtitles close
at the end of a sentence, at a pause of 1.5 seconds, or (with one cue per
sentence off) at two lines or 7 seconds. A cancel stops between two windows.

Over music, a recognizer may write the same word until it runs out of room
("oh, oh, oh..."): the add-on caps what it may write for a window and cuts
such runs to two, and drops a lone "Oh." where Silero heard no speech.

The models run in [audio.cpp](https://github.com/0xShug0/audio.cpp)
(Apache-2.0), a C++ runtime on ggml, which the add-on calls through its C API
with ctypes. `tools/build_native.py` builds it from source at a pinned commit
with only Qwen3-ASR, the aligner and Silero VAD compiled in. ggml picks the
build for the processor it runs on, from SSE4.2 to AVX-512. Qwen3-ASR and
the aligner run as audio.cpp's project converted them to GGUF, in 8 bits
(Q8_0); Fourier from Oruk's own checkpoint, its text decoder kept in 8 bits
in memory. On Haiku `tools/patches/haiku/` is applied first (the model files
mapped rather than read whole, memory reserved only as it is used, one thread
pool per CPU backend). The add-on itself needs nothing but Python's standard
library.

## Building

Linux, in the AlmaLinux 8 container, so the archive runs on glibc 2.28 and
newer (needs Docker):

```bash
tools/build_linux.sh                      # audio.cpp, tests, the bundle, the archive
tools/test_archive.sh almalinux:8         # the archive, installed as Subtitld does, on AlmaLinux 8
```

Haiku, on Haiku, with HaikuPorts' Python 3.14 (no PyInstaller there: a shell
launcher runs the package):

```bash
python3.14 tools/build_native.py
python3.14 tools/build_haiku.py --out dist
```

From source:

```bash
python tools/build_native.py              # Linux: tools/build_native_linux.sh
pip install -e '.[build,dev]'
pytest                                    # the tests marked `weights` run once the models are in the cache
pyinstaller pyinstaller.spec --noconfirm
dist/qwen3-asr-addon/qwen3-asr-addon --self-test
```

The tests need ffmpeg on `PATH`. The release workflow builds, proves and
publishes Linux, macOS and Windows on a tag `v<version>` matching
`manifest.json`; a manual run can build only some platforms (`targets`). The
Haiku archive is built on Haiku and attached to the release.
`tools/assemble_licences.py` fails the build when a native file in the bundle
has no notice.

## Licence

The add-on is Apache-2.0. Qwen3-ASR and Qwen3 ForcedAligner are Apache-2.0;
Fourier 2B is CC BY-NC 4.0 (Oruk), downloaded only if you choose it; Silero
VAD is MIT. audio.cpp is Apache-2.0, with ggml, cJSON, libyaml, utf8proc and
llama.cpp's tokenizer (MIT) compiled in. `THIRD_PARTY_LICENSES/` in each archive lists every file
and its notice.
