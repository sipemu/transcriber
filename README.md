# Transcriber

A desktop app that records from the microphone or opens an audio file, transcribes it with
Whisper and tells the speakers apart. Everything runs locally. The interface is German.

Built with [cpui](https://github.com/DEEIX-AI/cpui) (UI), [whisper.cpp](https://github.com/ggerganov/whisper.cpp)
via `whisper-rs` (speech recognition, on the GPU through Vulkan) and
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) via `sherpa-rs` (speaker diarization and
voice embeddings).

## Features

- Record from the default microphone, with a level meter; recordings are kept as Opus.
- Open or drop any audio or video file ffmpeg can read.
- Live text while transcribing, with progress and remaining time.
- Paragraphs per speaker, with editable speaker names and speaking time.
- Speaker count automatic or fixed (2–6 people).
- Per sentence: the probability of each speaker; uncertain paragraphs are marked.
- Paragraphs where two people talk at once are marked.
- Merge speakers, or move a paragraph to another speaker by hand.
- Learned voices: record ~30 s of a person, or save a speaker from a transcript; later
  transcripts name that speaker automatically.
- Export as text, Markdown or SRT subtitles; a recording's transcript is saved beside it.

## Requirements

- Rust 1.89 or later
- `ffmpeg` (decoding audio, compressing recordings)
- `cmake`, `libclang` and the ALSA headers (building whisper.cpp and cpal)
- For the GPU: the Vulkan headers (Arch: `pacman -S vulkan-headers`) and a Vulkan driver.
  Without them, build with `--no-default-features` to run on the CPU only (about real time,
  against about 30× real time on an RTX 4060).

## Build and run

```sh
mkdir -p target/release/deps   # see below
cargo build --release
./target/release/transcriber [audio-file]
```

`sherpa-rs-sys` copies its shared libraries into `target/<profile>/deps`, which Cargo 1.100's
build-directory layout no longer creates; the build fails without that directory. The binary
finds the libraries next to itself (`rpath $ORIGIN`).

On first use, the app downloads the chosen Whisper model (from Hugging Face) and the speaker
models (from the sherpa-onnx releases, about 35 MB).

## Data

Everything lives in `~/.local/share/transcriber/`:

| Folder | Contents |
|---|---|
| `models/` | Whisper models |
| `sprecher/` | Speaker segmentation and embedding models |
| `aufnahmen/` | Recordings and their transcripts |
| `stimmen/` | Learned voices, one file each |

## How speakers are found

1. Whisper transcribes the audio into sentences with word timestamps.
2. sherpa-onnx (pyannote segmentation 3.0, CAM++ embeddings) finds who speaks when. Its
   clustering threshold is set low on purpose, so it splits people into several clusters.
3. Sentences are split where the speaker changes, judged word by word.
4. Each sentence gets its own voice embedding. Clusters with under 1 % of the speech are folded
   in, clusters with similar mean voices (cosine ≥ 0.72) are merged, and each sentence goes to
   the most similar speaker. A softmax over the similarities gives the probabilities.
5. Overlapping turns from the segmentation mark sentences where two people talk at once.
6. Speakers whose mean voice matches a learned voice (cosine ≥ 0.72) get its name.

The thresholds were tuned on one 54-minute German meeting with five people and on
sherpa-onnx's four-speaker sample; the reasoning is in the comments next to each constant.
Automatic speaker counts can still be off on very different recordings; a fixed count is
more reliable.

## Tests

```sh
cargo test --release
```

The `#[ignore]` tests need audio files, models or a microphone and are run by hand, for example:

```sh
LD_LIBRARY_PATH=target/release TRANSCRIBER_SAMPLE=meeting.wav \
  cargo test --release transcribes_with_speakers -- --ignored --nocapture
```

## Known issues

- whisper-rs 0.16's `set_abort_callback_safe` aborts every run; the app uses the raw callback.
- Beam search did not finish on the Vulkan backend, so decoding is greedy.
- Speaker diarization runs on the CPU and takes about 10 minutes per hour of audio.
