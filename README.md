# Transcriber

A desktop app that records from the microphone or opens an audio file, transcribes it with
Whisper and tells the speakers apart. Everything runs locally. The interface is German or English (settings → "Sprache / Language",
the desktop's language by default); exports and minutes follow it.

Built with [cpui](https://github.com/DEEIX-AI/cpui) (UI), [whisper.cpp](https://github.com/ggerganov/whisper.cpp)
via `whisper-rs` (speech recognition, on the GPU through Vulkan) and
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) via `sherpa-rs` (speaker diarization and
voice embeddings).

## Features

- Record from the default microphone, with a level meter; recordings are kept as Opus.
- Open or drop any audio or video file ffmpeg can read.
- Live text while transcribing, with progress and remaining time.
- Names and terms that occur can be given to Whisper as context.
- Silence is cut out before decoding (Silero VAD): faster, and less text made up in pauses.
- Words Whisper was unsure of are shaded.
- Click a paragraph's time to play the audio from there; playback follows the text.
- Edit a paragraph's text; search the transcript (Ctrl+F).
- History of transcripts in a sidebar, saved automatically; settings are remembered.
- Paragraphs per speaker, with editable speaker names and speaking time.
- Speaker count automatic or fixed (2–6 people).
- Per sentence: the probability of each speaker; uncertain paragraphs are marked.
- Paragraphs where two people talk at once are marked.
- Merge speakers, or move a paragraph to another speaker by hand.
- Learned voices: record ~30 s of a person, or save a speaker from a transcript; later
  transcripts name that speaker automatically.
- Export as text, Markdown, SRT subtitles, Word or PDF; a recording's transcript is saved beside it.
  Word and PDF are laid out as minutes: title, a header with date, time, length, place and
  participants, the minutes from the language model, then the transcript.
- Put a meeting into a cloud folder: the minutes as Word, the recording and the transcript.

## Requirements

- Rust 1.89 or later
- `ffmpeg` (decoding audio, compressing recordings)
- `cmake`, `libclang` and the ALSA headers (building whisper.cpp and cpal)
- For the GPU: the Vulkan headers (Arch: `pacman -S vulkan-headers`) and a Vulkan driver.
  Without them, build with `--no-default-features` to run on the CPU only (about real time,
  against about 30× real time on an RTX 4060).

## Build and run

```sh
./build.sh                       # cargo build --release
./target/release/transcriber [audio-file]
./build.sh test                  # other cargo commands, always --release
```

`build.sh` first creates `target/<profile>/deps`: `sherpa-rs-sys` copies its shared libraries
there, and Cargo 1.100's build-directory layout no longer creates that directory, so a plain
`cargo build` after `cargo clean` fails. The binary finds the libraries next to itself
(`rpath $ORIGIN`); test binaries need `LD_LIBRARY_PATH=target/release`.

Only one copy runs; a later launch hands its arguments to it. `transcriber --toggle-recording`
starts or stops a recording, `transcriber --show` brings the window forward, and file names
are queued for transcription. Bound to a key in the desktop's shortcut settings (KDE:
System Settings → Shortcuts → Add Command), recording starts and stops from anywhere.

Dictation: bind `transcriber --toggle-dictation` to a key. The first press starts listening,
the second transcribes and pastes the text into the window in front, by Ctrl+V on a virtual
keyboard (Linux uinput; the desktop session grants access to `/dev/uinput`). A command in the
settings can rewrite the text first; it gets the text on its input and prints the result.

To install it for your user, with a start menu entry and icon: `./install.sh`
(`./install.sh --remove` undoes it; your data stays).

On first use, the app downloads the chosen Whisper model (from Hugging Face) and the speaker
models (from the sherpa-onnx releases, about 35 MB).

Speaker recognition can run on an NVIDIA graphics card (settings): the app then downloads
sherpa-onnx's GPU build and NVIDIA's CUDA 11 libraries (about 1.5 GB, 2.7 GB unpacked) into
its data folder and starts itself again with them. On an RTX 4060 that was about 1.5 times
faster; sherpa-onnx gives the card one piece of audio at a time.

## Data

Everything lives in `~/.local/share/transcriber/`:

| Folder | Contents |
|---|---|
| `models/` | Whisper models |
| `sprecher/` | Speaker segmentation and embedding models |
| `aufnahmen/` | Recordings and their transcripts |
| `stimmen/` | Learned voices, one file each |
| `transkripte/` | History: each transcript as JSON, with an entry file for the list |
| `einstellungen.json` | Model, language, speaker mode, terms, silence skipping |

## Cloud folder

The button with the upload arrow puts the open transcript into the cloud folder chosen in the
settings, one folder per meeting, named by its start and title (`2026-12-11 1400 Vorstand`):

| File | Contents |
|---|---|
| `Protokoll.docx` | The minutes: header, minutes from the language model, transcript |
| `Aufnahme.<ext>` | The recording as it was opened or recorded |
| `Transkript.md` | The transcript as Markdown |
| `Transkript.json` | Everything the app knows about the transcript, as in its history |

Putting it there again updates the same folder, even after a rename. The app only writes into a
folder; a sync program carries it to the cloud. For Google Drive, with
[rclone](https://rclone.org/drive/):

```sh
rclone config                                   # a remote "gdrive" of type "drive"
mkdir -p ~/GoogleDrive/Besprechungen
rclone mount gdrive:Besprechungen ~/GoogleDrive/Besprechungen --vfs-cache-mode writes --daemon
```

Then choose `~/GoogleDrive/Besprechungen` as the cloud folder. In Drive, "Mit Google Docs öffnen"
turns `Protokoll.docx` into a Google Doc. Instead of a mount, `rclone copy --drive-import-formats docx <folder> gdrive:Besprechungen`
after storing also converts it. Nextcloud and other services work the same way with their client.

The start time comes from the recording; for a file opened from elsewhere, enter it under
"Name und Details" → "Beginn".

## How speakers are found

1. Silero VAD cuts out the pauses; Whisper transcribes the speech into sentences with word
   timestamps, which are mapped back to the original times.
2. sherpa-onnx (pyannote segmentation 3.0, CAM++ embeddings) finds who speaks when. Its
   clustering threshold is set low on purpose, so it splits people into several clusters.
3. Sentences are split where the speaker changes, judged word by word.
4. Each sentence gets its own voice embedding. Clusters with under 2 % of the speech are folded
   in, clusters with similar mean voices (cosine ≥ 0.70) are merged, and each sentence goes to
   the most similar speaker. A softmax over the similarities gives the probabilities.
5. Overlapping turns from the segmentation mark sentences where two people talk at once.
6. Speakers whose mean voice matches a learned voice (cosine ≥ 0.72) get its name.

The thresholds were chosen on seven meetings of known speaker count, all with one room
microphone: a German one with five people and six English
[AMI](https://groups.inf.ed.ac.uk/ami/corpus/) meetings with four. The automatic count was right
in four and one off in three, so a fixed count is more reliable when it is known. Someone who
speaks less than 2 % of the time is given to another speaker. The comparison is the ignored
test `compare_settings` in `src/speakers.rs`.

Six German conversations of two to six speakers, built from the European Parliament
recordings of [VoxPopuli](https://github.com/facebookresearch/voxpopuli) (CC0) with
`eval/voxpopuli_meetings.py`, confirmed the thresholds: five right, one off by one (seven
found for six people). Across all thirteen recordings, nine counts were right and four one
off. To evaluate recordings of your own with known speaker count:

```sh
# Once per recording: run the speaker search and cache its result.
LD_LIBRARY_PATH=target/release TRANSCRIBER_SAMPLE=talk.wav TRANSCRIBER_CACHE=talk.cache \
  target/release/build/transcriber/*/out/transcriber-* tune_on_recording --ignored --nocapture
# Then compare settings across the caches, each with its true speaker count.
LD_LIBRARY_PATH=target/release TRANSCRIBER_EVAL=talk.cache:3,other.cache:5 \
  target/release/build/transcriber/*/out/transcriber-* compare_settings --ignored --nocapture
```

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

- whisper-rs 0.16's `set_abort_callback_safe` aborts every run; the app uses the raw callback
  ([issue 277](https://codeberg.org/tazz4843/whisper-rs/issues/277), fixed by pull request 278).
- whisper.cpp's own VAD only runs in `whisper_full`, not in the state-based call whisper-rs
  makes, so the app cuts the silence itself.
- Beam search did not finish on the Vulkan backend, so decoding is greedy.
- Speaker diarization runs on the CPU and takes about 10 minutes per hour of audio.

## License

MIT, see [LICENSE](LICENSE).
