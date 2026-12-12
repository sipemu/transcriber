# Transcriber

**Record a meeting, get a transcript that knows who said what, and minutes ready to send.**
Everything runs on your own computer; no audio leaves it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/dark.png">
  <img alt="Transcriber with a meeting open: speakers, minutes, waveform and the transcript by speaker" src="assets/screenshots/light.png">
</picture>

- **Transcribe** a recording from the microphone, or any audio or video file you drop in.
  Whisper does the speech recognition, on the graphics card if there is one.
- **Tell speakers apart** and name them. Voices it has learned are named automatically next time.
- **Minutes** with summary, topics, decisions, who does what and open questions, written by a
  local language model or by Claude, each point linked to its place in the recording.
- **Export** to Word, PDF, Markdown, text or subtitles, or **store** the whole meeting in a cloud
  folder (Google Drive, Nextcloud, …).
- **German or English** interface; the transcript itself can be in any language Whisper knows.

Transcriber runs on Linux.

## Contents

- [Install](#install)
- [Your first transcript](#your-first-transcript)
- [Better results](#better-results)
- [Minutes and exports](#minutes-and-exports)
- [Storing meetings in the cloud](#storing-meetings-in-the-cloud)
- [Keyboard shortcuts and dictation](#keyboard-shortcuts-and-dictation)
- [Privacy and where your data lives](#privacy-and-where-your-data-lives)
- [For developers](#for-developers)

## Install

1. Install the tools it is built with. On Arch Linux and Manjaro:

   ```sh
   sudo pacman -S rust ffmpeg cmake clang alsa-lib vulkan-headers shaderc
   ```

   On other distributions, install the same: Rust 1.89 or later, ffmpeg, cmake, clang/libclang,
   the ALSA development headers, and for the graphics card the Vulkan headers and `glslc`.

2. Get the code and install it for your user:

   ```sh
   git clone https://github.com/sipemu/transcriber.git
   cd transcriber
   ./install.sh
   ```

   This builds the app (a few minutes the first time) and adds **Transcriber** to the start menu.
   `./install.sh --remove` takes it out again; your transcripts stay.

3. Start Transcriber. The first time, it offers to download the speech recognition model
   (about 550 MB) and fetches the speaker models (about 35 MB).

No graphics card with Vulkan? In `install.sh`, change the line `./build.sh` to
`./build.sh build --no-default-features`; you then need neither the Vulkan headers nor `shaderc`.
Transcriber then runs on the processor, at about the speed of the recording itself, against
about 30 times faster on an RTX 4060.

## Your first transcript

1. Click **Record**, hold your meeting, click **Stop**. Or click **Open…** (or drop files on the
   window) to transcribe a file you already have.
2. The text appears while it is being transcribed, with a progress bar and the time left.
3. When it is done, the transcript is split into paragraphs per speaker. Type real names over
   "Speaker 1", "Speaker 2", …
4. Click a word to hear it, or ▶ at a paragraph to play from there. Words Whisper was unsure of
   are shaded; click one to correct it, with suggestions.
5. Click the pencil next to the title to give the meeting a name, place, occasion and start time.

Every transcript is saved by itself and listed in the **History** on the left.

## Better results

- **Terms:** names, product names and jargon that come up. Whisper then spells them right more
  often. Keep one list per customer or kind of meeting.
- **Number of speakers:** "Automatic" is right most of the time; if you know how many people
  talk, choose it (2–6), which is more reliable.
- **Voices:** record about 30 seconds of a person, or save a speaker from a finished transcript.
  Later transcripts name that person by themselves.
- **Fixing speakers:** merge two speakers who are really one person, move a paragraph to
  another speaker, or add a speaker the recognition missed. Paragraphs where the speaker is
  uncertain, or where two people talk at once, are marked.
- **A passage came out wrong?** Transcribe just that paragraph again, with a bigger model if you
  like.
- **Model:** in the settings. `large-v3-turbo` is the recommended balance; `large-v3` is more
  accurate and slower; Parakeet is fast without a graphics card.

## Minutes and exports

**AI → Summarize** writes minutes from the transcript: a summary, the topics with who held
which view, decisions, who does what by when, and open questions. Every point carries a time
like `[00:42]`; click it to jump there. **AI → Translate** translates the transcript.

The language model is chosen in the settings:

- **Locally on the graphics card** (default): nothing leaves your computer. The first use
  downloads about 4.8 GB (llama.cpp with Qwen2.5 7B).
- **Claude (Anthropic):** more accurate; the transcript text is sent to Anthropic. Needs an API
  key, entered in the settings or set as `ANTHROPIC_API_KEY`.

**Export…** saves the transcript as:

| Format | What you get |
|---|---|
| Word (`.docx`) | Minutes: title, a header with date, time, length, place and participants, the minutes, then the transcript |
| PDF | The same as Word |
| Markdown, text | The transcript by speaker |
| Subtitles (SRT) | For video players |

With **Mark uncertainties in exports** (settings), unsure words and speakers stay marked.

## Storing meetings in the cloud

The button with the upload arrow stores the open meeting in a folder of your choice, one folder
per meeting, named by its start and title, such as `2026-12-11 1400 Board meeting`:

| File | Contents |
|---|---|
| `Minutes.docx` | The minutes, as in the Word export |
| `Recording.ogg` | The recording, in the format it was recorded or opened in |
| `Transcript.md` | The transcript |
| `Transcript.json` | Everything the app knows about the meeting |

(With the German interface the files are called `Protokoll.docx`, `Aufnahme`, `Transkript`.)
Storing again updates the same folder, even after you rename the meeting.

Transcriber only writes into the folder; a sync program takes it to the cloud. Choose a folder
your sync client keeps in step, such as the Nextcloud client's folder. For **Google Drive**, use
[rclone](https://rclone.org/drive/):

```sh
rclone config                                  # once: add a remote "gdrive" of type "drive"
mkdir -p ~/GoogleDrive/Meetings
rclone mount gdrive:Meetings ~/GoogleDrive/Meetings --vfs-cache-mode writes --daemon
```

Then choose `~/GoogleDrive/Meetings` under **Settings → Cloud folder**. In Drive, "Open with
Google Docs" turns `Minutes.docx` into a Google Doc.

The start time comes from the recording. For a file from elsewhere, enter it under the pencil
next to the title → **Start**.

## Keyboard shortcuts and dictation

| Key | Does |
|---|---|
| Ctrl+R | Start or stop a recording |
| Ctrl+O | Open files |
| Ctrl+F | Search the transcript |
| Space | Play or pause |

Transcriber runs only once; starting it again hands over to the running app. Bind these
commands to keys in your desktop's shortcut settings (KDE: System Settings → Shortcuts → Add
Command) to use them from anywhere. `install.sh` puts the program at
`~/.local/opt/transcriber/transcriber`; use that path, or link it into your `PATH`.

| Command | Does |
|---|---|
| `transcriber --toggle-recording` | Start or stop a recording |
| `transcriber --show` | Bring the window to the front |
| `transcriber file.mp3 …` | Transcribe files |
| `transcriber --toggle-dictation` | Dictate into any window: press once and speak, press again and the text is typed where your cursor is |

For dictation, a command in the settings can clean up the text first, such as a script that
removes filler words; it gets the text on its input and prints the result.

## Privacy and where your data lives

Recording, speech recognition and speaker recognition run on your computer. Only these go out:
the one-time downloads of models, and the transcript text if you choose Claude for minutes and
translations.

Everything is kept in `~/.local/share/transcriber/`:

| Folder | Contents |
|---|---|
| `aufnahmen/` | Recordings, with a text transcript beside each |
| `transkripte/` | The history: every transcript |
| `stimmen/` | Learned voices |
| `models/`, `sprecher/` | Speech and speaker models |
| `einstellungen.json` | Settings, including the Claude API key if you entered one |
| `transcriber.log` | Debug log (Settings → Open debug log) |

## For developers

Built with [cpui](https://github.com/DEEIX-AI/cpui) (interface),
[whisper.cpp](https://github.com/ggerganov/whisper.cpp) via `whisper-rs` (speech recognition, on
the GPU through Vulkan) and [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) via `sherpa-rs`
(speaker diarization and voice embeddings).

### Build and test

```sh
./build.sh                       # cargo build --release
./target/release/transcriber [audio-file]
./build.sh test                  # other cargo commands, always --release
```

`build.sh` first creates `target/<profile>/deps`: `sherpa-rs-sys` copies its shared libraries
there, and Cargo 1.100's build-directory layout no longer creates that directory, so a plain
`cargo build` after `cargo clean` fails. The binary finds the libraries next to itself
(`rpath $ORIGIN`); test binaries need `LD_LIBRARY_PATH=target/release`.

The `#[ignore]` tests need audio files, models or a microphone and are run by hand, for example:

```sh
LD_LIBRARY_PATH=target/release TRANSCRIBER_SAMPLE=meeting.wav \
  ./build.sh test transcribes_with_speakers -- --ignored --nocapture
```

The screenshots come from the test `snapshot_finished`:

```sh
LD_LIBRARY_PATH=target/release TRANSCRIBER_LANG=en TRANSCRIBER_SNAPSHOT=shot.ppm \
  ./build.sh test snapshot_finished -- --ignored
```

Interface texts are written in place in both languages, `tr!("Speichern", "Save")`
(`src/lang.rs`).

### Speaker recognition on an NVIDIA card

Speaker recognition can run on an NVIDIA graphics card (settings): the app then downloads
sherpa-onnx's GPU build and NVIDIA's CUDA 11 libraries (about 1.5 GB, 2.7 GB unpacked) into
its data folder and starts itself again with them. On an RTX 4060 that was about 1.5 times
faster; sherpa-onnx gives the card one piece of audio at a time.

### How speakers are found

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

### Known issues

- whisper-rs 0.16's `set_abort_callback_safe` aborts every run; the app uses the raw callback
  ([issue 277](https://codeberg.org/tazz4843/whisper-rs/issues/277), fixed by pull request 278).
- whisper.cpp's own VAD only runs in `whisper_full`, not in the state-based call whisper-rs
  makes, so the app cuts the silence itself.
- Beam search did not finish on the Vulkan backend, so decoding is greedy.
- Speaker diarization runs on the CPU and takes about 10 minutes per hour of audio.

## License

MIT, see [LICENSE](LICENSE).
