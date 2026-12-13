<p>
  <picture>
    <source media="(max-width: 600px)" srcset="assets/readme/header-mobile.svg">
    <img src="assets/readme/header.svg" alt="Transcriber: who said what, and the minutes, fully offline" width="1200">
  </picture>
</p>

# Transcriber

**Record a meeting, get a transcript that knows who said what, and minutes ready to send.**

> [!IMPORTANT]
> **Everything runs on your own computer. No account, no cloud service, no upload.**
> Recording, speech recognition, speaker recognition and even the minutes (with the default
> local language model) happen offline. Your audio never leaves your machine.
> The only exception is optional and off by default: if you choose **Claude** as the language
> model for minutes and translations, the transcript *text* is sent to Anthropic. (If you add
> your calendar's address, the app reads your calendar from there; it sends nothing to it.)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/dark.png">
  <img alt="Transcriber with a meeting open: speakers, minutes, waveform and the transcript by speaker" src="assets/screenshots/light.png">
</picture>

- **Transcribe** a recording from the microphone, or any audio or video file you drop in.
  Whisper does the speech recognition, on the graphics card if there is one.
- **Online meetings:** record the computer's own sound together with the microphone, so the
  other side of a Teams, Zoom or Meet call is in the transcript too.
- **Calendar:** the meeting in your calendar gives the recording its title, place and the
  people invited.
- **Tell speakers apart** and name them. Voices it has learned are named automatically next time.
- **Minutes** with summary, topics, decisions, who does what and open questions, written by a
  language model on your own graphics card (or by Claude, if you opt in), each point linked to
  its place in the recording.
- **Export** to Word, PDF, Markdown, text or subtitles, or **store** the whole meeting in a
  folder of your choice, which your own sync program can carry to Google Drive, Nextcloud, ….
- **Dictation** into any window, with filler words removed, terms spelled right and, if you
  like, rewritten by the language model.
- **German or English** interface; the transcript itself can be in any language Whisper knows.

Transcriber runs on Linux, Windows and macOS (Apple Silicon).

## Contents

- [Install](#install)
- [Your first transcript](#your-first-transcript)
- [Online meetings and your calendar](#online-meetings-and-your-calendar)
- [Better results](#better-results)
- [Minutes and exports](#minutes-and-exports)
- [Storing meetings in the cloud](#storing-meetings-in-the-cloud)
- [Keyboard shortcuts and dictation](#keyboard-shortcuts-and-dictation)
- [Privacy and where your data lives](#privacy-and-where-your-data-lives)
- [For developers](#for-developers)

## Install

### Linux

1. Install `ffmpeg` (Arch: `sudo pacman -S ffmpeg`, Ubuntu: `sudo apt install ffmpeg`).
2. Download the latest build from [Releases](https://github.com/sipemu/transcriber/releases/latest):
   - `transcriber-…-linux-x86_64.tar.gz` uses the graphics card (Vulkan), recommended;
   - `transcriber-…-linux-x86_64-cpu.tar.gz` runs on the processor only, for computers without
     a Vulkan driver.
3. Unpack it and install it for your user:

   ```sh
   tar -xzf transcriber-*-linux-x86_64.tar.gz
   ./transcriber-*-linux-x86_64/install.sh
   ```

   Transcriber is now in the start menu. `install.sh --remove` takes it out again; your
   transcripts stay.

The builds need glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36 and later, any current
Arch).

### Windows

> [!NOTE]
> The Windows build is new and has so far only been built and tested automatically, not used on
> a real Windows PC. Please [report](https://github.com/sipemu/transcriber/issues) what does not
> work.

1. Download `transcriber-…-windows-x86_64.zip` from
   [Releases](https://github.com/sipemu/transcriber/releases/latest) and unpack it, for example to
   `C:\Users\<you>\Programs\Transcriber`.
2. Start `transcriber.exe`. The program is not signed, so Windows may warn the first time
   ("Windows protected your PC" → More info → Run anyway).

ffmpeg comes along in the zip. The graphics card is used through Vulkan, which current
NVIDIA, AMD and Intel drivers include. Data lives in `%LOCALAPPDATA%\transcriber`. Speaker
recognition on an NVIDIA card (CUDA) is Linux-only for now. For a keyboard shortcut, make a
desktop shortcut to `transcriber.exe` with the argument `--toggle-recording` and set its
"Shortcut key" in the shortcut's properties.

### macOS

> [!NOTE]
> The macOS build is new and has so far only been built and tested automatically, not used on
> a real Mac. Please [report](https://github.com/sipemu/transcriber/issues) what does not work.

1. Install ffmpeg with [Homebrew](https://brew.sh): `brew install ffmpeg`.
2. Download `transcriber-…-macos-arm64.zip` from
   [Releases](https://github.com/sipemu/transcriber/releases/latest), unpack it and move
   `Transcriber.app` to Applications. It is for Macs with Apple Silicon (M1 and later).
3. The app is not notarized by Apple, so macOS blocks it the first time. Open it once, then
   allow it under System Settings → Privacy & Security → "Open Anyway". Or, in a terminal:
   `xattr -dr com.apple.quarantine /Applications/Transcriber.app`.

Whisper and the local language model use the Mac's graphics through Metal. macOS asks for the
microphone the first time you record. Dictation pastes with Cmd+V and needs Transcriber allowed
under System Settings → Privacy & Security → Accessibility. Data lives in
`~/Library/Application Support/transcriber`. Speaker recognition on an NVIDIA card is
Linux-only.

### Build from source (Linux)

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

### First start (all systems)

The first time, Transcriber offers to download the speech recognition model (about 550 MB) and
fetches the speaker models (about 35 MB). After that it works without internet; models can also
be copied in by hand for computers that are never online (Settings → "Own models and installing without internet").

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

## Online meetings and your calendar

**The other side of a call.** The speaker button next to **Record** adds the computer's own
sound to the microphone: what comes out of your speakers or headphones, that is the other
people in a Teams, Zoom or Meet call. Both are recorded side by side and mixed when you stop.
It comes from the monitor of the default output on Linux (PulseAudio or PipeWire, through
ffmpeg), from WASAPI loopback on Windows, and from a Core Audio tap on macOS 14.6 and later,
which asks once for permission. If it cannot be recorded, the microphone still is and a notice
says why. The live text while recording hears only the microphone; the transcript afterwards
has both.

**You, by your microphone.** Such a recording keeps the microphone on the left channel and
the computer's sound on the right. A sentence loud on the microphone while the computer was
silent is yours: the speaker with most of these gets your name (Settings → Your name, else
"Me"), and the sentences the speaker recognition gave someone else go back to you.

**Details from your calendar.** Put your calendar's iCal address in **Settings → Calendar**:
in Google Calendar under Settings → your calendar → "Secret address in iCal format"; in Outlook
a published calendar's ICS link; in Nextcloud the calendar's export link; or the path of an
`.ics` file. When a recording is transcribed, the event running at its start (or starting
within half an hour) gives it its title, place and the people invited, where these are still
empty. Recurring events, moved occurrences and cancellations are taken into account. With
several events at once, the pencil next to the title → **From the calendar** lets you choose.
The invited people appear in the minutes' header. They are offered as names in the ▾ menu
next to each speaker, and a learned voice of someone invited is recognized at a lower
similarity than usual, since that person is likely in the meeting.

## Better results

- **Terms:** names, product names and jargon that come up. Whisper then spells them right more
  often. Keep one list per customer or kind of meeting.
- **Number of speakers:** leave it on "Automatic": in the benchmark below it assigned speakers
  best. Choose a number (2–6) when automatic finds too many; the closest voices are then merged
  until that many are left.
- **Voices:** record about 30 seconds of a person, or save a speaker from a finished transcript
  (▾ next to the speaker → "Save as voice"). Later transcripts name that person by themselves.
  Each further meeting you add ("Add to the voice …") makes the voice more reliable; it is the
  mean of all of them, weighted by how long the person spoke. Adding the same meeting again
  replaces its earlier contribution.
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
like `[00:42]`; click it to jump there. A meeting too long for the local model's context (more
than about 1.5 hours) is done in equal parts whose minutes are then joined into one. The local
model often leaves the times out; Claude keeps them. **AI → Translate** translates the transcript.

The language model is chosen in the settings:

- **Locally on the graphics card** (default): nothing leaves your computer. The first use
  downloads about 4.8 GB (llama.cpp with Qwen2.5 7B); after that it runs offline.
- **Claude (Anthropic)**, opt-in: more accurate, but the transcript text (not the audio) is
  sent to Anthropic. Needs an API key, entered in the settings or set as `ANTHROPIC_API_KEY`.
  This is the only setting that sends your content anywhere.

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

This is optional, and Transcriber itself never uploads anything: it only writes into the
folder, and a sync program you set up yourself takes it to the cloud. Choose a folder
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

Before dictated text is pasted, Transcriber can (Settings → Dictation):

- **remove filler words** such as "äh", "ähm", "uh" and "um", or a list of your own;
- **spell terms right**: a word very close to one in your list of terms becomes that term;
- **rewrite it with the language model** after a template: clean up, as an email, as bullet
  points, or your own instructions. This uses the model chosen for minutes, so with the local
  one nothing leaves your computer;
- run **your own command**, which gets the text on its input and prints the result;
- put back what the **clipboard** held before, add a **space**, or press **Enter** afterwards
  (to send a chat message, for example).

Every dictation is kept in the **dictation history**, as heard and as pasted, to copy again if a
paste went wrong. Whisper and the local language model leave memory, on the graphics card too,
after 10 minutes without use (adjustable in the settings).

## Privacy and where your data lives

Recording, speech recognition, speaker recognition, minutes and translations all run on your
computer, with no account and no telemetry. Transcriber goes online for these things only:

- **Downloading models and tools** the first time they are needed: Whisper and the local
  language model from Hugging Face, the speaker models and llama.cpp from their GitHub releases,
  and, only if you switch speaker recognition to an NVIDIA card, NVIDIA's CUDA libraries. Every
  download is checked against a fixed checksum. Nothing is sent but the download request.
- **Claude**, only if you choose it in the settings: then the transcript text goes to Anthropic
  for minutes and translations, and dictated text if you use a dictation template with it. The
  audio never does.
- **Your calendar**, only if you enter its address: Transcriber reads the calendar from there to
  find a recording's meeting, and sends it nothing.

Everything is kept in `~/.local/share/transcriber/` (Windows: `%LOCALAPPDATA%\transcriber`,
macOS: `~/Library/Application Support/transcriber`):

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

### Releases

Publishing a release on GitHub (Releases → Draft a new release, with a tag like `v0.2.0`) starts
the workflow `.github/workflows/release.yml`. It builds the Linux Vulkan and CPU builds on Ubuntu
22.04, the Windows build (with Vulkan and a bundled LGPL ffmpeg) on Windows, and
`Transcriber.app` for Apple Silicon (Metal, signed ad hoc) on macOS; it runs the tests on each
and attaches the archives, with their SHA256 sums, to the release. A macOS build from source
needs `./build.sh build --no-default-features`, which leaves out Vulkan for Metal.
Actions → Release → Run workflow builds them without a release, as artifacts to try.

Interface texts are written in place in both languages, `tr!("Speichern", "Save")`
(`src/lang.rs`).

### Speaker recognition on an NVIDIA card

Speaker recognition can run on an NVIDIA graphics card (settings): the app then downloads
sherpa-onnx's GPU build and NVIDIA's CUDA 11 libraries (about 1.5 GB, 2.7 GB unpacked) into
its data folder and starts itself again with them. On an RTX 4060 that was about 1.5 times
faster; sherpa-onnx gives the card one piece of audio at a time.

### Benchmark

`eval/voxpopuli_meetings.py` builds six German conversations of two to six speakers from
VoxPopuli (CC0), with a reference of who said what when. The ignored test `benchmark` in
`src/eval.rs` transcribes them and measures the word error rate (WER), the diarization error
rate (DER, on 10 ms frames under the best mapping of speakers) and the speaker count:

```sh
uv run --with pyarrow --with numpy --with soundfile eval/voxpopuli_meetings.py \
  <voxpopuli de test parquet> eval/data/voxpopuli
LD_LIBRARY_PATH=target/release TRANSCRIBER_BENCH=eval/data/voxpopuli \
  ./build.sh test benchmark -- --ignored --nocapture   # TRANSCRIBER_FIXED=1: true counts
```

With large-v3-turbo (q5) on an RTX 4060, December 2026:

| Speakers | WER | DER | Count right | Time for 47 min |
|---|---|---|---|---|
| Automatic, before pieces | 14.6 % | 11.9 % | 5 of 6 | 513 s |
| Automatic, in pieces | 14.6 % | 11.9 % | 5 of 6 | 309 s |
| Fixed, sherpa-onnx clustering to the count (before) | 14.6 % | 21.9 % | 3 of 6 | 473 s |
| Fixed, automatic then merged to the count (now) | 14.6 % | 14.2 % | 6 of 6 | 360 s |

The test `export_pairs` writes the benchmark's sentences as pairs of voice similarity and
whether two voices are the same person (`TRANSCRIBER_PAIRS=pairs.csv`). A logistic regression
on them gives the speaker probabilities their sharpness: `same ~ 1 + sim + sim:log_seconds`
(fitted with credentia), which beat similarity alone clearly by leave-one-out cross-validation
and halved the gap between stated and actual certainty.

**Real meetings.** `eval/ami_meetings.py` writes the first 15 minutes of six AMI meetings (four
people, one room microphone, CC BY 4.0) with who speaks when; `TRANSCRIBER_LANGUAGE=en`. There
the speaker search is far from done: DER 48.4 %, the count right in 1 of 6, 79.4 % of the speech
given to the right person (VoxPopuli: 98.5 %). Two attempts to do better, kept in `eval/`, did
not hold up: choosing the count by a von Mises-Fisher mixture (78.2 %, 1 of 6, with or without a
prior from the people invited), and smoothing the assignment over time with an HMM, whose
estimated chance of the same speaker in the next sentence (0.82) gave 79.4 % again; 0.9 gave
82.1 %, but that value was picked on these six meetings and the gain came mostly from one.

**Dev and test.** `eval/ami_meetings.py <parquet> <dir> <prefix>` builds 18 development
meetings (AMI validation) and 16 test meetings (AMI test); methods are tuned on the first and
judged once on the second. `TRANSCRIBER_EMBEDDING_MODEL` (a file in the speaker models' folder)
and `TRANSCRIBER_MERGE` try another voice model and merge threshold; `eval/embedding_quality.py`
and `eval/speaker_cluster_experiment.py` compare them on exported sentences. December 2026:

| On the 16 test meetings | DER | Count right | Time |
|---|---|---|---|
| CAM++ (the app's model), merge 0.70 | 41.6 % | 4 of 16 | 784 s |
| WeSpeaker ResNet34-LM, merge 0.70 | 40.1 % | 4 of 16 | 1480 s |
| Spectral clustering instead of sherpa-onnx's clusters (CAM++) | worse: 76.3 % against 81.6 % of speech right | | |

WeSpeaker was better in 10 of 16 meetings and unchanged on VoxPopuli (12.1 %), at twice the
time; on the development meetings it did best with merge 0.60 (13 of 18 counts right), not yet
checked on the test meetings. Spectral clustering had looked better on the development
meetings (83.2 % against 80.4 %) and did not hold up.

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
in four and one off in three. Someone who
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
- Speaker diarization runs on the CPU. sherpa-onnx uses hardly more than one core and its time
  grows faster than the audio, so recordings over six minutes are searched in pieces of at
  least three minutes at once, one per two cores, and the voices joined afterwards: 40 % less
  time on the benchmark at the same accuracy (shorter pieces were barely faster and worse).

## License

MIT, see [LICENSE](LICENSE).
