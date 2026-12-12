//! Desktop app: record from the microphone or open an audio file, transcribe it with Whisper and
//! tell the speakers apart, all on this computer.

// No console window beside the app on Windows.
#![cfg_attr(windows, windows_subsystem = "windows")]

mod calendar;
mod cloud;
mod diarize;
mod dictation;
mod doc;
mod download;
#[cfg(test)]
mod eval;
mod export;
mod gpu;
mod lang;
mod live;
mod llm;
mod log;
mod parakeet;
mod paste;
mod pipeline;
mod platform;
mod player;
mod recorder;
mod settings;
mod speakers;
mod transcribe;
mod voices;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use anyhow::Result;
use cpui::{App, Appearance, Color, FileDialog, FontWeight, IconName, Key, Options, Rect, Shortcut, Ui, Waker};

use doc::{Doc, Paragraph};
use player::Player;

use download::data_dir;
use pipeline::{Settings, Speakers, Transcript, Update};
use recorder::Recording;
use transcribe::{Decode, Engine, MODELS, Model, clock};
use voices::Voice;


/// The languages of a conversation, by code, named in the interface's language.
fn languages() -> [(&'static str, &'static str); 6] {
    [
        ("de", tr!("Deutsch", "German")),
        ("en", tr!("Englisch", "English")),
        ("auto", tr!("Automatisch", "Automatic")),
        ("fr", tr!("Französisch", "French")),
        ("es", tr!("Spanisch", "Spanish")),
        ("it", tr!("Italienisch", "Italian")),
    ]
}

fn appearances() -> [(Appearance, &'static str); 3] {
    [
        (Appearance::System, tr!("Wie das System", "Like the system")),
        (Appearance::Light, tr!("Hell", "Light")),
        (Appearance::Dark, tr!("Dunkel", "Dark")),
    ]
}

fn appearance_name(appearance: Appearance) -> &'static str {
    match appearance {
        Appearance::Light => "light",
        Appearance::Dark => "dark",
        _ => "system",
    }
}

fn speaker_modes() -> [(Speakers, &'static str); 7] {
    [
        (Speakers::Auto, tr!("Automatisch", "Automatic")),
        (Speakers::Count(2), tr!("2 Personen", "2 people")),
        (Speakers::Count(3), tr!("3 Personen", "3 people")),
        (Speakers::Count(4), tr!("4 Personen", "4 people")),
        (Speakers::Count(5), tr!("5 Personen", "5 people")),
        (Speakers::Count(6), tr!("6 Personen", "6 people")),
        (Speakers::Off, tr!("Aus", "Off")),
    ]
}

/// What the language model menu asked for.
enum Ai {
    Summarize,
    Translate(&'static str),
    WhisperEnglish,
}

/// The summary with clickable times. Returns where to play from if a time was clicked, and
/// whether the panel was closed.
fn summary_panel(ui: &mut Ui<'_>, summary: &str, open: &mut bool) -> (Option<f32>, bool) {
    let mut jump = None;
    let mut closed = false;
    ui.column().w_fill().px(20).pb(14).children(|ui| {
        ui.column().w_fill().max_w(TEXT_WIDTH + 88.0).p(14).gap(6).rounded_md().bg_muted().children(|ui| {
            ui.row().w_fill().gap(8).items_center().children(|ui| {
                let (label, icon) = if *open { (tr!("Protokoll", "Minutes"), IconName::ChevronDown) } else { (tr!("Protokoll", "Minutes"), IconName::ChevronRight) };
                if ui.button(label).icon(icon).ghost().small().tooltip(tr!("Ein- oder ausklappen", "Expand or collapse")).clicked() {
                    *open = !*open;
                }
                if !*open {
                    let first = summary.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with('#')).unwrap_or("");
                    ui.text(first).muted().text_sm().truncate().w_fill();
                }
                ui.spacer();
                closed = ui
                    .button("")
                    .icon(IconName::Close)
                    .ghost()
                    .small()
                    .tooltip(tr!("Zusammenfassung entfernen", "Remove the summary"))
                    .clicked();
            });
            let lines: Vec<&str> = if *open { summary.lines().map(str::trim).filter(|l| !l.is_empty()).collect() } else { Vec::new() };
            if lines.is_empty() {
                return;
            }
            // A long protocol scrolls in its own area and leaves room for the transcript.
            let height = (ui.window_size().1 * 0.4).max(160.0);
            ui.scroll().w_fill().max_h(height).gap(6).children(|ui| {
            for (i, line) in lines.into_iter().enumerate() {
                ui.key(i, |ui| {
                    if let Some(topic) = line.strip_prefix("### ") {
                        ui.row().pt(4).children(|ui| {
                            ui.text(topic).font_weight(FontWeight::MEDIUM);
                        });
                        return;
                    }
                    if let Some(heading) = line.strip_prefix("## ").or_else(|| line.strip_prefix("# ")) {
                        ui.row().pt(8).children(|ui| {
                            ui.text(heading).text_sm().font_weight(FontWeight::SEMIBOLD);
                        });
                        return;
                    }
                    let (bullet, rest) = match line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")) {
                        Some(rest) => ("• ", rest),
                        None => ("", line),
                    };
                    let clicked = ui
                        .rich_text(|t| {
                            t.text(bullet);
                            for (text, time) in split_times(rest) {
                                match time {
                                    Some(seconds) => {
                                        t.link(text, seconds);
                                    }
                                    None => {
                                        t.text(text);
                                    }
                                }
                            }
                        })
                        .line_height(24)
                        .selectable()
                        .clicked_key();
                    if let Some(seconds) = clicked {
                        jump = Some(seconds as f32);
                    }
                });
            }
            });
        });
    });
    (jump, closed)
}

/// Splits text at times written as [mm:ss] or [h:mm:ss]; each time comes with its seconds.
fn split_times(text: &str) -> Vec<(&str, Option<u32>)> {
    let mut parts = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let Some(close) = rest[open..].find(']').map(|c| open + c) else { break };
        let inside = &rest[open + 1..close];
        let seconds = inside
            .split(':')
            .map(|n| n.trim().parse::<u32>().ok())
            .collect::<Option<Vec<u32>>>()
            .filter(|n| (2..=3).contains(&n.len()))
            .map(|n| n.iter().fold(0, |acc, x| acc * 60 + x));
        match seconds {
            Some(s) => {
                if open > 0 {
                    parts.push((&rest[..open], None));
                }
                parts.push((&rest[open..=close], Some(s)));
            }
            None => parts.push((&rest[..=close], None)),
        }
        rest = &rest[close + 1..];
    }
    if !rest.is_empty() {
        parts.push((rest, None));
    }
    parts
}

/// Paragraphs per request when translating: few enough for the local model's answer length.
const TRANSLATION_BATCH: usize = 30;

/// Languages the language model translates into: the English name it is asked for, and the
/// names shown in German and in English.
const TARGET_LANGUAGES: [(&str, &str, &str); 6] = [
    ("English", "Englisch", "English"),
    ("German", "Deutsch", "German"),
    ("French", "Französisch", "French"),
    ("Spanish", "Spanisch", "Spanish"),
    ("Italian", "Italienisch", "Italian"),
    ("Polish", "Polnisch", "Polish"),
];

/// A share as "50 %" in German or "50%" in English.
fn percent(share: f32) -> String {
    let n = (share * 100.0).round();
    if lang::english() { format!("{n:.0}%") } else { format!("{n:.0} %") }
}

/// A number with one decimal, with a decimal comma in German.
fn decimal(x: f32) -> String {
    let text = format!("{x:.1}");
    if lang::english() { text } else { text.replace('.', ",") }
}

/// A day of an earlier date in the history, "11.12." or "11 Dec".
fn day(t: chrono::NaiveDateTime) -> String {
    t.format(if lang::english() { "%-d %b" } else { "%d.%m." }).to_string()
}

/// The widest a paragraph's text gets, about 80 characters.
const TEXT_WIDTH: f32 = 760.0;

/// What a launch asked for on the command line.
#[derive(Debug, PartialEq)]
enum Remote {
    ToggleRecording,
    ToggleDictation,
    Show,
    Open(PathBuf),
}

/// Reads `--toggle-recording`, `--show` and file names; relative names count from `cwd`.
fn remote_commands(args: &[std::ffi::OsString], cwd: &Path) -> Vec<Remote> {
    args.iter()
        .map(|arg| match arg.to_str() {
            Some("--toggle-recording") => Remote::ToggleRecording,
            Some("--toggle-dictation") => Remote::ToggleDictation,
            Some("--show") => Remote::Show,
            _ => Remote::Open(cwd.join(arg)),
        })
        .collect()
}

use doc::UNSURE_WORD;

const AUDIO_EXTENSIONS: [&str; 10] =
    ["wav", "mp3", "m4a", "ogg", "opus", "flac", "aac", "webm", "mp4", "mkv"];

/// Speaker colors, readable on light and dark backgrounds.
const SPEAKER_COLORS: [u32; 8] =
    [0x3B82F6, 0xF59E0B, 0x10B981, 0xEC4899, 0x8B5CF6, 0x06B6D4, 0xEF4444, 0x84CC16];

fn speaker_color(speaker: usize) -> Color {
    Color::hex(SPEAKER_COLORS[speaker % SPEAKER_COLORS.len()])
}

enum Event {
    Recorded(Result<PathBuf>),
    Job(Update),
    Finished(Result<Transcript>),
    Download(f32),
    Downloaded(Result<()>),
    VoiceRecorded(Result<PathBuf>),
    VoiceLearned(Result<Voice>),
    /// What a language model is doing for the transcript with this id.
    AiStatus(String, String),
    Summary(String, Result<String>),
    Translated(String, Result<doc::Translation>),
    /// New segments for a stretch of the transcript with this id, with the segments they replace.
    Retranscribed(String, std::ops::Range<usize>, Result<Vec<transcribe::Segment>>),
    /// Suggestions for the word being corrected: segment, word, suggestions.
    Alternatives(usize, usize, Result<Vec<String>>),
    DictationRecorded(Result<PathBuf>),
    /// The dictation as heard, and as it is to be pasted.
    Dictated(Result<(String, String)>),
    /// What the clipboard held before a dictation was pasted, to put back.
    RestoreClipboard(String),
    /// The calendar's events around the transcript with this id; with `true`, to fill in its
    /// details by themselves, else to offer in the details dialog.
    Calendar(String, Result<Vec<calendar::Event>>, bool),
    GpuInstall(f32),
    GpuInstalled(Result<()>),
    /// A segment transcribed while recording, for the live transcript with this id.
    LiveSegment(String, transcribe::Segment),
    /// The decoded audio of the transcript with this id, for playing it.
    AudioLoaded(String, Result<Arc<Vec<f32>>>),
    /// The transcript with this id was put into this folder of the cloud folder.
    Stored(String, Result<PathBuf>),
}

/// Sends events from worker threads and wakes the UI.
#[derive(Clone)]
struct Notify {
    sender: Sender<Event>,
    waker: Waker,
}

impl Notify {
    fn send(&self, event: Event) {
        let _ = self.sender.send(event);
        self.waker.wake();
    }
}

struct Busy {
    stage: &'static str,
    recognition: f32,
    diarization: Option<f32>,
    matching: Option<f32>,
    /// When the speaker recognition first reported progress; the search for speech before
    /// that reports none.
    diarization_started: Option<Instant>,
    started: Instant,
    cancel: Arc<AtomicBool>,
}

impl Busy {
    /// Estimated time left of the slower of the two parts, once both have made some progress.
    fn remaining(&self) -> Option<f32> {
        let eta = |fraction: f32, since: Instant| {
            (fraction > 0.03).then(|| since.elapsed().as_secs_f32() * (1.0 - fraction) / fraction)
        };
        let text = eta(self.recognition, self.started);
        match self.diarization {
            None => text,
            Some(d) => Some(text?.max(eta(d, self.diarization_started?)?)),
        }
    }
}

struct Transcriber {
    model: Model,
    language: &'static str,
    /// Language of the interface: "system", "de" or "en".
    interface: &'static str,
    speakers: Speakers,
    /// Names and terms given to Whisper as context.
    vocabularies: Vec<settings::Vocabulary>,
    /// The list of terms in use.
    vocabulary_list: usize,
    /// The name for a new list of terms.
    new_list: String,
    skip_silence: bool,
    appearance: Appearance,
    /// Whether the appearance was handed to the window yet.
    appearance_applied: bool,
    recording: Option<Recording>,
    levels: VecDeque<f32>,
    level_sampled: Instant,
    busy: Option<Busy>,
    download: Option<f32>,
    error: Option<String>,
    notice: Option<String>,
    doc: Option<Doc>,
    /// A file named on the command line, transcribed once the window is up.
    open_at_start: Option<PathBuf>,
    /// Keeps the app to one process; later launches hand their arguments over.
    instance: Option<cpui_desktop::SingleInstance>,
    /// Commands from the command line, of this launch or a later one.
    remote: Vec<Remote>,
    voices: Vec<Voice>,
    /// The name for the voice being learned.
    voice_name: String,
    voice_recording: Option<Recording>,
    learning: bool,
    engine: Engine,
    sender: Sender<Event>,
    events: Receiver<Event>,
    /// The settings as last saved, to save again only on a change.
    saved: settings::Settings,
    history: Vec<doc::Entry>,
    player: Option<Player>,
    /// Where to start playing once the audio is decoded.
    pending_play: Option<f32>,
    /// The paragraph being played, followed by scrolling.
    followed: Option<usize>,
    /// The paragraph being edited, by its first segment, and its text.
    editing: Option<(usize, String)>,
    search: String,
    /// Which search hit is selected.
    hit: usize,
    focus_search: bool,
    /// A paragraph to scroll to in the next frame.
    scroll_to: Option<usize>,
    /// Where the timeline is being dragged to, in seconds.
    scrub: Option<f32>,
    /// Where playback was paused, in seconds.
    paused_at: Option<f32>,
    /// Where playback stops by itself, as after playing one word.
    stop_at: Option<f32>,
    /// The stretch around the word being corrected, to hear it again.
    replay: Option<(f32, f32)>,
    correction: Option<Correction>,
    /// The paragraph being transcribed again, by its first segment.
    redoing: Option<usize>,
    /// The details being edited, saved when the dialog is confirmed.
    details: Option<doc::Details>,
    /// Whether the summary shows in full.
    summary_open: bool,
    /// Ends the live transcription of the recording.
    live_stop: Option<Arc<AtomicBool>>,
    /// Files waiting to be transcribed after the current one.
    queue: VecDeque<PathBuf>,
    llm: llm::Provider,
    api_key: String,
    /// What a language model is doing, while it works.
    ai_status: Option<String>,
    /// Show the translation instead of the original text.
    show_translation: bool,
    /// The next transcription writes English (Whisper's own translation).
    translate_next: bool,
    gpu_speakers: bool,
    sounds: bool,
    dictation_hook: String,
    export_unsure: bool,
    /// The folder kept in step with the cloud; empty if not chosen yet.
    cloud_dir: String,
    /// Put the open transcript into the cloud folder once one is chosen.
    store_when_chosen: bool,
    /// Whether the open transcript is being put into the cloud folder.
    storing: bool,
    /// What happens to dictated text before it is pasted.
    dictation_options: dictation::Options,
    /// The dictation history while its dialog is open.
    dictation_history: Option<Vec<dictation::Entry>>,
    /// Minutes after which unused models leave memory (0: never), shared with the thread that
    /// unloads them.
    unload_minutes: u32,
    unload_after: Arc<std::sync::atomic::AtomicU32>,
    /// Recordings take the computer's own sound too (the other side of an online meeting).
    system_audio: bool,
    /// An iCalendar address or .ics file; empty for none.
    calendar: String,
    /// The user's name for their own speaker in online meetings.
    own_name: String,
    /// Events the details dialog offers to take over, once looked up.
    calendar_choices: Option<std::result::Result<Vec<calendar::Event>, String>>,
    /// Whether the user was told that the computer's sound is missing from this recording.
    system_warned: bool,
    /// The dictation being spoken.
    dictation: Option<Recording>,
    /// Whether dictated speech is being transcribed.
    dictating: bool,
    /// The error last written to the log, to write each once.
    logged_error: Option<String>,
    /// Progress of downloading the GPU libraries.
    gpu_install: Option<f32>,
    /// When the open transcript last changed, to save it a moment later.
    changed_at: Instant,
}

impl Default for Transcriber {
    fn default() -> Self {
        let (sender, events) = channel();
        let saved = settings::load();
        // The saved model, else the best one already downloaded, else the recommended one.
        let all = transcribe::models();
        let model = all
            .iter()
            .copied()
            .find(|m| m.file == saved.model)
            .or_else(|| all.iter().copied().find(Model::is_downloaded))
            .unwrap_or(MODELS[0]);
        let language = languages().iter().find(|(code, _)| *code == saved.language).map_or("de", |l| l.0);
        let interface = lang::CHOICES.iter().find(|(code, _)| *code == saved.interface).map_or("system", |l| l.0);
        let saved_cloud = saved.cloud_dir.clone();
        let (saved_dictation, saved_unload) = (saved.dictation.clone(), saved.unload_minutes);
        let saved_system_audio = saved.system_audio;
        let saved_calendar = saved.calendar.clone();
        let saved_own_name = saved.own_name.clone();
        let engine = Engine::default();
        let unload_after = Arc::new(std::sync::atomic::AtomicU32::new(saved_unload));
        unload_when_idle(engine.clone(), unload_after.clone());
        let (saved_llm, saved_key, saved_gpu, saved_sounds, saved_hook, saved_unsure) = (
            saved.llm,
            saved.api_key.clone(),
            saved.gpu_speakers,
            saved.sounds,
            saved.dictation_hook.clone(),
            saved.export_unsure,
        );
        Transcriber {
            model,
            language,
            interface,
            speakers: saved.speakers,
            vocabularies: saved.vocabularies.clone(),
            vocabulary_list: saved.vocabulary_list,
            new_list: String::new(),
            skip_silence: saved.skip_silence,
            appearance: appearances()
                .iter()
                .map(|a| a.0)
                .find(|&a| appearance_name(a) == saved.appearance)
                .unwrap_or(Appearance::System),
            appearance_applied: false,
            saved,
            history: doc::history(),
            player: None,
            pending_play: None,
            followed: None,
            editing: None,
            search: String::new(),
            hit: 0,
            focus_search: false,
            scroll_to: None,
            scrub: None,
            paused_at: None,
            stop_at: None,
            replay: None,
            correction: None,
            redoing: None,
            details: None,
            summary_open: true,
            live_stop: None,
            queue: VecDeque::new(),
            llm: saved_llm,
            api_key: saved_key,
            ai_status: None,
            show_translation: true,
            translate_next: false,
            gpu_speakers: saved_gpu,
            sounds: saved_sounds,
            dictation_hook: saved_hook,
            export_unsure: saved_unsure,
            cloud_dir: saved_cloud,
            store_when_chosen: false,
            storing: false,
            dictation_options: saved_dictation,
            dictation_history: None,
            unload_minutes: saved_unload,
            unload_after,
            system_audio: saved_system_audio,
            calendar: saved_calendar,
            own_name: saved_own_name,
            calendar_choices: None,
            system_warned: false,
            dictation: None,
            dictating: false,
            logged_error: None,
            gpu_install: None,
            changed_at: Instant::now(),
            recording: None,
            levels: VecDeque::new(),
            level_sampled: Instant::now(),
            busy: None,
            download: None,
            error: None,
            notice: None,
            doc: None,
            open_at_start: None,
            instance: None,
            remote: Vec::new(),
            voices: voices::load(),
            voice_name: String::new(),
            voice_recording: None,
            learning: false,
            engine,
            sender,
            events,
        }
    }
}

/// Takes a calendar event's title, place and people into `details` where they are empty.
fn calendar_into(details: &mut doc::Details, event: &calendar::Event) {
    if details.title.trim().is_empty() {
        details.title = event.title.clone();
    }
    if details.place.trim().is_empty() {
        details.place = event.place.clone();
    }
    if details.attendees.trim().is_empty() {
        details.attendees = event.attendees.join(", ");
    }
}

/// Checks every half minute whether Whisper or the local language model has gone unused for
/// `minutes` and frees its memory if so.
fn unload_when_idle(engine: Engine, minutes: Arc<std::sync::atomic::AtomicU32>) {
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(Duration::from_secs(30));
            let minutes = minutes.load(Ordering::Relaxed);
            if minutes == 0 {
                continue;
            }
            let idle = Duration::from_secs(u64::from(minutes) * 60);
            if engine.unload_if_idle(idle) {
                log::line("Whisper-Modell nach Leerlauf entladen");
            }
            if llm::stop_if_idle(idle) {
                log::line("Sprachmodell nach Leerlauf beendet");
            }
        }
    });
}

impl Transcriber {
    fn settings(&self) -> settings::Settings {
        settings::Settings {
            model: self.model.file.to_string(),
            language: self.language.to_string(),
            interface: self.interface.to_string(),
            speakers: self.speakers,
            vocabulary: String::new(),
            vocabularies: self.vocabularies.clone(),
            vocabulary_list: self.vocabulary_list,
            skip_silence: self.skip_silence,
            appearance: appearance_name(self.appearance).into(),
            llm: self.llm,
            api_key: self.api_key.clone(),
            gpu_speakers: self.gpu_speakers,
            sounds: self.sounds,
            dictation_hook: self.dictation_hook.clone(),
            export_unsure: self.export_unsure,
            cloud_dir: self.cloud_dir.clone(),
            dictation: self.dictation_options.clone(),
            unload_minutes: self.unload_minutes,
            system_audio: self.system_audio,
            calendar: self.calendar.clone(),
            own_name: self.own_name.clone(),
        }
    }

    /// Starts a dictation, or ends it and pastes its text into the window in front.
    fn toggle_dictation(&mut self, ui: &Ui<'_>) {
        if let Some(recording) = self.dictation.take() {
            recording.stop();
            if self.sounds {
                player::chime(false);
            }
            return;
        }
        if self.dictating || self.recording.is_some() || !self.model.is_downloaded() {
            return;
        }
        let path = std::env::temp_dir().join("transcriber-diktat.wav");
        let notify = self.notify(ui);
        self.dictation = Some(Recording::start(path, move |r| notify.send(Event::DictationRecorded(r))));
        log::line("Diktat gestartet");
        if self.sounds {
            player::chime(true);
        }
    }

    /// Transcribes the dictation and prepares its text: filler words out, terms spelled as in
    /// the list, the language model's template, then the user's own command.
    fn transcribe_dictation(&mut self, ui: &Ui<'_>, path: PathBuf) {
        self.dictating = true;
        let (engine, model, notify, hook) = (self.engine.clone(), self.model, self.notify(ui), self.dictation_hook.clone());
        let (options, terms, backend) = (self.dictation_options.clone(), self.terms(), self.backend());
        let decode = Decode {
            language: (self.language != "auto").then_some(self.language),
            vocabulary: self.terms(),
            skip_silence: true,
            translate: false,
        };
        std::thread::spawn(move || {
            let result = (|| {
                let audio = transcribe::load_audio(&path)?;
                let _ = std::fs::remove_file(&path);
                let cancel = Arc::new(AtomicBool::new(false));
                let callbacks = transcribe::Callbacks {
                    loading_model: Box::new(|| {}),
                    progress: Box::new(|_| {}),
                    segment: Box::new(|_| {}),
                };
                let segments = engine.transcribe(&audio, model, &decode, &cancel, callbacks)?;
                let heard = segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ");
                let mut text = heard.clone();
                if options.remove_fillers {
                    text = dictation::remove_fillers(&text, &options.filler_words);
                }
                if options.correct_terms {
                    text = dictation::correct_terms(&text, &terms);
                }
                if let Some(prompt) = dictation::prompt(&options).filter(|_| !text.trim().is_empty()) {
                    // Without the language model the text goes as it is; a dictation does not
                    // wait for gigabytes to download, a summary in the app loads the model first.
                    let answer = if backend.ready() {
                        backend.ask(&prompt, &text, |_| {})
                    } else {
                        Err(anyhow::anyhow!("lokales Sprachmodell noch nicht geladen"))
                    };
                    match answer {
                        Ok(revised) if !revised.trim().is_empty() => text = revised.trim().to_string(),
                        Ok(_) => {}
                        Err(e) => log::line(format_args!("Diktat-Vorlage übersprungen: {e:#}")),
                    }
                }
                text = paste::rewrite(&hook, &text);
                if options.append_space && !text.is_empty() {
                    text.push(' ');
                }
                Ok((heard, text))
            })();
            notify.send(Event::Dictated(result));
        });
    }

    /// Saves the settings when they changed since the last save.
    fn save_settings(&mut self) {
        let current = self.settings();
        if current != self.saved && settings::save(&current).is_ok() {
            self.saved = current;
        }
    }

    /// The terms of the list in use.
    fn terms(&self) -> String {
        self.vocabularies.get(self.vocabulary_list).map(|v| v.terms.clone()).unwrap_or_default()
    }

    /// The lists of terms: which one is in use, its terms, and new or deleted lists.
    fn vocabulary(&mut self, ui: &mut Ui<'_>, busy: bool) {
        let lists: Vec<(usize, String)> =
            self.vocabularies.iter().enumerate().map(|(i, v)| (i, v.name.clone())).collect();
        let mut add = false;
        let mut delete = false;
        ui.row().w_fill().gap(8).items_center().children(|ui| {
            ui.select(&mut self.vocabulary_list, &lists)
                .w(170)
                .disabled(busy)
                .tooltip(tr!("Liste der Fachbegriffe, z. B. je Kunde oder Gesprächsart", "List of terms, e.g. one per customer or kind of conversation"));
            if let Some(list) = self.vocabularies.get_mut(self.vocabulary_list) {
                ui.text_input(&mut list.terms)
                    .placeholder(tr!("Namen und Fachbegriffe, z. B. Müller, Kubernetes, ISO 27001", "Names and terms, e.g. Miller, Kubernetes, ISO 27001"))
                    .w_fill()
                    .disabled(busy)
                    .tooltip(tr!("Whisper schreibt diese Wörter dann eher richtig", "Whisper then spells these words right more often"));
            }
            let new = ui.button("").icon(IconName::Plus).ghost().disabled(busy).tooltip(tr!("Neue Liste", "New list")).response();
            ui.popover(&new).children(|ui| {
                ui.column().w(240).gap(8).children(|ui| {
                    ui.text(tr!("Neue Liste", "New list")).font_weight(FontWeight::SEMIBOLD);
                    let name = ui.text_input(&mut self.new_list).placeholder(tr!("Name, z. B. Kunde A", "Name, e.g. Customer A")).autofocus().response();
                    let ok = ui.button(tr!("Anlegen", "Create")).primary().small().disabled(self.new_list.trim().is_empty()).clicked();
                    if (ok || name.submitted()) && !self.new_list.trim().is_empty() {
                        add = true;
                        ui.close_popover();
                    }
                });
            });
            delete = ui
                .button("")
                .icon(IconName::Trash)
                .ghost()
                .disabled(busy || self.vocabularies.len() < 2)
                .tooltip(tr!("Diese Liste löschen", "Delete this list"))
                .clicked();
        });
        if add {
            let name = std::mem::take(&mut self.new_list).trim().to_string();
            self.vocabularies.push(settings::Vocabulary { name, terms: String::new() });
            self.vocabulary_list = self.vocabularies.len() - 1;
        }
        if delete && self.vocabularies.len() > 1 {
            self.vocabularies.remove(self.vocabulary_list);
            self.vocabulary_list = self.vocabulary_list.saturating_sub(1);
        }
    }

    fn notify(&self, ui: &Ui<'_>) -> Notify {
        Notify { sender: self.sender.clone(), waker: ui.waker() }
    }

    fn handle_events(&mut self, ui: &mut Ui<'_>) {
        while let Ok(event) = self.events.try_recv() {
            match event {
                Event::Recorded(Ok(path)) => self.start_transcription(ui, path),
                Event::Recorded(Err(e)) => self.error = Some(tr!("Aufnahme: {e:#}", "Recording: {e:#}", e = e)),
                Event::Job(update) => self.apply(update),
                Event::Finished(result) => self.finish(ui, result),
                Event::VoiceRecorded(Ok(path)) => {
                    let name = self.voice_name.trim().to_string();
                    let notify = self.notify(ui);
                    self.learning = true;
                    std::thread::spawn(move || {
                        let result = voices::learn(&path).and_then(|sample| voices::add(&name, sample));
                        let _ = std::fs::remove_file(&path);
                        notify.send(Event::VoiceLearned(result));
                    });
                }
                Event::VoiceRecorded(Err(e)) => self.error = Some(tr!("Aufnahme: {e:#}", "Recording: {e:#}", e = e)),
                Event::VoiceLearned(result) => {
                    self.learning = false;
                    match result {
                        Ok(voice) => {
                            ui.toast(tr!("Stimme „{}“ gelernt ({})", "Voice “{}” learned ({})", voice.name, voice.extent()));
                            self.voice_name.clear();
                            self.voices = voices::load();
                        }
                        Err(e) => self.error = Some(tr!("Stimme lernen: {e:#}", "Learning the voice: {e:#}", e = e)),
                    }
                }
                Event::Retranscribed(id, range, result) => {
                    self.redoing = None;
                    match result {
                        Ok(new) if !new.is_empty() => {
                            if let Some(doc) = self.doc.as_mut().filter(|d| d.id == id) {
                                doc.replace_segments(range, new);
                                ui.toast(tr!("Stelle neu transkribiert", "Passage transcribed again"));
                            }
                        }
                        Ok(_) => {
                            ui.toast(tr!("Keine Sprache erkannt; die Stelle bleibt, wie sie war", "No speech recognized; the passage stays as it was"));
                        }
                        Err(e) => self.error = Some(tr!("Neu transkribieren: {e:#}", "Transcribing again: {e:#}", e = e)),
                    }
                }
                Event::Alternatives(segment, word, result) => {
                    if let Some(c) = self.correction.as_mut().filter(|c| c.segment == segment && c.word == word) {
                        c.loading = false;
                        match result {
                            Ok(found) => {
                                for a in found {
                                    let known = c.alternatives.iter().any(|x| x.eq_ignore_ascii_case(&a));
                                    if !known && !a.eq_ignore_ascii_case(c.original.trim_end_matches(['.', ',', '?', '!', ':', ';'])) {
                                        c.alternatives.push(a);
                                    }
                                }
                            }
                            Err(e) => log::line(format_args!("Vorschläge: {e:#}")),
                        }
                    }
                }
                Event::DictationRecorded(Ok(path)) => self.transcribe_dictation(ui, path),
                Event::DictationRecorded(Err(e)) => self.error = Some(tr!("Diktat: {e:#}", "Dictation: {e:#}", e = e)),
                Event::Dictated(result) => {
                    self.dictating = false;
                    match result {
                        Ok((_, text)) if text.trim().is_empty() => {
                            ui.toast(tr!("Diktat: nichts verstanden", "Dictation: nothing understood"));
                        }
                        Ok((heard, text)) => {
                            log::line(format_args!("Diktat: {} Zeichen", text.chars().count()));
                            if let Err(e) = dictation::remember(&heard, &text) {
                                log::line(format_args!("Diktatverlauf: {e:#}"));
                            }
                            let earlier = self.dictation_options.restore_clipboard.then(|| ui.clipboard_text()).flatten();
                            ui.copy_text(&text);
                            let (enter, notify) = (self.dictation_options.press_enter, self.notify(ui));
                            // Pasted after the clipboard holds the text; the earlier content
                            // comes back once the window in front has read it.
                            std::thread::spawn(move || {
                                std::thread::sleep(Duration::from_millis(150));
                                match paste::paste(enter) {
                                    Ok(()) => {
                                        if let Some(earlier) = earlier {
                                            std::thread::sleep(Duration::from_millis(800));
                                            notify.send(Event::RestoreClipboard(earlier));
                                        }
                                    }
                                    Err(e) => log::line(format_args!("Einfügen: {e:#}")),
                                }
                            });
                        }
                        Err(e) => self.error = Some(tr!("Diktat: {e:#}", "Dictation: {e:#}", e = e)),
                    }
                }
                Event::RestoreClipboard(earlier) => ui.copy_text(earlier),
                Event::Calendar(id, result, true) => {
                    let Some(doc) = self.doc.as_mut().filter(|d| d.id == id) else { continue };
                    match result {
                        Ok(events) => {
                            if let Some(event) = events.first() {
                                calendar_into(&mut doc.details, event);
                                doc.dirty = true;
                                let named = doc.name_invited(&self.voices);
                                if named.is_empty() {
                                    ui.toast(tr!("Aus dem Kalender: {}", "From the calendar: {}", event.title));
                                } else {
                                    ui.toast(tr!("Aus dem Kalender: {}; erkannt: {}", "From the calendar: {}; recognized: {}", event.title, named.join(", ")));
                                }
                            }
                        }
                        Err(e) => log::line(format_args!("Kalender: {e:#}")),
                    }
                }
                Event::Calendar(_, result, false) => {
                    self.calendar_choices = Some(result.map_err(|e| format!("{e:#}")));
                }
                Event::GpuInstall(f) => self.gpu_install = Some(f),
                Event::GpuInstalled(result) => {
                    self.gpu_install = None;
                    match result {
                        Ok(()) => {
                            ui.toast(tr!("GPU-Bibliotheken geladen; wirkt beim nächsten Start", "GPU libraries loaded; takes effect at the next start"));
                        }
                        Err(e) => {
                            self.gpu_speakers = false;
                            self.error = Some(tr!("GPU-Bibliotheken: {e:#}", "GPU libraries: {e:#}", e = e));
                        }
                    }
                }
                Event::AiStatus(id, status) => {
                    if self.doc.as_ref().is_some_and(|d| d.id == id) {
                        self.ai_status = Some(status);
                    }
                }
                Event::Summary(id, result) => {
                    self.ai_status = None;
                    self.summary_open = true;
                    match result {
                        Ok(summary) => match self.doc.as_mut().filter(|d| d.id == id) {
                            Some(doc) => {
                                doc.summary = Some(summary);
                                doc.dirty = true;
                            }
                            None => self.store_in_history(&id, |d| d.summary = Some(summary)),
                        },
                        Err(e) => self.error = Some(tr!("Zusammenfassung: {e:#}", "Summary: {e:#}", e = e)),
                    }
                }
                Event::Translated(id, result) => {
                    self.ai_status = None;
                    match result {
                        Ok(translation) => {
                            self.show_translation = true;
                            match self.doc.as_mut().filter(|d| d.id == id) {
                                Some(doc) => {
                                    doc.translation = Some(translation);
                                    doc.dirty = true;
                                }
                                None => self.store_in_history(&id, |d| d.translation = Some(translation)),
                            }
                        }
                        Err(e) => self.error = Some(tr!("Übersetzung: {e:#}", "Translation: {e:#}", e = e)),
                    }
                }
                Event::LiveSegment(id, segment) => {
                    if let Some(doc) = self.doc.as_mut().filter(|d| d.id == id && d.live) {
                        doc.duration = doc.duration.max(segment.end);
                        doc.segments.push(segment);
                    }
                }
                Event::AudioLoaded(id, result) => {
                    let Some(doc) = self.doc.as_mut().filter(|d| d.id == id) else { continue };
                    let from = self.pending_play.take();
                    doc.loading_audio = false;
                    match result {
                        Ok(audio) => {
                            doc.peaks = doc::peaks(&audio, doc::PEAKS);
                            doc.audio = Some(audio.clone());
                            if let Some(from) = from {
                                self.player = Some(Player::start(audio, from));
                            }
                        }
                        Err(e) => self.error = Some(tr!("Abspielen: {e:#}", "Playback: {e:#}", e = e)),
                    }
                }
                Event::Stored(id, result) => {
                    self.storing = false;
                    match result {
                        Ok(folder) => {
                            ui.toast(tr!("Abgelegt in {}", "Stored in {}", folder.display()));
                            // Remembered, so that the next time updates the same folder.
                            if let Some(doc) = self.doc.as_mut().filter(|d| d.id == id) {
                                doc.stored = Some(folder);
                                doc.dirty = true;
                            } else if let Ok(mut doc) = doc::load(&id) {
                                doc.stored = Some(folder);
                                let _ = doc::save(&doc);
                            }
                        }
                        Err(e) => self.error = Some(tr!("Ablegen: {e:#}", "Storing: {e:#}", e = e)),
                    }
                }
                Event::Download(fraction) => self.download = Some(fraction),
                Event::Downloaded(result) => {
                    self.download = None;
                    match result {
                        Ok(()) => {
                            ui.toast(tr!("Modell {} ist bereit", "Model {} is ready", self.model.label()));
                        }
                        Err(e) => self.error = Some(tr!("Download: {e:#}", "Download: {e:#}", e = e)),
                    }
                }
            }
        }
    }

    fn apply(&mut self, update: Update) {
        let (Some(busy), Some(doc)) = (&mut self.busy, &mut self.doc) else { return };
        match update {
            Update::Stage(stage) => busy.stage = stage,
            Update::Duration(seconds) => doc.duration = seconds,
            Update::Recognition(f) => busy.recognition = f,
            Update::Diarization(f) => {
                busy.diarization = Some(f);
                busy.diarization_started.get_or_insert_with(Instant::now);
            }
            Update::Matching(f) => busy.matching = Some(f),
            Update::Segment(segment) => doc.segments.push(segment),
        }
    }

    fn finish(&mut self, ui: &mut Ui<'_>, result: Result<Transcript>) {
        self.finish_one(ui, result);
        if self.busy.is_none() {
            if let Some(next) = self.queue.pop_front() {
                self.start_transcription(ui, next);
            }
        }
    }

    /// Transcribes `files` one after the other, starting now unless something runs.
    fn enqueue(&mut self, ui: &Ui<'_>, files: impl IntoIterator<Item = PathBuf>) {
        self.queue.extend(files);
        if self.busy.is_none() && self.recording.is_none() {
            if let Some(next) = self.queue.pop_front() {
                self.start_transcription(ui, next);
            }
        }
    }

    fn finish_one(&mut self, ui: &mut Ui<'_>, result: Result<Transcript>) {
        let busy = self.busy.take();
        let own_name = match self.own_name.trim() {
            "" => tr!("Ich", "Me").to_string(),
            name => name.to_string(),
        };
        let Some(doc) = &mut self.doc else { return };
        match result {
            Ok(transcript) => {
                doc.segments = transcript.segments;
                doc.embeddings = transcript.embeddings;
                doc.names = (0..transcript.speakers)
                    .map(|i| match transcript.recognized.get(i) {
                        _ if transcript.own == Some(i) => own_name.clone(),
                        Some(Some((name, _))) => name.clone(),
                        _ => tr!("Sprecher {}", "Speaker {}", i + 1),
                    })
                    .collect();
                doc.recognized = transcript.recognized;
                doc.dirty = true;
                self.load_audio(ui);
                let Some(doc) = &mut self.doc else { return };
                doc.finished = true;
                self.notice = transcript
                    .speaker_error
                    .map(|e| tr!("Sprecher konnten nicht getrennt werden: {e}", "Speakers could not be told apart: {e}", e = e));
                if doc.segments.is_empty() {
                    ui.toast(tr!("Keine Sprache erkannt", "No speech recognized"));
                } else {
                    let seconds = busy.map_or(0, |b| b.started.elapsed().as_secs());
                    ui.toast(tr!(
                        "Fertig: {} Audio in {} transkribiert",
                        "Done: {} of audio transcribed in {}",
                        clock(doc.duration),
                        clock(seconds as f32)
                    ));
                }
                // The meeting in the calendar gives its details, unless they were entered already.
                let lookup = doc.began().filter(|_| !self.calendar.trim().is_empty() && doc.details.title.trim().is_empty());
                let id = doc.id.clone();
                if let Some(began) = lookup {
                    self.look_up_calendar(ui, id, began, true);
                }
                let Some(doc) = &mut self.doc else { return };
                // A recording keeps its transcript beside it.
                if doc.source.starts_with(data_dir().join("aufnahmen")) && !doc.segments.is_empty() {
                    let _ = std::fs::write(doc.source.with_extension("txt"), doc.export("txt"));
                }
            }
            Err(e) => {
                doc.finished = true;
                if busy.is_some_and(|b| b.cancel.load(Ordering::Relaxed)) {
                    ui.toast(tr!("Transkription abgebrochen", "Transcription cancelled"));
                } else {
                    self.error = Some(format!("{}: {e:#}", file_name(&doc.source)));
                }
            }
        }
    }

    fn start_download(&mut self, ui: &Ui<'_>) {
        let notify = self.notify(ui);
        let model = self.model;
        self.download = Some(0.0);
        std::thread::spawn(move || {
            let progress = notify.clone();
            let result = model.download(|f| progress.send(Event::Download(f)));
            notify.send(Event::Downloaded(result));
        });
    }

    fn start_recording(&mut self, ui: &Ui<'_>) {
        let name = chrono::Local::now().format("aufnahme-%Y-%m-%d-%H%M%S.wav").to_string();
        let path = data_dir().join("aufnahmen").join(name);
        let notify = self.notify(ui);
        self.error = None;
        self.levels.clear();
        let recording = Recording::start_with(path.clone(), self.system_audio, move |r| notify.send(Event::Recorded(r)));
        self.system_warned = false;
        log::line(format_args!("Aufnahme gestartet: {}{}", path.display(), if self.system_audio { ", mit Ton des Rechners" } else { "" }));
        if self.sounds {
            player::chime(true);
        }
        // A live preview in the transcript area while recording.
        self.close_doc();
        let mut doc = Doc::new(path);
        doc.live = true;
        let id = doc.id.clone();
        self.doc = Some(doc);
        if self.model.is_downloaded() {
            let stop = Arc::new(AtomicBool::new(false));
            let (shared, engine, model, notify) =
                (recording.shared(), self.engine.clone(), self.model, self.notify(ui));
            let decode = Decode {
                language: (self.language != "auto").then_some(self.language),
                vocabulary: self.terms(),
                skip_silence: false,
                translate: false,
            };
            let thread_stop = stop.clone();
            std::thread::spawn(move || {
                live::run(shared, thread_stop, engine, model, decode, |s| {
                    notify.send(Event::LiveSegment(id.clone(), s))
                });
            });
            self.live_stop = Some(stop);
        }
        self.recording = Some(recording);
    }

    fn stop_recording(&mut self) {
        if let Some(recording) = self.recording.take() {
            recording.stop();
            log::line("Aufnahme beendet");
            if self.sounds {
                player::chime(false);
            }
        }
        if let Some(stop) = self.live_stop.take() {
            stop.store(true, Ordering::Relaxed);
        }
    }

    fn start_transcription(&mut self, ui: &Ui<'_>, file: PathBuf) {
        if !self.model.is_downloaded() {
            self.error = Some(tr!(
                "Das Modell {} fehlt; bitte zuerst herunterladen. Die Datei liegt unter {}",
                "The model {} is missing; please download it first. The file is at {}",
                self.model.label(),
                file.display()
            ));
            return;
        }
        log::line(format_args!("Transkription: {} mit {}", file.display(), self.model.name));
        let cancel = Arc::new(AtomicBool::new(false));
        let settings = Settings {
            model: self.model,
            decode: Decode {
                language: (self.language != "auto").then_some(self.language),
                vocabulary: self.terms(),
                skip_silence: self.skip_silence,
                translate: std::mem::take(&mut self.translate_next),
            },
            speakers: self.speakers,
        };
        let notify = self.notify(ui);
        let engine = self.engine.clone();
        let path = file.clone();
        let job_cancel = cancel.clone();
        std::thread::spawn(move || {
            let updates = notify.clone();
            let send = move |u| updates.send(Event::Job(u));
            let result = pipeline::run(&path, settings, &engine, &job_cancel, send);
            notify.send(Event::Finished(result));
        });
        self.error = None;
        self.notice = None;
        self.busy = Some(Busy {
            stage: tr!("Wird vorbereitet…", "Preparing…"),
            recognition: 0.0,
            diarization: (self.speakers != Speakers::Off).then_some(0.0),
            matching: None,
            diarization_started: None,
            started: Instant::now(),
            cancel,
        });
        self.close_doc();
        self.doc = Some(Doc::new(file));
    }

    fn header(&mut self, ui: &mut Ui<'_>) {
        let locked = self.busy.is_some() || self.download.is_some() || self.recording.is_some();
        let models: Vec<(Model, String)> = transcribe::models()
            .iter()
            .map(|m| {
                let mark = if m.is_downloaded() { "" } else { "  ↓" };
                (*m, format!("{}{mark}", m.label()))
            })
            .collect();
        let busy = self.busy.is_some();
        let recording = self.recording.is_some();
        let mut record = false;
        ui.row().w_fill().gap(8).items_center().children(|ui| {
            if !recording {
                record = ui
                    .button(tr!("Aufnehmen", "Record"))
                    .icon(IconName::Mic)
                    .primary()
                    .disabled(busy)
                    .tooltip(tr!("Aufnahme starten (Strg+R)", "Start recording (Ctrl+R)"))
                    .clicked();
                let (icon, tip) = if self.system_audio {
                    (IconName::VolumeHigh, tr!("Nimmt auch den Ton des Rechners auf, für Online-Meetings: an", "Also records the computer's sound, for online meetings: on"))
                } else {
                    (IconName::VolumeOff, tr!("Nimmt auch den Ton des Rechners auf, für Online-Meetings: aus", "Also records the computer's sound, for online meetings: off"))
                };
                let toggle = ui.button("").icon(icon).disabled(busy).tooltip(tip);
                let toggle = if self.system_audio { toggle.outline() } else { toggle.ghost() };
                if toggle.clicked() {
                    self.system_audio = !self.system_audio;
                }
            }
            let open = ui
                .button(tr!("Öffnen…", "Open…"))
                .icon(IconName::FileAudio)
                .outline()
                .disabled(recording)
                .tooltip(tr!("Audio- oder Videodateien transkribieren, auch mehrere (Strg+O)", "Transcribe audio or video files, several at once too (Ctrl+O)"));
            if open.clicked() {
                ui.show_file_dialog("open", FileDialog::open_files().filter(tr!("Audio und Video", "Audio and video"), &AUDIO_EXTENSIONS));
            }
            let list = self.vocabularies.get(self.vocabulary_list).map_or(String::new(), |v| v.name.clone());
            let terms = ui
                .button(tr!("Fachbegriffe: {list}", "Terms: {list}", list = list))
                .icon(IconName::Text)
                .ghost()
                .tooltip(tr!("Namen und Begriffe, die Whisper richtig schreiben soll", "Names and terms Whisper should spell right"))
                .response();
            ui.popover(&terms).children(|ui| {
                ui.column().w(560).gap(10).children(|ui| {
                    ui.text(tr!("Fachbegriffe", "Terms")).font_weight(FontWeight::SEMIBOLD);
                    ui.text(tr!("Whisper schreibt diese Namen und Begriffe dann eher richtig. Eine Liste je Kunde oder Gesprächsart.", "Whisper then spells these names and terms right more often. One list per customer or kind of conversation."))
                        .muted()
                        .text_sm();
                    self.vocabulary(ui, busy);
                });
            });
            if ui.button(tr!("Stimmen ({})", "Voices ({})", self.voices.len())).icon(IconName::Users).ghost().clicked() {
                ui.open_dialog("voices");
            }
            ui.spacer();
            ui.select(&mut self.language, &languages()).w(140).disabled(busy).tooltip(tr!("Sprache des Gesprächs", "Language of the conversation"));
            ui.select(&mut self.speakers, &speaker_modes())
                .w(150)
                .disabled(busy)
                .tooltip(tr!("Personenzahl vorgeben, wenn bekannt: das trennt deutlich besser", "Set the number of people if known: speakers are told apart much better"));
            if ui.button("").icon(IconName::Settings).outline().tooltip(tr!("Einstellungen", "Settings")).clicked() {
                ui.open_dialog("settings");
            }
        });
        let shortcut_record = ui.shortcut_pressed(Shortcut::command('r'));
        if ui.shortcut_pressed(Shortcut::command('o')) && !recording {
            ui.show_file_dialog("open", FileDialog::open_files().filter(tr!("Audio und Video", "Audio and video"), &AUDIO_EXTENSIONS));
        }
        if (record || shortcut_record) && !recording && !busy {
            self.start_recording(ui);
        } else if shortcut_record && recording {
            self.stop_recording();
        }
        if ui.files_hovering() {
            ui.row().w_fill().p(16).gap(10).items_center().justify_center().rounded_md().bg_muted().children(|ui| {
                ui.icon(IconName::Upload);
                ui.text(tr!("Loslassen, um die Dateien zu transkribieren", "Drop to transcribe the files")).font_weight(FontWeight::MEDIUM);
            });
        }
        let mut appearance_changed = false;
        let mut interface_changed = false;
        let mut open_history = false;
        let mut gpu_download = false;
        ui.dialog("settings").title(tr!("Einstellungen", "Settings")).children(|ui| {
            ui.column().w(440).gap(16).children(|ui| {
                ui.field("Sprache / Language").children(|ui| {
                    interface_changed = ui.select(&mut self.interface, &lang::CHOICES).w_fill().changed();
                });
                ui.field(tr!("Modell", "Model"))
                    .description(tr!("Größere Modelle sind genauer und langsamer; ↓ wird beim ersten Mal geladen.", "Larger models are more accurate and slower; ↓ is downloaded on first use."))
                    .children(|ui| {
                        ui.select(&mut self.model, &models).w_fill().disabled(locked);
                    });
                let folder = data_dir().join("models");
                ui.field(tr!("Eigene Modelle und Installation ohne Internet", "Own models and installing without internet"))
                    .description(tr!(
                        "Whisper-Modelle (ggml-*.bin) in {} ablegen; sie erscheinen danach in der Auswahl. Ohne Internet die Dateien von einem anderen Rechner dorthin kopieren.",
                        "Put Whisper models (ggml-*.bin) into {}; they then appear in the list. Without internet, copy the files there from another computer.",
                        folder.display()
                    ))
                    .children(|ui| {
                        if ui.button(tr!("Ordner öffnen", "Open folder")).icon(IconName::FolderOpen).outline().small().clicked() {
                            let _ = std::fs::create_dir_all(&folder);
                            platform::open(&folder);
                        }
                    });
                ui.field(tr!("Cloud-Ordner", "Cloud folder"))
                    .description(tr!("„Ablegen“ legt hier je Besprechung einen Ordner an: Protokoll als Word-Datei, Aufnahme und Transkript. Ein Ordner, den ein Sync-Programm mit der Cloud abgleicht, z. B. rclone mount für Google Drive oder der Nextcloud-Client.", "“Store” puts a folder per meeting here: the minutes as a Word file, the recording and the transcript. A folder a sync program keeps in step with the cloud, e.g. rclone mount for Google Drive or the Nextcloud client."))
                    .children(|ui| {
                        ui.row().w_fill().gap(8).items_center().children(|ui| {
                            if ui.button(tr!("Wählen…", "Choose…")).icon(IconName::FolderOpen).outline().small().clicked() {
                                ui.show_file_dialog("cloud", FileDialog::open_folder().title(tr!("Cloud-Ordner wählen", "Choose the cloud folder")));
                            }
                            let shown = if self.cloud_dir.is_empty() { tr!("nicht gewählt", "not chosen") } else { self.cloud_dir.as_str() };
                            ui.text(shown).muted().text_sm();
                        });
                    });
                ui.field(tr!("Dein Name", "Your name"))
                    .description(tr!("Bei Online-Meetings mit dem Ton des Rechners erkennt die App deine Stimme am Mikrofon und gibt ihr diesen Namen.", "In online meetings recorded with the computer's sound, the app knows your voice by the microphone and gives it this name."))
                    .children(|ui| {
                        ui.text_input(&mut self.own_name).placeholder(tr!("Ich", "Me")).w_fill();
                    });
                ui.field(tr!("Kalender", "Calendar"))
                    .description(tr!("iCal-Adresse oder .ics-Datei: Der Termin zur Zeit einer Aufnahme gibt ihr Titel, Ort und die Eingeladenen. Google Kalender: Einstellungen → Kalender → „Privatadresse im iCal-Format“. Nur dafür fragt die App diese Adresse ab.", "iCal address or .ics file: the event at the time of a recording gives it a title, place and the people invited. Google Calendar: Settings → your calendar → \"Secret address in iCal format\". The app contacts this address for nothing else."))
                    .children(|ui| {
                        ui.text_input(&mut self.calendar).placeholder("https://calendar.google.com/calendar/ical/…/basic.ics").password().w_fill();
                    });
                ui.switch(&mut self.sounds, tr!("Ton bei Start und Stopp der Aufnahme", "Sound when a recording starts and stops"));
                ui.switch(&mut self.export_unsure, tr!("Unsicherheiten im Export markieren", "Mark uncertainties in exports"))
                    .tooltip(tr!("Unsichere Wörter, Sprecher und Überlappungen in Text, Markdown, Word und PDF", "Unsure words, speakers and overlaps in text, Markdown, Word and PDF"));
                ui.field(tr!("Diktieren", "Dictation"))
                    .description(tr!("Eine Taste für transcriber --toggle-dictation festlegen (KDE: Systemeinstellungen → Kurzbefehle → Befehl hinzufügen). Erster Druck: sprechen; zweiter: Text wird ins aktive Fenster eingefügt, vorher so überarbeitet, wie hier eingestellt. Jedes Diktat bleibt im Verlauf.", "Bind a key to transcriber --toggle-dictation (KDE: System Settings → Shortcuts → Add Command). First press: speak; second: the text is pasted into the active window, revised first as set here. Every dictation stays in the history."))
                    .children(|ui| {
                        let options = &mut self.dictation_options;
                        ui.switch(&mut options.remove_fillers, tr!("Füllwörter entfernen (äh, ähm, uh, um …)", "Remove filler words (äh, uh, um …)"));
                        if options.remove_fillers {
                            ui.text_input(&mut options.filler_words)
                                .placeholder(tr!("Eigene Füllwörter, durch Kommas getrennt (optional)", "Own filler words, separated by commas (optional)"))
                                .w_fill();
                        }
                        ui.switch(&mut options.correct_terms, tr!("Fachbegriffe aus der Liste richtig schreiben", "Spell terms from the list right"))
                            .tooltip(tr!("Ein Wort, das einem Begriff der Liste sehr ähnelt, wird durch ihn ersetzt", "A word very close to a term of the list is replaced by it"));
                        let templates = dictation::templates();
                        let mut template = templates.iter().find(|(k, _)| *k == options.template).map_or("", |t| t.0);
                        ui.row().w_fill().gap(8).items_center().children(|ui| {
                            ui.text(tr!("Mit dem Sprachmodell", "With the language model")).text_sm();
                            if ui.select(&mut template, &templates).w(200).changed() {
                                options.template = template.to_string();
                            }
                        });
                        if options.template == "custom" {
                            ui.text_input(&mut options.custom_prompt)
                                .placeholder(tr!("Anweisung, z. B. „Schreib es als freundliche Slack-Nachricht.“", "Instructions, e.g. \"Write it as a friendly Slack message.\""))
                                .multiline(2)
                                .w_fill();
                        }
                        ui.switch(&mut options.restore_clipboard, tr!("Zwischenablage danach wiederherstellen", "Restore the clipboard afterwards"));
                        ui.switch(&mut options.append_space, tr!("Leerzeichen anhängen", "Append a space"));
                        ui.switch(&mut options.press_enter, tr!("Danach Enter drücken (z. B. zum Absenden im Chat)", "Press Enter afterwards (e.g. to send in a chat)"));
                        ui.text_input(&mut self.dictation_hook).placeholder(tr!("Eigener Befehl danach, z. B. ~/bin/aufraeumen.sh (optional)", "Own command afterwards, e.g. ~/bin/cleanup.sh (optional)")).w_fill();
                        if ui.button(tr!("Verlauf der Diktate", "Dictation history")).icon(IconName::Text).outline().small().clicked() {
                            open_history = true;
                        }
                    });
                let unload = [
                    (0u32, tr!("Nie", "Never")),
                    (5, tr!("Nach 5 Minuten", "After 5 minutes")),
                    (10, tr!("Nach 10 Minuten", "After 10 minutes")),
                    (30, tr!("Nach 30 Minuten", "After 30 minutes")),
                    (60, tr!("Nach einer Stunde", "After an hour")),
                ];
                ui.field(tr!("Modelle aus dem Speicher nehmen", "Free the models' memory"))
                    .description(tr!("Whisper und das lokale Sprachmodell geben Arbeits- und Grafikspeicher frei, wenn sie so lange nicht gebraucht wurden; beim nächsten Mal werden sie neu geladen.", "Whisper and the local language model free their memory, on the graphics card too, when unused for this long; they are loaded again next time."))
                    .children(|ui| {
                        ui.select(&mut self.unload_minutes, &unload).w_fill();
                    });
                ui.row().gap(8).items_center().children(|ui| {
                    if ui.button(tr!("Debug-Protokoll öffnen", "Open debug log")).icon(IconName::Text).outline().small().clicked() {
                        log::line("Protokoll geöffnet");
                        platform::open(&log::path());
                    }
                    ui.text(log::path().display()).muted().text_sm();
                });
                ui.switch(&mut self.skip_silence, tr!("Stille überspringen", "Skip silence"))
                    .disabled(self.busy.is_some())
                    .tooltip(tr!("Pausen vorher herausschneiden: schneller, weniger erfundener Text", "Cut out pauses first: faster, less made-up text"));
                ui.field(tr!("Darstellung", "Appearance")).children(|ui| {
                    appearance_changed = ui.select(&mut self.appearance, &appearances()).w_fill().changed();
                });
                let providers = [
                    (llm::Provider::Local, tr!("Lokal auf der Grafikkarte", "Locally on the graphics card")),
                    (llm::Provider::Claude, "Claude (Anthropic)"),
                ];
                let note = match self.llm {
                    llm::Provider::Local => tr!(
                        "Alles bleibt auf dem Rechner. Beim ersten Mal werden etwa {} GB geladen.",
                        "Everything stays on this computer. The first time loads about {} GB.",
                        decimal(llm::LOCAL_DOWNLOAD_GB)
                    ),
                    llm::Provider::Claude => tr!("Genauer; der Transkripttext wird dafür an Anthropic gesendet.", "More accurate; the transcript text is sent to Anthropic for it.").into(),
                };
                ui.field(tr!("Sprachmodell für Zusammenfassung und Übersetzung", "Language model for summary and translation")).description(note).children(|ui| {
                    ui.select(&mut self.llm, &providers).w_fill();
                });
                // The NVIDIA libraries are Linux builds.
                if gpu::SUPPORTED {
                    let note = if gpu::active() {
                        tr!("Aktiv: Die Sprecher werden auf der Grafikkarte erkannt (CUDA).", "Active: speakers are recognized on the graphics card (CUDA).").to_string()
                    } else {
                        tr!(
                            "Etwa 1,5× schneller. Lädt einmalig rund {} GB NVIDIA-Bibliotheken ({} GB auf der Platte); wirkt nach einem Neustart.",
                            "About 1.5× faster. Downloads about {} GB of NVIDIA libraries once ({} GB on disk); takes effect after a restart.",
                            decimal(gpu::DOWNLOAD_GB),
                            decimal(gpu::DISK_GB)
                        )
                    };
                    ui.field(tr!("Sprechererkennung", "Speaker recognition")).description(note).children(|ui| {
                        let switched = ui
                            .switch(&mut self.gpu_speakers, tr!("Auf der Grafikkarte (NVIDIA)", "On the graphics card (NVIDIA)"))
                            .disabled(self.gpu_install.is_some())
                            .changed();
                        if switched && self.gpu_speakers && !gpu::installed() {
                            gpu_download = true;
                        }
                        if let Some(f) = self.gpu_install {
                            ui.progress(f as f64).w_fill();
                        }
                    });
                }
                if self.llm == llm::Provider::Claude {
                    ui.field("API-Key")
                        .description(tr!("Leer lassen, um ANTHROPIC_API_KEY zu verwenden. Wird in einstellungen.json gespeichert.", "Leave empty to use ANTHROPIC_API_KEY. Kept in einstellungen.json."))
                        .children(|ui| {
                            ui.text_input(&mut self.api_key).placeholder("sk-ant-…").password().w_fill();
                        });
                }
            });
        });
        self.unload_after.store(self.unload_minutes, Ordering::Relaxed);
        if open_history {
            self.dictation_history = Some(dictation::history());
            ui.close_dialog("settings");
            ui.open_dialog("dictations");
        }
        self.dictation_history_dialog(ui);
        if gpu_download {
            let notify = self.notify(ui);
            self.gpu_install = Some(0.0);
            std::thread::spawn(move || {
                let progress = notify.clone();
                let result = gpu::install(|f| progress.send(Event::GpuInstall(f)));
                notify.send(Event::GpuInstalled(result));
            });
        }
        if interface_changed {
            lang::set(self.interface);
            ui.set_locale(lang::locale());
        }
        if appearance_changed || !self.appearance_applied {
            ui.set_appearance(self.appearance);
            self.appearance_applied = true;
        }
    }

    fn model_notice(&mut self, ui: &mut Ui<'_>) {
        if self.model.is_downloaded() {
            return;
        }
        ui.card().w_fill().p(16).gap(10).children(|ui| {
            ui.text(tr!(
                "Das Modell „{}“ (≈ {} MB) ist noch nicht heruntergeladen.",
                "The model “{}” (≈ {} MB) is not downloaded yet.",
                self.model.label(), self.model.size_mb
            ));
            match self.download {
                Some(fraction) => {
                    ui.row().w_fill().gap(12).items_center().children(|ui| {
                        ui.progress(fraction as f64).w_fill();
                        ui.text(percent(fraction)).muted().mono();
                    });
                }
                None => {
                    if ui.button(tr!("Herunterladen", "Download")).icon(IconName::Download).primary().clicked() {
                        self.start_download(ui);
                    }
                }
            }
        });
    }

    fn controls(&mut self, ui: &mut Ui<'_>) {
        if let Some(recording) = &self.recording {
            if !self.system_warned && let Some(e) = recording.system_error() {
                self.system_warned = true;
                log::line(format_args!("Ton des Rechners: {e}"));
                self.notice = Some(e);
            }
            if self.level_sampled.elapsed() >= Duration::from_millis(60) {
                self.level_sampled = Instant::now();
                self.levels.push_back(recording.level());
                while self.levels.len() > 48 {
                    self.levels.pop_front();
                }
            }
            ui.request_repaint_after(Duration::from_millis(60));
        }
        if self.recording.is_some() {
            self.recording_view(ui);
            return;
        }
        if self.dictation.is_some() || self.dictating {
            ui.request_repaint_after(Duration::from_millis(200));
            let mut stop = false;
            ui.row().w_fill().p(12).gap(10).items_center().rounded_md().bg_muted().children(|ui| {
                ui.spinner();
                ui.text(if self.dictating { tr!("Diktat wird geschrieben…", "Writing the dictation…") } else { tr!("Diktat läuft – nochmal die Diktiertaste drücken", "Dictating – press the dictation key again") });
                ui.spacer();
                if self.dictation.is_some() {
                    stop = ui.button(tr!("Fertig", "Done")).icon(IconName::Stop).outline().small().clicked();
                }
            });
            if stop {
                self.toggle_dictation(ui);
            }
        }
        if let Some(paths) = ui.file_dialog_result("open").map(<[PathBuf]>::to_vec) {
            self.enqueue(ui, paths);
        }
        if let Some(outcome) = ui.file_dialog_outcome("cloud") {
            if let cpui::FileDialogOutcome::Chosen([folder, ..]) = outcome {
                self.cloud_dir = folder.display().to_string();
                if self.store_when_chosen {
                    self.store(ui);
                }
            }
            self.store_when_chosen = false;
        }

        if let Some(busy) = &self.busy {
            ui.request_repaint_after(Duration::from_secs(1));
            let elapsed = busy.started.elapsed().as_secs_f32();
            let remaining = busy.remaining();
            let mut cancelled = false;
            let mut clear_queue = false;
            ui.card().w_fill().p(16).gap(10).children(|ui| {
                ui.row().w_fill().gap(12).items_center().children(|ui| {
                    ui.spinner();
                    ui.text(busy.stage).font_weight(FontWeight::SEMIBOLD);
                    ui.spacer();
                    let mut status = tr!("{} vergangen", "{} elapsed", clock(elapsed));
                    if let Some(r) = remaining {
                        status.push_str(&tr!(" · noch ca. {}", " · about {} left", clock(r)));
                    }
                    ui.text(status).muted().text_sm();
                    cancelled = ui.button(tr!("Abbrechen", "Cancel")).ghost().small().clicked();
                });
                progress_line(ui, "Text", busy.recognition, None);
                if let Some(d) = busy.diarization {
                    let searching = busy.diarization_started.is_none();
                    progress_line(ui, tr!("Sprecher", "Speakers"), d, searching.then_some(tr!("Sprachabschnitte werden gesucht…", "Looking for speech…")));
                }
                if let Some(m) = busy.matching {
                    progress_line(ui, tr!("Abgleich", "Matching"), m, None);
                }
                if !self.queue.is_empty() {
                    ui.row().w_fill().gap(8).items_center().children(|ui| {
                        let names: Vec<String> = self.queue.iter().map(|p| file_name(p)).collect();
                        let n = self.queue.len();
                        let label = if n == 1 { tr!("Danach noch 1 Datei", "1 more file after this").to_string() } else { tr!("Danach noch {n} Dateien", "{n} more files after this", n = n) };
                        ui.text(label).muted().text_sm().tooltip(names.join("\n"));
                        ui.spacer();
                        if ui.button(tr!("Warteschlange leeren", "Clear the queue")).ghost().small().clicked() {
                            clear_queue = true;
                        }
                    });
                }
            });
            if cancelled {
                busy.cancel.store(true, Ordering::Relaxed);
            }
            if clear_queue || cancelled {
                self.queue.clear();
            }
        }

        if let Some(error) = &self.error {
            if ui.alert(error).danger().closable().closed() {
                self.error = None;
            }
        }
        if let Some(notice) = &self.notice {
            if ui.alert(notice).warning().closable().closed() {
                self.notice = None;
            }
        }
    }

    fn transcript(&mut self, ui: &mut Ui<'_>) {
        if self.doc.is_none() {
            let (mut record, mut open) = (false, false);
            let blocked = self.busy.is_some() || self.recording.is_some();
            ui.column().fill().items_center().justify_center().children(|ui| {
                ui.empty(tr!("Kein Transkript geöffnet", "No transcript open"))
                    .icon(IconName::Mic)
                    .description(tr!("Nimm ein Gespräch auf oder öffne Audio- und Videodateien. Fertige Transkripte stehen links im Verlauf.", "Record a conversation or open audio and video files. Finished transcripts are in the history on the left."))
                    .children(|ui| {
                        ui.column().items_center().gap(12).children(|ui| {
                            ui.row().gap(10).children(|ui| {
                                record = ui.button(tr!("Aufnahme starten", "Start recording")).icon(IconName::Mic).primary().large().disabled(blocked).clicked();
                                open = ui.button(tr!("Dateien öffnen…", "Open files…")).icon(IconName::FileAudio).outline().large().clicked();
                            });
                            ui.text(tr!("oder Dateien ins Fenster ziehen · Strg+R nimmt auf · Strg+O öffnet", "or drop files into the window · Ctrl+R records · Ctrl+O opens")).muted().text_sm();
                        });
                    });
            });
            if record && !blocked {
                self.start_recording(ui);
            }
            if open {
                ui.show_file_dialog("open", FileDialog::open_files().filter(tr!("Audio und Video", "Audio and video"), &AUDIO_EXTENSIONS));
            }
            return;
        }
        if ui.shortcut_pressed(Shortcut::command('f')) {
            self.focus_search = true;
        }
        let mut close = false;
        let mut export = false;
        let mut store = false;
        let mut copy = false;
        let mut merge: Option<(usize, usize)> = None;
        let mut reassign: Option<(std::ops::Range<usize>, usize)> = None;
        let mut save_voice: Option<usize> = None;
        let mut play_from: Option<f32> = None;
        let mut start_edit: Option<(usize, String)> = None;
        let mut finish_edit: Option<bool> = None;
        let mut step_search: Option<isize> = None;

        let doc = self.doc.as_mut().unwrap();
        let paragraphs = doc.paragraphs();
        let query = self.search.trim().to_lowercase();
        let hits: Vec<usize> = if query.chars().count() >= 2 {
            (0..paragraphs.len())
                .filter(|&i| doc.text_of(&paragraphs[i]).to_lowercase().contains(&query))
                .collect()
        } else {
            Vec::new()
        };
        let playing_at = self.player.as_ref().map(|p| p.position());
        let playing = playing_at.and_then(|t| Doc::paragraph_at(&paragraphs, t));
        // Follow the playback from paragraph to paragraph.
        if playing.is_some() && playing != self.followed {
            self.scroll_to = playing;
        }
        self.followed = playing;

        let search = &mut self.search;
        let focus_search = std::mem::take(&mut self.focus_search);
        let editing = &mut self.editing;
        let hit = &mut self.hit;
        let mut scroll_to = self.scroll_to.take();
        let loading_audio = self.pending_play.is_some();
        let scrub = &mut self.scrub;
        let mut seek: Option<f32> = None;
        let ai_status = self.ai_status.as_deref();
        let show_translation = &mut self.show_translation;
        let mut ai_action: Option<Ai> = None;
        let mut close_summary = false;
        let mut clicked_word: Option<WordClick> = None;
        let mut add_speaker: Option<std::ops::Range<usize>> = None;
        let mut redo: Option<(std::ops::Range<usize>, Model)> = None;
        let redoing = self.redoing;
        let downloaded: Vec<Model> = transcribe::models().into_iter().filter(Model::is_downloaded).collect();
        let mut open_details = false;
        let summary_open = &mut self.summary_open;
        let paused_at = self.paused_at;
        let mut playback: Option<Playback> = None;
        ui.card().w_fill().fill().p(0).children(|ui| {
            ui.row().w_fill().px(20).py(14).gap(12).items_center().children(|ui| {
                ui.column().w_fill().gap(2).children(|ui| {
                    ui.row().w_fill().gap(4).items_center().children(|ui| {
                        ui.heading(doc.title()).truncate();
                        if doc.finished {
                            let edit = ui.button("").icon(IconName::Edit).ghost().small().tooltip(tr!("Name und Details", "Name and details"));
                            if edit.clicked() {
                                open_details = true;
                            }
                        }
                    });
                    let mut meta = clock(doc.duration);
                    if !doc.names.is_empty() {
                        meta.push_str(&tr!(" · {} Sprecher", " · {} speakers", doc.names.len()));
                    }
                    if !doc.finished {
                        meta.push_str(tr!(" · läuft", " · running"));
                    }
                    ui.text(meta).muted().text_sm();
                });
                let input = ui
                    .text_input(search)
                    .placeholder(tr!("Suchen (Strg+F)", "Search (Ctrl+F)"))
                    .w(180)
                    .response();
                if focus_search {
                    ui.focus(&input);
                }
                if input.submitted() {
                    step_search = Some(1);
                }
                if !hits.is_empty() {
                    ui.text(format_args!("{}/{}", (*hit).min(hits.len() - 1) + 1, hits.len()))
                        .muted()
                        .text_sm();
                    if ui.button("").icon(IconName::ChevronUp).ghost().small().tooltip(tr!("Vorheriger Treffer", "Previous match")).clicked() {
                        step_search = Some(-1);
                    }
                    if ui.button("").icon(IconName::ChevronDown).ghost().small().tooltip(tr!("Nächster Treffer", "Next match")).clicked() {
                        step_search = Some(1);
                    }
                } else if !query.is_empty() && query.chars().count() >= 2 {
                    ui.text(tr!("keine Treffer", "no matches")).muted().text_sm();
                }
                let empty = doc.segments.is_empty() || !doc.finished;
                if let Some(status) = ai_status {
                    ui.spinner();
                    ui.text(status).muted().text_sm();
                }
                let ai = ui
                    .button(tr!("KI", "AI"))
                    .icon(IconName::Sparkle)
                    .outline()
                    .disabled(empty || ai_status.is_some())
                    .tooltip(tr!("Zusammenfassung und Übersetzung", "Summary and translation"))
                    .response();
                ui.dropdown_menu(&ai).children(|ui| {
                    if ui.menu_item(tr!("Zusammenfassen", "Summarize")).icon(IconName::Text).clicked() {
                        ai_action = Some(Ai::Summarize);
                    }
                    ui.submenu(tr!("Übersetzen", "Translate")).children(|ui| {
                        for (language, de, en) in TARGET_LANGUAGES {
                            if ui.menu_item(if lang::english() { en } else { de }).clicked() {
                                ai_action = Some(Ai::Translate(language));
                            }
                        }
                        ui.menu_separator();
                        if ui.menu_item(tr!("Englisch über Whisper (neu transkribieren)", "English through Whisper (transcribe again)")).clicked() {
                            ai_action = Some(Ai::WhisperEnglish);
                        }
                    });
                    if doc.translation.is_some() {
                        let label = if *show_translation { tr!("Original zeigen", "Show original") } else { tr!("Übersetzung zeigen", "Show translation") };
                        if ui.menu_item(label).icon(IconName::Globe).clicked() {
                            *show_translation = !*show_translation;
                        }
                    }
                });
                let stats = ui
                    .button("")
                    .icon(IconName::Percent)
                    .outline()
                    .disabled(empty || doc.names.is_empty())
                    .tooltip(tr!("Gesprächsstatistik", "Conversation statistics"));
                if stats.clicked() {
                    ui.open_dialog("stats");
                }
                copy = ui.button("").icon(IconName::Copy).outline().disabled(empty).tooltip(tr!("Kopieren", "Copy")).clicked();
                export = ui.button(tr!("Exportieren…", "Export…")).icon(IconName::Save).outline().disabled(empty).clicked();
                let into = if self.cloud_dir.is_empty() {
                    tr!("In der Cloud ablegen (erst den Cloud-Ordner wählen)", "Store in the cloud (choose the cloud folder first)").to_string()
                } else {
                    tr!("In der Cloud ablegen: Protokoll, Aufnahme und Transkript nach {}", "Store in the cloud: minutes, recording and transcript into {}", self.cloud_dir)
                };
                store = ui
                    .button("")
                    .icon(IconName::Upload)
                    .outline()
                    .disabled(empty || !doc.finished || self.storing)
                    .tooltip(into)
                    .clicked();
                close = ui
                    .button("")
                    .icon(IconName::Close)
                    .ghost()
                    .disabled(!doc.finished)
                    .tooltip(tr!("Schließen", "Close"))
                    .clicked();
            });
            if !doc.names.is_empty() {
                let time = doc.speaking_time();
                let others: Vec<String> = doc.names.clone();
                let voice_names: Vec<String> = self.voices.iter().map(|v| v.name.clone()).collect();
                // The people invited, not yet given to a speaker, to name one with.
                let invited: Vec<String> = doc
                    .details
                    .attendees
                    .split(',')
                    .map(|a| a.trim().to_string())
                    .filter(|a| !a.is_empty() && !others.iter().any(|n| n.trim() == a))
                    .collect();
                let mut renamed = false;
                ui.flow().w_fill().px(20).pb(12).gap(14).children(|ui| {
                    for (i, name) in doc.names.iter_mut().enumerate() {
                        ui.key(i, |ui| {
                            ui.row().gap(6).items_center().children(|ui| {
                                speaker_dot(ui, i);
                                renamed |= ui.text_input(name).w(140).placeholder("Name").changed();
                                ui.text(clock(time[i])).mono().muted().text_sm();
                                if let Some(Some((voice, sim))) = doc.recognized.get(i) {
                                    ui.badge(tr!("erkannt", "recognized")).success().tooltip(tr!(
                                        "Gelernte Stimme „{voice}“, Ähnlichkeit {sim:.2}",
                                        "Learned voice “{voice}”, similarity {sim:.2}",
                                        voice = voice,
                                        sim = sim
                                    ));
                                }
                                if doc.finished {
                                    let more = ui
                                        .button("")
                                        .icon(IconName::ChevronDown)
                                        .ghost()
                                        .small()
                                        .tooltip(tr!("Stimme speichern oder zusammenführen", "Save voice or merge"))
                                        .response();
                                    ui.dropdown_menu(&more).children(|ui| {
                                        let learned = voice_names.iter().any(|v| v == name.trim());
                                        let label = if learned {
                                            tr!("Zur Stimme „{}“ hinzufügen", "Add to the voice “{}”", name.trim())
                                        } else {
                                            tr!("Als Stimme speichern", "Save as voice").to_string()
                                        };
                                        if ui.menu_item(label).icon(IconName::UserPlus).clicked() {
                                            save_voice = Some(i);
                                        }
                                        if !invited.is_empty() {
                                            ui.menu_separator();
                                            ui.menu_label(tr!("Name aus dem Kalender", "Name from the calendar"));
                                            for person in &invited {
                                                if ui.menu_item(person).icon(IconName::User).clicked() {
                                                    *name = person.clone();
                                                    renamed = true;
                                                }
                                            }
                                        }
                                        if others.len() > 1 {
                                            ui.menu_separator();
                                            ui.menu_label(tr!("Zusammenführen mit", "Merge with"));
                                            for (j, other) in others.iter().enumerate() {
                                                if j != i && ui.menu_item(other).clicked() {
                                                    merge = Some((i, j));
                                                }
                                            }
                                        }
                                    });
                                }
                            });
                        });
                    }
                });
                doc.dirty |= renamed;
            }
            if let Some(summary) = &doc.summary {
                let (jump, closed) = summary_panel(ui, summary, summary_open);
                seek = seek.or(jump);
                close_summary = closed;
            }
            if doc.finished && !doc.segments.is_empty() {
                playback = playback_row(ui, playing_at.or(paused_at), doc.duration, playing_at.is_some());
                seek = seek.or(timeline(ui, doc, playing_at.or(paused_at), scrub));
            }
            statistics_dialog(ui, doc);
            ui.separator();
            if doc.segments.is_empty() {
                ui.column().fill().items_center().justify_center().children(|ui| {
                    ui.text(tr!("Der Text erscheint hier, sobald die ersten Sätze erkannt sind.", "The text appears here as soon as the first sentences are recognized.")).muted();
                });
                return;
            }
            let doc = &*doc;
            let list = ui.list(paragraphs.len()).estimated_row_height(96).fill();
            let list = if doc.finished { list } else { list.stick_to_end() };
            let list = list.show(|ui, row| {
                let p = &paragraphs[row];
                let editing_this = editing.as_ref().is_some_and(|(first, _)| *first == p.segments.start);
                let line = ui.row().w_fill().px(20).py(12).gap(16).items_start();
                let line = if playing == Some(row) { line.bg_muted() } else { line };
                line.children(|ui| {
                    ui.column().w(72).children(|ui| {
                        let time = ui
                            .button(clock(p.start))
                            .icon(IconName::Play)
                            .ghost()
                            .small()
                            .disabled(!doc.finished || loading_audio)
                            .tooltip(tr!("Ab hier abspielen", "Play from here"));
                        if time.clicked() {
                            play_from = Some(p.start);
                        }
                    });
                    // About 80 characters a line read best.
                    ui.column().w_fill().max_w(TEXT_WIDTH).gap(4).children(|ui| {
                        ui.row().w_fill().gap(8).items_center().children(|ui| {
                            if let Some(sp) = p.speaker {
                                speaker_dot(ui, sp);
                                let name = ui
                                    .button(doc.name(sp))
                                    .ghost()
                                    .small()
                                    .disabled(!doc.finished)
                                    .tooltip(tr!("Anderem Sprecher zuordnen", "Assign to another speaker"))
                                    .response();
                                ui.dropdown_menu(&name).children(|ui| {
                                    ui.menu_label(tr!("Absatz zuordnen zu", "Assign paragraph to"));
                                    for (j, other) in doc.names.iter().enumerate() {
                                        if j != sp && ui.menu_item(other).clicked() {
                                            reassign = Some((p.segments.clone(), j));
                                        }
                                    }
                                    ui.menu_separator();
                                    if ui.menu_item(tr!("Neuer Sprecher", "New speaker")).icon(IconName::UserPlus).clicked() {
                                        add_speaker = Some(p.segments.clone());
                                    }
                                });
                                certainty(ui, doc, p, sp);
                                let others = doc.overlaps(p);
                                if !others.is_empty() {
                                    let names: Vec<&str> = others.iter().map(|&o| doc.name(o)).collect();
                                    ui.badge(tr!("überlappend: {}", "overlapping: {}", names.join(", ")))
                                        .tooltip(tr!("Hier reden mehrere gleichzeitig; Text der anderen kann fehlen oder vermischt sein", "Several people talk at once here; the others' words may be missing or mixed in"));
                                }
                            }
                            ui.spacer();
                            if redoing == Some(p.segments.start) {
                                ui.spinner();
                            } else if doc.finished && !editing_this && redoing.is_none() {
                                let again = ui
                                    .button("")
                                    .icon(IconName::Refresh)
                                    .ghost()
                                    .small()
                                    .tooltip(tr!("Neu transkribieren", "Transcribe again"))
                                    .response();
                                ui.dropdown_menu(&again).children(|ui| {
                                    ui.menu_label(tr!("Neu transkribieren mit", "Transcribe again with"));
                                    for model in &downloaded {
                                        if ui.menu_item(model.label()).clicked() {
                                            redo = Some((p.segments.clone(), *model));
                                        }
                                    }
                                });
                            }
                            if doc.finished && !editing_this {
                                let edit = ui.button("").icon(IconName::Edit).ghost().small().tooltip(tr!("Text bearbeiten", "Edit text"));
                                if edit.clicked() {
                                    start_edit = Some((p.segments.start, doc.text_of(p)));
                                }
                            }
                        });
                        match editing.as_mut().filter(|_| editing_this) {
                            Some((_, text)) => {
                                ui.text_input(text).multiline(3).max_rows(12).autofocus();
                                ui.row().gap(8).children(|ui| {
                                    if ui.button(tr!("Übernehmen", "Apply")).primary().small().clicked() {
                                        finish_edit = Some(true);
                                    }
                                    if ui.button(tr!("Abbrechen", "Cancel")).ghost().small().clicked() {
                                        finish_edit = Some(false);
                                    }
                                });
                            }
                            None => {
                                let now = playing_at.filter(|_| playing == Some(row));
                                let translated =
                                    doc.translation.as_ref().filter(|_| *show_translation).and_then(|t| t.of(p));
                                match translated {
                                    Some(text) => {
                                        ui.text(text).line_height(26).selectable();
                                    }
                                    None => {
                                        match paragraph_text(ui, doc, p, &query, now) {
                                            Some(click) if click.unsure && doc.finished => clicked_word = Some(click),
                                            Some(click) => play_from = Some(click.start),
                                            None => {}
                                        }
                                    }
                                }
                            }
                        }
                    });
                });
            });
            if let Some(row) = scroll_to.take() {
                ui.scroll_to_row(&list, row);
            }

        });
        if let Some(step) = step_search.filter(|_| !hits.is_empty()) {
            let n = hits.len() as isize;
            *hit = ((*hit as isize + step).rem_euclid(n)) as usize;
            scroll_to = Some(hits[*hit]);
        }
        if !hits.is_empty() && *hit >= hits.len() {
            *hit = 0;
        }
        self.scroll_to = scroll_to;

        if let Some(range) = add_speaker {
            if let Some(doc) = self.doc.as_mut() {
                doc.new_speaker(range);
                ui.toast(tr!("Neuer Sprecher angelegt; oben umbenennen", "New speaker added; rename it above"));
            }
        }
        if let Some((range, model)) = redo {
            self.retranscribe(ui, range, model);
        }
        if open_details {
            self.details = self.doc.as_ref().map(|d| d.details.clone());
            ui.open_dialog("details");
        }
        self.details_dialog(ui);
        if let Some(click) = clicked_word {
            self.open_correction(ui, click);
        }
        self.correction_dialog(ui);
        match ai_action {
            Some(Ai::Summarize) => self.summarize(ui),
            Some(Ai::Translate(language)) => self.translate(ui, language),
            Some(Ai::WhisperEnglish) => {
                if let Some(source) = self.doc.as_ref().map(|d| d.source.clone()) {
                    self.translate_next = true;
                    self.enqueue(ui, [source]);
                }
            }
            None => {}
        }
        if close_summary {
            if let Some(doc) = self.doc.as_mut() {
                doc.summary = None;
                doc.dirty = true;
            }
        }
        if let Some(edit) = start_edit {
            self.editing = Some(edit);
        }
        if let Some(apply) = finish_edit {
            if let Some((first, text)) = self.editing.take().filter(|_| apply) {
                let doc = self.doc.as_mut().unwrap();
                if let Some(p) = paragraphs.iter().find(|p| p.segments.start == first) {
                    doc.edit(p.segments.clone(), &text);
                }
            }
        }
        // Space plays and pauses, unless a text field takes it.
        if playback.is_none() && ui.key_pressed(Key::Space) && self.doc.as_ref().is_some_and(|d| d.finished) {
            playback = Some(Playback::Toggle);
        }
        match playback {
            Some(Playback::Toggle) => match self.player.take() {
                Some(player) => self.paused_at = Some(player.position()),
                None => play_from = play_from.or(Some(self.paused_at.unwrap_or(0.0))),
            },
            Some(Playback::Skip(by)) => {
                let at = self.player.as_ref().map(Player::position).or(self.paused_at).unwrap_or(0.0);
                let to = (at + by).max(0.0);
                if self.player.is_some() {
                    play_from = Some(to);
                } else {
                    self.paused_at = Some(to);
                }
            }
            None => {}
        }
        if let Some(from) = play_from.or(seek) {
            self.paused_at = None;
            self.stop_at = None;
            self.play(ui, from);
        }
        if let Some((from, into)) = merge {
            let doc = self.doc.as_mut().unwrap();
            let (from_name, into_name) = (doc.names[from].clone(), doc.names[into].clone());
            doc.merge(from, into);
            ui.toast(tr!("{from_name} mit {into_name} zusammengeführt", "{from_name} merged into {into_name}", from_name = from_name, into_name = into_name));
        }
        if let Some((segments, speaker)) = reassign {
            self.doc.as_mut().unwrap().reassign(segments, speaker);
        }
        if let Some(speaker) = save_voice {
            let doc = self.doc.as_ref().unwrap();
            let name = doc.names[speaker].trim().to_string();
            match doc.sample_of(speaker) {
                Some(_) if name.is_empty() => self.error = Some(tr!("Bitte dem Sprecher zuerst einen Namen geben.", "Please give the speaker a name first.").into()),
                Some(sample) => match voices::add(&name, sample) {
                    Ok(voice) => {
                        ui.toast(tr!("Stimme „{}“ gespeichert: {}", "Voice “{}” saved: {}", voice.name, voice.extent()));
                        self.voices = voices::load();
                    }
                    Err(e) => self.error = Some(tr!("Stimme speichern: {e:#}", "Saving the voice: {e:#}", e = e)),
                },
                None => self.error = Some(tr!("Für diesen Sprecher gibt es keine Stimmdaten.", "There is no voice data for this speaker.").into()),
            }
        }
        let doc = self.doc.as_ref().unwrap();
        if copy {
            ui.copy_text(doc.export("txt"));
            ui.toast(tr!("In die Zwischenablage kopiert", "Copied to the clipboard"));
        }
        if export {
            let stem = doc.source.file_stem().map(|s| s.to_string_lossy().into_owned());
            let name = format!("{}.txt", stem.unwrap_or_else(|| "transkript".into()));
            let dialog = FileDialog::save_file()
                .file_name(name)
                .filter("Text", &["txt"])
                .filter("Word", &["docx"])
                .filter("PDF", &["pdf"])
                .filter("Markdown", &["md"])
                .filter(tr!("Untertitel (SRT)", "Subtitles (SRT)"), &["srt"]);
            ui.show_file_dialog("export", dialog);
        }
        if let Some(path) = ui.file_dialog_result("export").and_then(|p| p.first()).cloned() {
            let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("txt").to_lowercase();
            let written = match extension.as_str() {
                "docx" => export::docx(doc, &path, self.export_unsure),
                "pdf" => export::pdf(doc, &path, self.export_unsure),
                other => std::fs::write(&path, doc.export_marked(other, self.export_unsure)).map_err(Into::into),
            };
            match written {
                Ok(()) => {
                    ui.toast(tr!("Gespeichert: {}", "Saved: {}", path.display()));
                }
                Err(e) => self.error = Some(tr!("Speichern: {e}", "Saving: {e}", e = e)),
            }
        }
        if store {
            if self.cloud_dir.is_empty() {
                self.store_when_chosen = true;
                ui.show_file_dialog("cloud", FileDialog::open_folder().title(tr!("Cloud-Ordner wählen", "Choose the cloud folder")));
            } else {
                self.store(ui);
            }
        }
        if close {
            self.close_doc();
        }
    }

    /// Puts the open transcript into the cloud folder, in a worker since the folder can be slow.
    fn store(&mut self, ui: &Ui<'_>) {
        let Some(doc) = &self.doc else { return };
        let bundle = match cloud::bundle(doc, self.export_unsure) {
            Ok(bundle) => bundle,
            Err(e) => {
                self.error = Some(tr!("Ablegen: {e:#}", "Storing: {e:#}", e = e));
                return;
            }
        };
        let (notify, id, root) = (self.notify(ui), doc.id.clone(), PathBuf::from(&self.cloud_dir));
        self.storing = true;
        std::thread::spawn(move || notify.send(Event::Stored(id, cloud::store(bundle, &root))));
    }

    /// Opens the correction of an uncertain word: plays it, and looks for suggestions in the
    /// list of terms and from the language model.
    fn open_correction(&mut self, ui: &mut Ui<'_>, click: WordClick) {
        let Some(doc) = &self.doc else { return };
        let Some(segment) = doc.segments.get(click.segment) else { return };
        let Some(word) = segment.words.get(click.word) else { return };
        let original = word.text.clone();
        let context = segment.text.clone();
        let terms = self.terms();
        let alternatives = llm::similar_terms(&original, &terms);
        let (notify, backend, id) = (self.notify(ui), self.backend(), (click.segment, click.word));
        let question = tr!(
            "Satz: {}\nFraglich: »{}«\nFachbegriffe: {}",
            "Sentence: {}\nUncertain: “{}”\nTerms: {}",
            context,
            original,
            if terms.trim().is_empty() { tr!("keine", "none") } else { terms.as_str() }
        );
        std::thread::spawn(move || {
            let answer = backend.ask(llm::alternatives_prompt(), &question, |_| {});
            let found = answer.map(|a| {
                a.lines()
                    .map(|l| l.trim().trim_start_matches(['-', '*', '•']).trim().trim_matches(['»', '«', '"']).to_string())
                    .filter(|l| !l.is_empty() && l.split_whitespace().count() <= 4)
                    .take(4)
                    .collect()
            });
            notify.send(Event::Alternatives(id.0, id.1, found));
        });
        self.correction = Some(Correction {
            segment: click.segment,
            word: click.word,
            original,
            context,
            alternatives,
            loading: true,
            custom: String::new(),
        });
        ui.open_dialog("correct");
        // Plays the word with a little before and after.
        self.play(ui, (click.start - 0.6).max(0.0));
        self.stop_at = Some(click.end + 0.6);
        self.replay = Some(((click.start - 0.6).max(0.0), click.end + 0.6));
    }

    /// Transcribes the segments in `range` again with `model`, from the audio with a little
    /// margin, and puts the result in their place.
    fn retranscribe(&mut self, ui: &Ui<'_>, range: std::ops::Range<usize>, model: Model) {
        let Some(doc) = &self.doc else { return };
        let (Some(first), Some(last)) = (doc.segments.get(range.start), doc.segments.get(range.end - 1)) else { return };
        let (from, to) = ((first.start - 0.3).max(0.0), last.end + 0.3);
        let (audio, source, id) = (doc.audio.clone(), doc.source.clone(), doc.id.clone());
        let (engine, notify) = (self.engine.clone(), self.notify(ui));
        let decode = Decode {
            language: (self.language != "auto").then_some(self.language),
            vocabulary: self.terms(),
            skip_silence: false,
            translate: false,
        };
        log::line(format_args!("Neu transkribieren {from:.1}–{to:.1} s mit {}", model.name));
        self.redoing = Some(range.start);
        std::thread::spawn(move || {
            let result = (|| {
                let audio = match audio {
                    Some(a) => a,
                    None => Arc::new(transcribe::load_audio(&source)?),
                };
                let (a, b) = ((from * 16_000.0) as usize, ((to * 16_000.0) as usize).min(audio.len()));
                let cancel = Arc::new(AtomicBool::new(false));
                let callbacks = transcribe::Callbacks {
                    loading_model: Box::new(|| {}),
                    progress: Box::new(|_| {}),
                    segment: Box::new(|_| {}),
                };
                let mut segments = engine.transcribe(&audio[a..b.max(a)], model, &decode, &cancel, callbacks)?;
                for s in &mut segments {
                    s.start += from;
                    s.end += from;
                    for w in &mut s.words {
                        w.start += from;
                        w.end += from;
                    }
                }
                Ok(segments)
            })();
            notify.send(Event::Retranscribed(id, range, result));
        });
    }

    /// The last dictations, newest first, each to copy again: a paste that failed is not lost.
    fn dictation_history_dialog(&mut self, ui: &mut Ui<'_>) {
        let Some(entries) = &self.dictation_history else { return };
        let mut copy: Option<String> = None;
        ui.dialog("dictations").title(tr!("Verlauf der Diktate", "Dictation history")).children(|ui| {
            ui.column().w(460).gap(12).children(|ui| {
                if entries.is_empty() {
                    ui.text(tr!("Noch nichts diktiert.", "Nothing dictated yet.")).muted();
                }
                ui.scroll().w_fill().max_h(480.0).children(|ui| {
                    // A fixed width: the scroll area would otherwise widen to the longest line.
                    ui.column().w(448).gap(12).children(|ui| {
                        for (i, entry) in entries.iter().enumerate() {
                            ui.key(i, |ui| {
                                ui.column().w_fill().gap(2).children(|ui| {
                                    ui.row().w_fill().gap(8).items_center().children(|ui| {
                                        ui.text(&entry.time).muted().text_sm();
                                        ui.spacer();
                                        if ui.button("").icon(IconName::Copy).ghost().small().tooltip(tr!("Kopieren", "Copy")).clicked() {
                                            copy = Some(entry.text.clone());
                                        }
                                    });
                                    ui.text(entry.text.trim_end());
                                    if entry.heard.trim() != entry.text.trim() {
                                        ui.text(tr!("Gehört: {}", "Heard: {}", entry.heard)).muted().text_sm();
                                    }
                                });
                            });
                        }
                    });
                });
            });
        });
        if let Some(text) = copy {
            ui.copy_text(&text);
            ui.toast(tr!("In die Zwischenablage kopiert", "Copied to the clipboard"));
        }
        if ui.dialog_dismissed("dictations") {
            self.dictation_history = None;
        }
    }

    /// Looks up the calendar's events around `at` in the background.
    fn look_up_calendar(&self, ui: &Ui<'_>, id: String, at: chrono::NaiveDateTime, fill: bool) {
        let (source, notify) = (self.calendar.clone(), self.notify(ui));
        std::thread::spawn(move || {
            let events = calendar::load(&source).map(|text| calendar::around(&text, at));
            notify.send(Event::Calendar(id, events, fill));
        });
    }

    /// Name, place, occasion, keywords and notes of the open transcript.
    fn details_dialog(&mut self, ui: &mut Ui<'_>) {
        let Some(details) = &mut self.details else { return };
        let fallback = self.doc.as_ref().map(|d| doc::Doc { details: doc::Details::default(), source: d.source.clone(), ..doc::Doc::default() }.title()).unwrap_or_default();
        let began = self
            .doc
            .as_ref()
            .and_then(|d| doc::Doc { details: doc::Details::default(), source: d.source.clone(), ..doc::Doc::default() }.began())
            .map_or(tr!("z. B. 11.12.2026 14:00", "e.g. 2026-12-11 14:00").into(), |t| t.format(doc::start_format()).to_string());
        let unreadable = !details.start.trim().is_empty() && details.start().is_none();
        // The start to look the meeting up by: the one entered, else the recording's.
        let at = details.start().or_else(|| self.doc.as_ref().and_then(Doc::began));
        let has_calendar = !self.calendar.trim().is_empty();
        let mut look_up = false;
        let mut take: Option<calendar::Event> = None;
        let choices = &self.calendar_choices;
        let mut save = false;
        let mut cancel = false;
        ui.dialog("details").title(tr!("Name und Details", "Name and details")).children(|ui| {
            ui.column().w(480).gap(12).children(|ui| {
                if has_calendar {
                    ui.row().w_fill().gap(8).items_center().children(|ui| {
                        look_up = ui
                            .button(tr!("Aus dem Kalender", "From the calendar"))
                            .icon(IconName::Download)
                            .outline()
                            .small()
                            .disabled(at.is_none())
                            .tooltip(tr!("Titel, Ort und Eingeladene vom Termin zur Zeit der Aufnahme", "Title, place and invited people from the event at the time of the recording"))
                            .clicked();
                        if at.is_none() {
                            ui.text(tr!("Erst den Beginn eintragen", "Enter the start first")).muted().text_sm();
                        }
                    });
                    match choices {
                        Some(Ok(events)) if events.is_empty() => {
                            ui.text(tr!("Kein Termin um diese Zeit gefunden.", "No event found at that time.")).muted().text_sm();
                        }
                        Some(Ok(events)) => {
                            for (i, event) in events.iter().enumerate() {
                                ui.key(i, |ui| {
                                    let label = format!("{} · {}–{}", event.title, event.start.format("%H:%M"), event.end.format("%H:%M"));
                                    if ui.button(label).outline().small().clicked() {
                                        take = Some(event.clone());
                                    }
                                });
                            }
                        }
                        Some(Err(e)) => {
                            ui.text(tr!("Kalender: {}", "Calendar: {}", e)).muted().text_sm();
                        }
                        None => {}
                    }
                }
                ui.field("Name").children(|ui| {
                    ui.text_input(&mut details.title).placeholder(&fallback).w_fill().autofocus();
                });
                ui.field(tr!("Beginn", "Start"))
                    .description(tr!("TT.MM.JJJJ HH:MM; bei eigenen Aufnahmen ist er schon bekannt", "YYYY-MM-DD HH:MM; known already for the app's own recordings"))
                    .children(|ui| {
                        ui.text_input(&mut details.start).placeholder(&began).w_fill();
                    });
                ui.row().w_fill().gap(10).children(|ui| {
                    ui.field(tr!("Ort", "Place")).children(|ui| {
                        ui.text_input(&mut details.place).placeholder(tr!("z. B. Vereinsheim", "e.g. club house")).w_fill();
                    });
                    ui.field(tr!("Anlass", "Occasion")).children(|ui| {
                        ui.text_input(&mut details.occasion).placeholder(tr!("z. B. Abteilungssitzung", "e.g. department meeting")).w_fill();
                    });
                });
                ui.field(tr!("Eingeladen", "Invited")).description(tr!("Durch Kommas getrennt", "Separated by commas")).children(|ui| {
                    ui.text_input(&mut details.attendees).placeholder(tr!("z. B. Anna Schmidt, Ben Müller", "e.g. Anna Smith, Ben Miller")).w_fill();
                });
                ui.field(tr!("Schlagwörter", "Keywords")).description(tr!("Durch Kommas getrennt", "Separated by commas")).children(|ui| {
                    ui.text_input(&mut details.tags).placeholder(tr!("z. B. KSK-Cup, Ehrungen", "e.g. budget, hiring")).w_fill();
                });
                ui.field(tr!("Notizen", "Notes")).children(|ui| {
                    ui.text_input(&mut details.notes).multiline(4).w_fill();
                });
                ui.row().w_fill().gap(8).children(|ui| {
                    ui.spacer();
                    if ui.button(tr!("Abbrechen", "Cancel")).ghost().clicked() {
                        cancel = true;
                    }
                    save = ui.button(tr!("Speichern", "Save")).primary().disabled(unreadable).clicked();
                });
            });
        });
        if let Some(event) = take {
            // Taken from the calendar, the event replaces what was there.
            details.title = event.title.clone();
            details.place = event.place.clone();
            details.attendees = event.attendees.join(", ");
            self.calendar_choices = None;
        }
        if look_up && let (Some(at), Some(id)) = (at, self.doc.as_ref().map(|d| d.id.clone())) {
            self.calendar_choices = None;
            self.look_up_calendar(ui, id, at, false);
        }
        if save || cancel || ui.dialog_dismissed("details") {
            self.calendar_choices = None;
        }
        if save {
            if let (Some(doc), Some(details)) = (self.doc.as_mut(), self.details.take()) {
                let invited_changed = doc.details.attendees != details.attendees;
                doc.details = details;
                doc.dirty = true;
                if invited_changed {
                    let named = doc.name_invited(&self.voices);
                    if !named.is_empty() {
                        ui.toast(tr!("Erkannt: {}", "Recognized: {}", named.join(", ")));
                    }
                }
            }
            ui.close_dialog("details");
        } else if cancel || ui.dialog_dismissed("details") {
            self.details = None;
            ui.close_dialog("details");
        }
    }

    /// The dialog that offers the suggestions for an uncertain word.
    fn correction_dialog(&mut self, ui: &mut Ui<'_>) {
        let Some(c) = &mut self.correction else { return };
        let mut chosen: Option<String> = None;
        let mut replay = false;
        ui.dialog("correct").title(tr!("Wort korrigieren", "Correct the word")).children(|ui| {
            ui.column().w(460).gap(12).children(|ui| {
                ui.rich_text::<()>(|t| {
                    for (i, word) in c.context.split(' ').enumerate() {
                        if i > 0 {
                            t.text(" ");
                        }
                        if word == c.original {
                            t.bold(word);
                        } else {
                            t.text(word);
                        }
                    }
                })
                .muted();
                replay = ui.button(tr!("Stelle anhören", "Listen to the passage")).icon(IconName::Play).outline().small().clicked();
                ui.text(tr!("Vorschläge", "Suggestions")).font_weight(FontWeight::SEMIBOLD).text_sm();
                ui.flow().w_fill().gap(8).children(|ui| {
                    for a in &c.alternatives {
                        if ui.button(a).outline().clicked() {
                            chosen = Some(a.clone());
                        }
                    }
                    if c.loading {
                        ui.spinner();
                        ui.text(tr!("Sprachmodell sucht…", "Language model is searching…")).muted().text_sm();
                    } else if c.alternatives.is_empty() {
                        ui.text(tr!("Keine Vorschläge gefunden", "No suggestions found")).muted().text_sm();
                    }
                });
                ui.row().w_fill().gap(8).children(|ui| {
                    let input = ui.text_input(&mut c.custom).placeholder(tr!("Eigene Korrektur", "Own correction")).w_fill().response();
                    let ok = ui.button(tr!("Übernehmen", "Apply")).primary().disabled(c.custom.trim().is_empty()).clicked();
                    if (ok || input.submitted()) && !c.custom.trim().is_empty() {
                        chosen = Some(c.custom.clone());
                    }
                });
                if ui.button(tr!("Wort ist richtig", "Word is right")).ghost().small().clicked() {
                    chosen = Some(c.original.clone());
                }
            });
        });
        let (segment, word) = (c.segment, c.word);
        if replay {
            if let Some((from, to)) = self.replay {
                self.play(ui, from);
                self.stop_at = Some(to);
            }
        }
        if let Some(text) = chosen {
            if let Some(doc) = self.doc.as_mut() {
                doc.correct_word(segment, word, &text);
            }
            self.correction = None;
            ui.close_dialog("correct");
        } else if ui.dialog_dismissed("correct") {
            self.correction = None;
        }
    }

    /// Plays the open transcript's audio from `from` seconds, decoding it first if needed.
    fn play(&mut self, ui: &Ui<'_>, from: f32) {
        let Some(doc) = &self.doc else { return };
        match &doc.audio {
            Some(audio) => self.player = Some(Player::start(audio.clone(), from)),
            None => {
                self.pending_play = Some(from);
                self.load_audio(ui);
            }
        }
    }

    /// Decodes the open transcript's audio in the background, for the waveform and playback.
    fn load_audio(&mut self, ui: &Ui<'_>) {
        let notify = self.notify(ui);
        let Some(doc) = self.doc.as_mut().filter(|d| d.audio.is_none() && !d.loading_audio) else {
            return;
        };
        doc.loading_audio = true;
        let (source, id) = (doc.source.clone(), doc.id.clone());
        std::thread::spawn(move || {
            let audio = transcribe::load_audio(&source).map(Arc::new);
            notify.send(Event::AudioLoaded(id, audio));
        });
    }

    fn backend(&self) -> llm::Backend {
        llm::Backend { provider: self.llm, api_key: self.api_key.clone() }
    }

    /// Writes a result into a transcript of the history that is no longer open.
    fn store_in_history(&mut self, id: &str, change: impl FnOnce(&mut Doc)) {
        if let Ok(mut doc) = doc::load(id) {
            change(&mut doc);
            let _ = doc::save(&doc);
        }
    }

    /// Has the language model write summary, decisions and tasks for the open transcript.
    fn summarize(&mut self, ui: &Ui<'_>) {
        let Some(doc) = self.doc.as_ref().filter(|d| d.finished) else { return };
        let (text, id, backend, notify) = (llm::transcript_text(doc), doc.id.clone(), self.backend(), self.notify(ui));
        self.ai_status = Some(tr!("Zusammenfassung wird vorbereitet…", "Preparing the summary…").into());
        std::thread::spawn(move || {
            let status = |s: String| notify.send(Event::AiStatus(id.clone(), s));
            let result = backend.ask(llm::summary_prompt(), &text, status);
            notify.send(Event::Summary(id, result));
        });
    }

    /// Has the language model translate the open transcript's paragraphs, in batches.
    fn translate(&mut self, ui: &Ui<'_>, language: &'static str) {
        let Some(doc) = self.doc.as_ref().filter(|d| d.finished) else { return };
        let paragraphs: Vec<(usize, String)> =
            doc.paragraphs().iter().map(|p| (p.segments.start, doc.text_of(p).replace('\n', " "))).collect();
        let (id, backend, notify) = (doc.id.clone(), self.backend(), self.notify(ui));
        self.ai_status = Some(tr!("Übersetzung wird vorbereitet…", "Preparing the translation…").into());
        std::thread::spawn(move || {
            let result = (|| {
                let batches: Vec<&[(usize, String)]> = paragraphs.chunks(TRANSLATION_BATCH).collect();
                let mut translated = Vec::new();
                for (b, batch) in batches.iter().enumerate() {
                    let lines: Vec<String> =
                        batch.iter().enumerate().map(|(i, (_, text))| format!("{}: {text}", i + 1)).collect();
                    let progress = tr!("Übersetzung {} von {}…", "Translation {} of {}…", b + 1, batches.len());
                    let status = |s: String| {
                        let s = if s.ends_with("schreibt…") || s.ends_with("writing…") { progress.clone() } else { s };
                        notify.send(Event::AiStatus(id.clone(), s));
                    };
                    let answer = backend.ask(&llm::translation_prompt(language), &lines.join("\n"), status)?;
                    for (n, text) in llm::parse_numbered(&answer) {
                        if let Some((first, _)) = n.checked_sub(1).and_then(|i| batch.get(i)) {
                            translated.push((*first, text));
                        }
                    }
                }
                Ok(doc::Translation { language: language.to_string(), paragraphs: translated })
            })();
            notify.send(Event::Translated(id, result));
        });
    }

    /// Saves the open transcript if it changed, then closes it.
    fn close_doc(&mut self) {
        self.save_doc();
        self.player = None;
        self.editing = None;
        self.doc = None;
    }

    fn save_doc(&mut self) {
        let Some(doc) = self.doc.as_mut().filter(|d| d.dirty && d.finished && !d.segments.is_empty()) else {
            return;
        };
        match doc::save(doc) {
            Ok(()) => {
                doc.dirty = false;
                self.history = doc::history();
            }
            Err(e) => self.error = Some(tr!("Verlauf speichern: {e:#}", "Saving the history: {e:#}", e = e)),
        }
    }

    /// The history of transcripts, newest first; a click opens one.
    fn sidebar(&mut self, ui: &mut Ui<'_>) {
        let busy = self.busy.is_some();
        let mut open: Option<String> = None;
        let mut delete: Option<String> = None;
        let current = self.doc.as_ref().map(|d| d.id.clone()).unwrap_or_default();
        let today = chrono::Local::now().date_naive();
        let theme = ui.theme();
        ui.column().w(270).h_fill().p(12).gap(6).bg_muted().children(|ui| {
            ui.row().px(8).pt(4).pb(10).gap(10).items_center().children(|ui| {
                if let Ok(icon) = cpui::Bitmap::from_png(include_bytes!("../assets/transcriber-64.png")) {
                    ui.image(&icon).w(28).h(28);
                }
                ui.text("Transcriber").text_size(18).font_weight(FontWeight::SEMIBOLD);
            });
            ui.row().px(8).children(|ui| {
                ui.text(tr!("Verlauf", "History")).muted().text_sm().font_weight(FontWeight::SEMIBOLD);
            });
            if self.history.is_empty() {
                ui.row().px(8).children(|ui| {
                    ui.text(tr!("Fertige Transkripte erscheinen hier.", "Finished transcripts appear here.")).muted().text_sm();
                });
            }
            ui.scroll().fill().gap(2).children(|ui| {
                let mut group = "";
                for entry in &self.history {
                    if entry.group(today) != group {
                        group = entry.group(today);
                        ui.row().px(8).pt(10).pb(2).children(|ui| {
                            ui.text(group).muted().text_sm().font_weight(FontWeight::SEMIBOLD);
                        });
                    }
                    ui.key(&entry.id, |ui| {
                        let selected = entry.id == current;
                        let card = ui.column().w_fill().px(8).py(8).gap(2).rounded_md();
                        let card = if selected { card.bg(theme.background) } else { card };
                        let card = card.hover(|s| s.bg(theme.background.alpha(0.6)));
                        let (_, item) = card.children_with_response(|ui| {
                            ui.text(&entry.title).font_weight(FontWeight::MEDIUM).truncate();
                            // A recording's title is its date already.
                            let mut meta = match entry.created() {
                                Some(c) if !entry.title.starts_with("Aufnahme ") && !entry.title.starts_with("Recording ") => {
                                    if c.date() == today {
                                        c.format("%H:%M · ").to_string()
                                    } else {
                                        format!("{} {} · ", day(c), c.format("%H:%M"))
                                    }
                                }
                                _ => String::new(),
                            };
                            meta.push_str(&clock(entry.duration));
                            if entry.speakers > 0 {
                                meta.push_str(&tr!(" · {} Sprecher", " · {} speakers", entry.speakers));
                            }
                            ui.text(meta).muted().text_sm();
                            if !entry.preview.is_empty() {
                                ui.text(&entry.preview).muted().text_sm().line_clamp(2);
                            }
                        });
                        if item.clicked() && !busy {
                            open = Some(entry.id.clone());
                        }
                        ui.context_menu(&item).children(|ui| {
                            if ui.menu_item(tr!("Aus dem Verlauf löschen", "Delete from the history")).icon(IconName::Trash).danger().clicked() {
                                delete = Some(entry.id.clone());
                            }
                        });
                    });
                }
            });
        });
        if let Some(id) = open.filter(|id| self.doc.as_ref().is_none_or(|d| &d.id != id)) {
            self.close_doc();
            match doc::load(&id) {
                Ok(doc) => {
                    self.doc = Some(doc);
                    // A summary read before shows as one line.
                    self.summary_open = false;
                    self.paused_at = None;
                    self.load_audio(ui);
                }
                Err(e) => self.error = Some(tr!("Verlauf laden: {e:#}", "Loading the history: {e:#}", e = e)),
            }
        }
        if let Some(id) = delete {
            if self.doc.as_ref().is_some_and(|d| d.id == id) {
                self.player = None;
                self.doc = None;
            }
            match doc::delete(&id) {
                Ok(()) => self.history = doc::history(),
                Err(e) => self.error = Some(tr!("Löschen: {e:#}", "Deleting: {e:#}", e = e)),
            }
        }
    }
}

impl Transcriber {
    /// The recording in progress: time, level, pause and stop.
    fn recording_view(&mut self, ui: &mut Ui<'_>) {
        let Some(recording) = &mut self.recording else { return };
        let paused = recording.paused();
        let elapsed = recording.elapsed().as_secs_f32();
        let mut toggle = false;
        let mut stop = false;
        ui.card().w_fill().px(24).py(20).gap(14).children(|ui| {
            ui.row().w_fill().gap(20).items_center().children(|ui| {
                ui.column().gap(2).children(|ui| {
                    ui.row().gap(8).items_center().children(|ui| {
                        let red = Color::hex(0xEF4444);
                        ui.canvas(10, 10).paint(|p| {
                            let color = if paused { p.theme().muted_foreground } else { red };
                            p.rounded(Rect::new(0.0, 0.0, 10.0, 10.0), 5.0, color);
                        });
                        ui.text(if paused { tr!("Pausiert", "Paused") } else { tr!("Aufnahme läuft", "Recording") }).muted().text_sm();
                    });
                    ui.text(clock(elapsed)).mono().text_size(40).font_weight(FontWeight::SEMIBOLD);
                });
                ui.column().w_fill().children(|ui| {
                    level_meter(ui, &self.levels, cpui::Sizing::FILL, 48.0);
                });
                let (label, icon) = if paused { (tr!("Fortsetzen", "Resume"), IconName::Play) } else { ("Pause", IconName::Pause) };
                toggle = ui.button(label).icon(icon).outline().large().clicked();
                stop = ui.button(tr!("Stopp", "Stop")).icon(IconName::Stop).danger().large().clicked();
            });
            ui.text(tr!("Der Text erscheint unten schon während der Aufnahme; nach dem Stopp wird alles noch einmal mit Sprechern transkribiert.", "The text appears below while recording; after stopping, everything is transcribed again with speakers."))
                .muted()
                .text_sm();
        });
        if toggle {
            recording.set_paused(!paused);
        }
        if stop {
            self.stop_recording();
        }
    }
}

/// Speaking shares as bars, with turns, longest turn, words and interruptions per speaker.
fn statistics_dialog(ui: &mut Ui<'_>, doc: &Doc) {
    ui.dialog("stats").title(tr!("Gesprächsstatistik", "Conversation statistics")).children(|ui| {
        let stats = doc.statistics();
        ui.column().w(460).gap(14).children(|ui| {
            for (i, s) in stats.iter().enumerate() {
                ui.key(i, |ui| {
                    ui.column().w_fill().gap(4).children(|ui| {
                        ui.row().w_fill().gap(8).items_center().children(|ui| {
                            speaker_dot(ui, i);
                            ui.text(doc.name(i)).font_weight(FontWeight::SEMIBOLD);
                            ui.spacer();
                            ui.text(format_args!("{} · {}", percent(s.share), clock(s.time))).mono().text_sm();
                        });
                        let share = s.share;
                        ui.canvas(cpui::Sizing::FILL, 8).paint(|p| {
                            let (w, h) = p.size();
                            let track = p.theme().muted;
                            p.rounded(Rect::new(0.0, 0.0, w, h), 4.0, track);
                            p.rounded(Rect::new(0.0, 0.0, (w * share).max(h), h), 4.0, speaker_color(i));
                        });
                        let turns = match (s.turns == 1, lang::english()) {
                            (true, false) => "Beitrag",
                            (false, false) => "Beiträge",
                            (true, true) => "turn",
                            (false, true) => "turns",
                        };
                        ui.text(tr!(
                            "{} {turns} · längster {} · {} Wörter · {}× dazwischengeredet",
                            "{} {turns} · longest {} · {} words · {}× interrupted",
                            s.turns,
                            clock(s.longest),
                            s.words,
                            s.interruptions,
                            turns = turns
                        ))
                        .muted()
                        .text_sm();
                    });
                });
            }
        });
    });
}

/// What the playback buttons asked for.
enum Playback {
    Toggle,
    /// Jump by this many seconds.
    Skip(f32),
}

/// Play or pause, ten seconds back and forward, and the time.
fn playback_row(ui: &mut Ui<'_>, at: Option<f32>, duration: f32, playing: bool) -> Option<Playback> {
    let mut action = None;
    ui.row().w_fill().px(20).pb(6).gap(4).items_center().children(|ui| {
        let (label, icon) = if playing { ("Pause", IconName::Pause) } else { (tr!("Abspielen", "Play"), IconName::Play) };
        if ui.button(label).icon(icon).outline().small().tooltip(tr!("Leertaste", "Space")).clicked() {
            action = Some(Playback::Toggle);
        }
        if ui.button("").icon(IconName::SkipBack).ghost().small().tooltip(tr!("10 Sekunden zurück", "Back 10 seconds")).clicked() {
            action = Some(Playback::Skip(-10.0));
        }
        if ui.button("").icon(IconName::SkipForward).ghost().small().tooltip(tr!("10 Sekunden vor", "Forward 10 seconds")).clicked() {
            action = Some(Playback::Skip(10.0));
        }
        ui.text(format_args!("{} / {}", clock(at.unwrap_or(0.0)), clock(duration))).mono().muted().text_sm();
        ui.spacer();
        ui.text(tr!("Klick auf ein Wort spielt ab dort", "Click a word to play from there")).muted().text_sm();
    });
    action
}

/// Height of the waveform and of the speaker lane below it.
const WAVE_HEIGHT: f32 = 36.0;
const LANE_HEIGHT: f32 = 10.0;

/// The waveform with the speakers beneath it and the playhead. A click or a drag moves the
/// playhead; returns where to play from once the button is let go.
fn timeline(ui: &mut Ui<'_>, doc: &Doc, playing: Option<f32>, scrub: &mut Option<f32>) -> Option<f32> {
    let duration = doc.duration.max(1.0);
    let mut seek = None;
    ui.column().w_fill().px(20).pb(12).children(|ui| {
        let height = WAVE_HEIGHT + 4.0 + LANE_HEIGHT;
        let head = scrub.or(playing);
        let response = ui
            .canvas(cpui::Sizing::FILL, height)
            .paint(|p| {
                let (w, _) = p.size();
                if w < 2.0 {
                    return;
                }
                let theme = p.theme();
                let (accent, quiet, foreground) =
                    (theme.accent, theme.muted_foreground.alpha(0.45), theme.foreground);
                let x_of = |t: f32| (t / duration).clamp(0.0, 1.0) * w;
                // Waveform: one bar per two pixels, the loudest stretch under it.
                let bars = (w / 2.0) as usize;
                if !doc.peaks.is_empty() && bars > 0 {
                    let loudest = doc.peaks.iter().copied().fold(1e-6f32, f32::max);
                    for b in 0..bars {
                        let from = b * doc.peaks.len() / bars;
                        let to = ((b + 1) * doc.peaks.len() / bars).max(from + 1).min(doc.peaks.len());
                        let peak = doc.peaks[from..to].iter().copied().fold(0.0f32, f32::max) / loudest;
                        let h = (peak.sqrt() * WAVE_HEIGHT).max(1.0);
                        let x = b as f32 * 2.0;
                        let played = head.is_some_and(|t| x < x_of(t));
                        p.rect(Rect::new(x, (WAVE_HEIGHT - h) / 2.0, 1.4, h), if played { accent } else { quiet });
                    }
                } else {
                    p.rect(Rect::new(0.0, WAVE_HEIGHT / 2.0 - 0.5, w, 1.0), quiet);
                }
                // Speakers, and a thin strip for whoever talks at the same time.
                let lane = WAVE_HEIGHT + 4.0;
                for s in &doc.segments {
                    let (x0, x1) = (x_of(s.start), x_of(s.end).max(x_of(s.start) + 1.0));
                    if let Some(sp) = s.speaker {
                        p.rect(Rect::new(x0, lane, x1 - x0, LANE_HEIGHT - 3.0), speaker_color(sp));
                    }
                    if let Some(o) = s.overlap {
                        p.rect(Rect::new(x0, lane + LANE_HEIGHT - 2.0, x1 - x0, 2.0), speaker_color(o));
                    }
                }
                if let Some(t) = head {
                    p.rect(Rect::new(x_of(t) - 1.0, 0.0, 2.0, height), foreground);
                }
            });
        let rect = response.rect();
        let input = ui.input();
        let at = input.pointer.map(|(x, _)| ((x - rect.x) / rect.w.max(1.0)).clamp(0.0, 1.0) * duration);
        if response.pressed() {
            *scrub = at;
        } else if scrub.is_some() {
            if input.down {
                *scrub = at.or(*scrub);
            } else {
                seek = scrub.take();
            }
        }
        if scrub.is_some() {
            ui.request_repaint();
        }
    });
    seek
}

/// A paragraph's text, words Whisper was unsure of shaded and search hits marked. While the
/// paragraph plays, `now` marks the word being spoken. A click on a word returns its time, to
/// play from there.
fn paragraph_text(ui: &mut Ui<'_>, doc: &Doc, paragraph: &Paragraph, query: &str, now: Option<f32>) -> Option<WordClick> {
    let foreground = ui.theme().foreground;
    let unsure = Color::hex(0xF59E0B).alpha(0.25);
    let found = Color::hex(0xFACC15).alpha(0.55);
    let spoken = ui.theme().accent.alpha(0.3);
    let current = now.and_then(|t| doc.spoken_word(paragraph, t));
    let matches = |text: &str| query.chars().count() >= 2 && text.to_lowercase().contains(query);
    let segments = &doc.segments[paragraph.segments.clone()];
    // Each word is a link that looks like text: its key is the segment and word index.
    let clicked = ui.rich_text::<(usize, usize)>(|t| {
        let mut first = true;
        for (i, s) in doc.segments[paragraph.segments.clone()].iter().enumerate() {
            let words: Vec<(&str, f32)> = if s.words.is_empty() {
                vec![(s.text.as_str(), 1.0)]
            } else {
                s.words.iter().map(|w| (w.text.as_str(), w.probability)).collect()
            };
            for (j, (word, probability)) in words.into_iter().enumerate() {
                if !first && !word.starts_with([',', '.', '?', '!', ':', ';']) {
                    t.text(" ");
                }
                first = false;
                let run = t.link(word, (i, j)).text_color(foreground);
                if current == Some((i, j)) {
                    run.bg(spoken);
                } else if matches(word) {
                    run.bg(found).font_bold();
                } else if probability < UNSURE_WORD {
                    run.bg(unsure);
                }
            }
        }
    })
    .line_height(26)
    .selectable()
    .clicked_key()?;
    let segment = segments.get(clicked.0)?;
    let word = segment.words.get(clicked.1);
    Some(WordClick {
        segment: paragraph.segments.start + clicked.0,
        word: clicked.1,
        start: word.map_or(segment.start, |w| w.start),
        end: word.map_or(segment.end, |w| w.end),
        unsure: word.is_some_and(|w| w.probability < UNSURE_WORD),
    })
}

/// A click on a word of the transcript.
struct WordClick {
    /// The segment, by its index in the transcript, and the word within it.
    segment: usize,
    word: usize,
    start: f32,
    end: f32,
    /// Whisper was unsure of it: offer corrections instead of only playing.
    unsure: bool,
}

/// An uncertain word being corrected, with the suggestions for it.
struct Correction {
    segment: usize,
    word: usize,
    original: String,
    /// The sentence it stands in.
    context: String,
    alternatives: Vec<String>,
    loading: bool,
    custom: String,
}

/// A labelled progress bar, or `waiting` in its place while a step reports no progress yet.
impl Transcriber {
    /// Lists the learned voices and learns a new one from a short recording.
    fn voices_dialog(&mut self, ui: &mut Ui<'_>) {
        if let Some(recording) = &self.voice_recording {
            if self.level_sampled.elapsed() >= Duration::from_millis(60) {
                self.level_sampled = Instant::now();
                self.levels.push_back(recording.level());
                while self.levels.len() > 48 {
                    self.levels.pop_front();
                }
            }
            ui.request_repaint_after(Duration::from_millis(60));
        }
        let mut delete: Option<String> = None;
        let mut start = false;
        let mut stop = false;
        ui.dialog("voices").title(tr!("Stimmen", "Voices")).children(|ui| {
            ui.column().w(460).gap(12).children(|ui| {
                ui.text(tr!("Gelernte Stimmen bekommen in Transkripten automatisch ihren Namen.", "Learned voices get their name in transcripts automatically."))
                    .muted()
                    .text_sm();
                if self.voices.is_empty() {
                    ui.text(tr!("Noch keine Stimme gelernt.", "No voice learned yet.")).muted();
                }
                for voice in &self.voices {
                    ui.key(&voice.name, |ui| {
                        ui.row().w_fill().gap(8).items_center().children(|ui| {
                            ui.icon(IconName::User);
                            ui.text(&voice.name);
                            ui.text(voice.extent()).muted().text_sm();
                            ui.spacer();
                            if ui.button("").icon(IconName::Trash).ghost().small().tooltip(tr!("Löschen", "Delete")).clicked() {
                                delete = Some(voice.name.clone());
                            }
                        });
                    });
                }
                ui.separator();
                ui.text(tr!("Neue Stimme", "New voice")).font_weight(FontWeight::SEMIBOLD);
                ui.text(tr!("Etwa 30 Sekunden frei sprechen oder etwas vorlesen, möglichst mit dem Mikrofon, das du sonst auch nutzt.", "Speak freely or read something aloud for about 30 seconds, ideally with the microphone you usually use."))
                    .muted()
                    .text_sm();
                ui.row().w_fill().gap(8).items_center().children(|ui| {
                    ui.text_input(&mut self.voice_name)
                        .placeholder("Name")
                        .w_fill()
                        .disabled(self.voice_recording.is_some() || self.learning);
                    match &self.voice_recording {
                        Some(r) => {
                            let label = tr!("Stopp  {}", "Stop  {}", clock(r.elapsed().as_secs_f32()));
                            stop = ui.button(label).icon(IconName::Stop).danger().clicked();
                        }
                        None => {
                            let blocked = self.voice_name.trim().is_empty()
                                || self.learning
                                || self.recording.is_some();
                            start = ui
                                .button(tr!("Aufnehmen", "Record"))
                                .icon(IconName::Mic)
                                .primary()
                                .loading(self.learning)
                                .disabled(blocked)
                                .clicked();
                        }
                    }
                });
                if self.voice_recording.is_some() {
                    level_meter(ui, &self.levels, 240.0, 32.0);
                }
                if self.learning {
                    ui.text(tr!("Stimme wird gelernt…", "Learning the voice…")).muted().text_sm();
                }
            });
        });
        if let Some(name) = delete {
            match voices::delete(&name) {
                Ok(()) => self.voices = voices::load(),
                Err(e) => self.error = Some(tr!("Stimme löschen: {e:#}", "Deleting the voice: {e:#}", e = e)),
            }
        }
        if start {
            let path = std::env::temp_dir().join("transcriber-stimme.wav");
            let notify = self.notify(ui);
            self.levels.clear();
            self.voice_recording =
                Some(Recording::start(path, move |r| notify.send(Event::VoiceRecorded(r))));
        }
        if stop {
            if let Some(r) = self.voice_recording.take() {
                r.stop();
            }
        }
    }
}

fn progress_line(ui: &mut Ui<'_>, label: &str, fraction: f32, waiting: Option<&str>) {
    ui.row().w_fill().gap(12).items_center().children(|ui| {
        ui.column().w(72).children(|ui| {
            ui.text(label).muted().text_sm();
        });
        match waiting {
            Some(text) => {
                ui.row().w_fill().gap(8).items_center().children(|ui| {
                    ui.spinner();
                    ui.text(text).muted().text_sm();
                });
            }
            None => {
                ui.progress(fraction as f64).w_fill();
                ui.column().w(44).items_end().children(|ui| {
                    ui.text(percent(fraction)).mono().text_sm();
                });
            }
        }
    });
}

/// A warning badge on a paragraph whose speaker is uncertain, with the likeliest speakers in
/// its tooltip.
fn certainty(ui: &mut Ui<'_>, doc: &Doc, paragraph: &Paragraph, speaker: usize) {
    let probabilities = doc.probabilities(paragraph);
    let Some(&p) = probabilities.get(speaker) else { return };
    if p >= speakers::UNCERTAIN_BELOW {
        return;
    }
    let mut ranked: Vec<(usize, f32)> = probabilities.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let tip = ranked
        .iter()
        .take(3)
        .map(|(sp, p)| format!("{}: {}", doc.name(*sp), percent(*p)))
        .collect::<Vec<_>>()
        .join("\n");
    ui.badge(tr!("unsicher · {}", "uncertain · {}", percent(p))).warning().tooltip(tip);
}

fn speaker_dot(ui: &mut Ui<'_>, speaker: usize) {
    ui.canvas(10, 10).paint(|p| {
        p.rounded(Rect::new(0.0, 0.0, 10.0, 10.0), 5.0, speaker_color(speaker));
    });
}

/// Bars of the recent input level, newest on the right.
fn level_meter(ui: &mut Ui<'_>, levels: &VecDeque<f32>, width: impl Into<cpui::Sizing>, height: f32) {
    ui.canvas(width, height).paint(|p| {
        let (w, h) = p.size();
        // Before its first layout the canvas has no size.
        if w < 1.0 || h < 2.0 {
            return;
        }
        let theme = p.theme();
        let (accent, track) = (theme.accent, theme.muted);
        let slots = 48;
        let bar = w / slots as f32;
        for i in 0..slots {
            let x = i as f32 * bar;
            p.rounded(Rect::new(x + 1.0, h / 2.0 - 1.0, bar - 2.0, 2.0), 1.0, track);
        }
        let offset = slots - levels.len().min(slots);
        for (i, level) in levels.iter().enumerate() {
            // Square root lifts quiet speech into view.
            let height = (level.sqrt() * h).clamp(2.0, h);
            let x = (offset + i) as f32 * bar;
            p.rounded(Rect::new(x + 1.0, (h - height) / 2.0, bar - 2.0, height), 1.5, accent);
        }
    });
}

fn file_name(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

impl App for Transcriber {
    fn update(&mut self, app: &mut cpui::AppControl<'_>) {
        let Some(instance) = &self.instance else { return };
        instance.wake_with(app.waker());
        let mut any = false;
        for activation in instance.activations() {
            let commands = remote_commands(activation.args(), activation.cwd());
            // Toggles work in the background; dictation pastes into the window in front.
            let background = |c: &Remote| matches!(c, Remote::ToggleRecording | Remote::ToggleDictation);
            if commands.iter().any(|c| !background(c)) || commands.is_empty() {
                app.focus_window(cpui::Window::MAIN);
            }
            self.remote.extend(commands);
            any = true;
        }
        if any {
            // The commands need the interface; draw a frame.
            app.waker().wake();
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        for command in std::mem::take(&mut self.remote) {
            match command {
                Remote::ToggleRecording if self.recording.is_some() => self.stop_recording(),
                Remote::ToggleRecording if self.busy.is_none() => self.start_recording(ui),
                Remote::Open(path) if self.recording.is_none() => self.enqueue(ui, [path]),
                Remote::ToggleDictation => self.toggle_dictation(ui),
                _ => {}
            }
        }
        self.handle_events(ui);
        self.save_settings();
        if self.error.is_some() && self.error != self.logged_error {
            log::line(format_args!("Fehler: {}", self.error.as_deref().unwrap_or_default()));
            self.logged_error = self.error.clone();
        }
        if let Some(path) = self.open_at_start.take() {
            self.enqueue(ui, [path]);
        }
        let dropped = ui.dropped_files().to_vec();
        if !dropped.is_empty() && self.recording.is_none() {
            self.enqueue(ui, dropped);
        }
        self.voices_dialog(ui);
        ui.row().fill().items_stretch().children(|ui| {
            self.sidebar(ui);
            ui.column().fill().p(24).gap(16).children(|ui| {
                self.header(ui);
                self.model_notice(ui);
                self.controls(ui);
                self.transcript(ui);
            });
        });
        // Save a changed transcript a second after it changed, so typing a name saves once.
        if self.player.as_ref().is_some_and(Player::finished) {
            self.player = None;
        }
        if let (Some(player), Some(stop)) = (&self.player, self.stop_at) {
            if player.position() >= stop {
                self.player = None;
                self.stop_at = None;
            }
        }
        if self.player.is_some() {
            ui.request_repaint_after(Duration::from_millis(100));
        }
        let dirty = self.doc.as_ref().is_some_and(|d| d.dirty);
        if dirty {
            if self.changed_at.elapsed() >= Duration::from_secs(1) {
                self.save_doc();
            } else {
                ui.request_repaint_after(Duration::from_millis(1100));
            }
        } else {
            self.changed_at = Instant::now();
        }
    }
}

fn main() -> Result<(), cpui::Error> {
    gpu::relaunch_if_wanted(settings::load().gpu_speakers);
    log::catch_panics();
    // A second launch hands its arguments to the running app and ends.
    let instance = match cpui_desktop::SingleInstance::acquire("io.github.sipemu.transcriber") {
        Ok(cpui_desktop::Acquired::Held(instance)) => Some(instance),
        Ok(cpui_desktop::Acquired::Forwarded) => return Ok(()),
        Err(e) => {
            eprintln!("Einzelinstanz nicht möglich: {e}");
            None
        }
    };
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let cwd = std::env::current_dir().unwrap_or_default();
    // The app id matches the start menu entry, transcriber.desktop, so the desktop shows its icon.
    lang::set(&settings::load().interface);
    let mut options = Options::new("Transcriber").locale(lang::locale()).app_id("transcriber").size(1320, 860).min_size(1080, 600);
    if let Ok(icon) = cpui::Bitmap::from_png(include_bytes!("../assets/transcriber-64.png")) {
        options = options.icon(icon);
    }
    let app = Transcriber { instance, remote: remote_commands(&args, &cwd), ..Transcriber::default() };
    cpui::run(options, app)
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe::Segment;

    #[test]
    fn reads_commands_from_the_command_line() {
        let args: Vec<std::ffi::OsString> = ["--toggle-recording", "talk.mp3", "--show"].iter().map(Into::into).collect();
        let commands = remote_commands(&args, Path::new("/home/a"));
        assert_eq!(commands, [Remote::ToggleRecording, Remote::Open("/home/a/talk.mp3".into()), Remote::Show]);
    }

    #[test]
    fn finds_times_in_a_summary() {
        let parts = split_times("Ben übernimmt das [03:12], Abschluss [1:02:03] und [Notiz].");
        let times: Vec<_> = parts.iter().filter_map(|(_, t)| *t).collect();
        assert_eq!(times, [192, 3723]);
        assert_eq!(parts.iter().map(|(text, _)| *text).collect::<String>(), "Ben übernimmt das [03:12], Abschluss [1:02:03] und [Notiz].");
    }

    /// Renders a transcription in progress to `TRANSCRIBER_SNAPSHOT` (a PPM file); run with
    /// `--ignored`.
    #[test]
    #[ignore]
    fn snapshot_while_busy() {
        let mut app = Transcriber { open_at_start: None, ..Transcriber::default() };
        app.busy = Some(Busy {
            stage: "Transkription läuft…",
            recognition: 0.42,
            diarization: Some(0.0),
            matching: None,
            diarization_started: None,
            started: Instant::now() - Duration::from_secs(75),
            cancel: Arc::new(AtomicBool::new(false)),
        });
        let segments = [
            "Guten Morgen, wir fangen mit dem Budget an.",
            "Das letzte Quartal lag über dem Plan, vor allem wegen des Exports.",
            "Ja, dazu habe ich eine Frage zu den Zahlen aus Frankreich.",
        ];
        app.doc = Some(Doc {
            source: PathBuf::from("aufnahme-2026-12-10-203034.wav"),
            duration: 3240.0,
            segments: segments
                .iter()
                .enumerate()
                .map(|(i, t)| Segment {
                    start: i as f32 * 6.0,
                    end: i as f32 * 6.0 + 5.0,
                    text: t.to_string(),
                    ..Segment::default()
                })
                .collect(),
            names: Vec::new(),
            embeddings: Vec::new(),
            recognized: Vec::new(),
            finished: false,
            ..Doc::default()
        });
        let mut target = cpui::Offscreen::new(1040.0, 780.0, 1.0).unwrap();
        let mut ctx = cpui::Context::new(cpui::Theme::light());
        for _ in 0..3 {
            ctx.frame(&mut target, &mut app);
        }
        let shot = target.snapshot();
        let mut ppm = format!("P6 {} {} 255\n", shot.width, shot.height).into_bytes();
        for p in &shot.pixels {
            ppm.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, *p as u8]);
        }
        std::fs::write(std::env::var("TRANSCRIBER_SNAPSHOT").unwrap(), ppm).unwrap();
    }
}

#[cfg(test)]
mod finished_tests {
    use super::*;
    use transcribe::Segment;

    /// Renders a finished transcript with an uncertain paragraph to `TRANSCRIBER_SNAPSHOT`;
    /// run with `--ignored`.
    #[test]
    #[ignore]
    fn snapshot_finished() {
        if let Ok(language) = std::env::var("TRANSCRIBER_LANG") {
            lang::set(&language);
        }
        let mut app = Transcriber { open_at_start: None, ..Transcriber::default() };
        let german = [
            (0, 0.97, "Guten Morgen, wir fangen mit dem Budget an. Das letzte Quartal lag über dem Plan."),
            (1, 0.93, "Ja, dazu habe ich eine Frage zu den Zahlen aus Frankreich."),
            (2, 0.58, "Die kommen erst nächste Woche, die Buchhaltung ist noch nicht fertig."),
            (0, 0.95, "Gut, dann nehmen wir das in die nächste Runde mit."),
        ];
        // With `TRANSCRIBER_LANG=en`, an English meeting, as for the README's screenshot.
        let english = [
            (0, 0.97, "Good morning, let's start with the budget. Last quarter came in above the plan."),
            (1, 0.93, "Yes, I have a question about the figures from France."),
            (2, 0.58, "They arrive next week, accounting hasn't closed the month yet."),
            (0, 0.95, "Fine, then we take it to the next meeting."),
        ];
        let lines = if lang::english() { english } else { german };
        if lang::english() {
            app.language = "en";
        }
        let segments = lines
            .iter()
            .enumerate()
            .map(|(i, (sp, p, t))| {
                let mut probabilities = vec![(1.0 - p) / 2.0; 3];
                probabilities[*sp] = *p;
                Segment {
                    start: i as f32 * 21.0,
                    end: i as f32 * 21.0 + 18.0,
                    text: t.to_string(),
                    speaker: Some(*sp),
                    probabilities,
                    overlap: (i == 2).then_some(0),
                    words: t
                        .split(' ')
                        .enumerate()
                        .map(|(k, w)| transcribe::Word {
                            start: i as f32 * 21.0 + k as f32 * 0.5,
                            end: i as f32 * 21.0 + k as f32 * 0.5 + 0.4,
                            text: w.into(),
                            // "Buchhaltung" and "Plan." were hard to make out.
                            probability: if w.starts_with("Buchhaltung") || w == "accounting" || w == "Plan." || w == "plan." { 0.2 } else { 0.9 },
                        })
                        .collect(),
                    ..Segment::default()
                }
            })
            .collect();
        app.doc = Some(Doc {
            source: PathBuf::from("aufnahme-2026-12-10-203034.ogg"),
            duration: 3240.0,
            segments,
            names: if lang::english() {
                vec!["Anna".into(), "Ben".into(), "Speaker 3".into()]
            } else {
                vec!["Anna".into(), "Sprecher 2".into(), "Sprecher 3".into()]
            },
            embeddings: Vec::new(),
            recognized: vec![Some(("Anna".into(), 0.71)), None, None],
            finished: true,
            ..Doc::default()
        });
        app.search = std::env::var("TRANSCRIBER_SEARCH").unwrap_or_else(|_| "frankreich".into());
        app.appearance_applied = true;
        let doc = app.doc.as_mut().unwrap();
        if let Ok(file) = std::env::var("TRANSCRIBER_SUMMARY_FILE") {
            doc.summary = std::fs::read_to_string(file).ok();
        } else if std::env::var("TRANSCRIBER_SUMMARY").is_ok() {
            doc.summary = Some("## Zusammenfassung\nDas Budget lag über dem Plan, die Zahlen aus Frankreich fehlen noch [00:21].\n## Beschlüsse\n- Thema in die nächste Runde [01:03]\n## Aufgaben\n- Buchhaltung: Zahlen Frankreich liefern – nächste Woche [00:42]".into());
        }
        if lang::english() {
            doc.details.title = "Budget review Q4".into();
        }
        doc.duration = 90.0;
        doc.peaks = (0..doc::PEAKS).map(|i| ((i as f32 * 0.05).sin().abs() * 0.8 + 0.1) * if (i / 300) % 3 == 2 { 0.2 } else { 1.0 }).collect();
        if std::env::var("TRANSCRIBER_DIALOG").as_deref() == Ok("details") {
            app.details = Some(doc::Details { place: "Vereinsheim".into(), occasion: "Abteilungssitzung".into(), ..Default::default() });
        }
        // With a calendar in the settings, the details dialog shows its events around the start.
        if std::env::var("TRANSCRIBER_DIALOG").as_deref() == Ok("details") && !app.calendar.is_empty() {
            let at = app.doc.as_ref().and_then(Doc::began).unwrap();
            app.calendar_choices = Some(calendar::load(&app.calendar).map(|t| calendar::around(&t, at)).map_err(|e| e.to_string()));
        }
        if std::env::var("TRANSCRIBER_DIALOG").as_deref() == Ok("dictations") {
            app.dictation_history = Some(dictation::history());
        }
        if std::env::var("TRANSCRIBER_DIALOG").as_deref() == Ok("correct") {
            app.correction = Some(Correction {
                segment: 2,
                word: 6,
                original: "Buchhaltung".into(),
                context: "Die kommen erst nächste Woche, die Buchhaltung ist noch nicht fertig.".into(),
                alternatives: vec!["Buchhaltung".into(), "Haushaltung".into()],
                loading: true,
                custom: String::new(),
            });
        }
        if std::env::var("TRANSCRIBER_EMPTY").is_ok() {
            app.doc = None;
        }
        // `TRANSCRIBER_HEIGHT` renders taller, to see all of a long dialog.
        let height = std::env::var("TRANSCRIBER_HEIGHT").ok().and_then(|h| h.parse().ok()).unwrap_or(860.0);
        let mut target = cpui::Offscreen::new(1320.0, height, 1.0).unwrap();
        let theme = if std::env::var("TRANSCRIBER_DARK").is_ok() { cpui::Theme::dark() } else { cpui::Theme::light() };
        let mut ctx = cpui::Context::new(theme);
        // `TRANSCRIBER_DIALOG` names a dialog to show open.
        struct WithDialog(Transcriber, Option<String>);
        impl App for WithDialog {
            fn ui(&mut self, ui: &mut Ui<'_>) {
                if let Some(key) = self.1.take() {
                    ui.open_dialog(key.as_str());
                }
                self.0.ui(ui);
            }
        }
        let mut app = WithDialog(app, std::env::var("TRANSCRIBER_DIALOG").ok());
        // Popups fade in; wait them out.
        for _ in 0..8 {
            ctx.frame(&mut target, &mut app);
            std::thread::sleep(Duration::from_millis(60));
        }
        let shot = target.snapshot();
        let mut ppm = format!("P6 {} {} 255\n", shot.width, shot.height).into_bytes();
        for p in &shot.pixels {
            ppm.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, *p as u8]);
        }
        std::fs::write(std::env::var("TRANSCRIBER_SNAPSHOT").unwrap(), ppm).unwrap();
    }
}

#[cfg(test)]
mod live_tests {
    use super::*;

    /// Records from the microphone for two seconds while drawing the UI, as a click on
    /// "Aufnahme starten" does; run with `--ignored`.
    #[test]
    #[ignore]
    fn recording_draws() {
        let mut app = Transcriber { open_at_start: None, appearance_applied: true, ..Transcriber::default() };
        let mut target = cpui::Offscreen::new(1320.0, 520.0, 1.0).unwrap();
        let mut ctx = cpui::Context::new(cpui::Theme::light());
        let path = std::env::temp_dir().join("transcriber-ui-test.wav");
        app.recording = Some(Recording::start(path, |r| {
            let _ = r.map(|p| std::fs::remove_file(p));
        }));
        for _ in 0..30 {
            ctx.frame(&mut target, &mut app);
            std::thread::sleep(Duration::from_millis(70));
        }
        assert!(!app.levels.is_empty());
        if let Ok(path) = std::env::var("TRANSCRIBER_SNAPSHOT") {
            let shot = target.snapshot();
            let mut ppm = format!("P6 {} {} 255\n", shot.width, shot.height).into_bytes();
            for p in &shot.pixels {
                ppm.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, *p as u8]);
            }
            std::fs::write(path, ppm).unwrap();
        }
        app.recording.take().unwrap().stop();
    }

    /// Queues two files through the real UI offscreen, in a data folder of its own that shares
    /// the models, and checks both land in the history; run with `--ignored`.
    #[test]
    #[ignore]
    #[cfg(unix)]
    fn transcribes_a_queue() {
        let real = download::data_dir();
        let dir = std::env::temp_dir().join("transcriber-queue-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for sub in ["models", "sprecher"] {
            std::os::unix::fs::symlink(real.join(sub), dir.join(sub)).unwrap();
        }
        // SAFETY: no other thread reads the environment yet.
        unsafe { std::env::set_var("TRANSCRIBER_DATA", &dir) };
        let files: Vec<PathBuf> =
            std::env::var("TRANSCRIBER_FILES").unwrap().split(',').map(PathBuf::from).collect();
        let mut app = Transcriber { open_at_start: None, appearance_applied: true, ..Transcriber::default() };
        app.speakers = Speakers::Off;
        let mut target = cpui::Offscreen::new(1320.0, 860.0, 1.0).unwrap();
        let mut ctx = cpui::Context::new(cpui::Theme::light());
        struct Enqueue(Transcriber, Vec<PathBuf>);
        impl App for Enqueue {
            fn ui(&mut self, ui: &mut Ui<'_>) {
                let files = std::mem::take(&mut self.1);
                if !files.is_empty() {
                    self.0.enqueue(ui, files);
                }
                self.0.ui(ui);
            }
        }
        let mut app = Enqueue(app, files.clone());
        for _ in 0..240 {
            ctx.frame(&mut target, &mut app);
            if app.0.busy.is_none() && app.0.queue.is_empty() && app.0.history.len() == files.len() {
                break;
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        let titles: Vec<String> = app.0.history.iter().map(|e| e.title.clone()).collect();
        println!("history: {titles:?}, error {:?}", app.0.error);
        assert_eq!(titles.len(), files.len());
    }

    /// Transcribes `TRANSCRIBER_SAMPLE` through the real UI offscreen and prints the progress
    /// the user would see each second; run with `--ignored`.
    #[test]
    #[ignore]
    fn progress_moves() {
        let sample = std::env::var("TRANSCRIBER_SAMPLE").unwrap();
        let mut app = Transcriber::default();
        app.open_at_start = Some(PathBuf::from(sample));
        let mut target = cpui::Offscreen::new(1040.0, 780.0, 1.0).unwrap();
        let mut ctx = cpui::Context::new(cpui::Theme::light());
        for second in 0..40 {
            ctx.frame(&mut target, &mut app);
            match (&app.busy, &app.doc) {
                (Some(b), Some(d)) => println!(
                    "{second:2}s {} text {:.0}% speakers {:?} segments {}",
                    b.stage,
                    b.recognition * 100.0,
                    b.diarization.map(|d| (d * 100.0) as u32),
                    d.segments.len()
                ),
                _ => {
                    println!("{second:2}s done, error {:?}", app.error);
                    break;
                }
            }
            std::thread::sleep(Duration::from_secs(1));
        }
    }
}
