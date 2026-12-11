//! Desktop app: record from the microphone or open an audio file, transcribe it with Whisper and
//! tell the speakers apart, all on this computer.

mod diarize;
mod download;
mod pipeline;
mod recorder;
mod speakers;
mod transcribe;
mod voices;

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use anyhow::Result;
use cpui::{App, Color, FileDialog, FontWeight, IconName, Options, Rect, Ui, Waker};

use download::data_dir;
use pipeline::{Settings, Speakers, Transcript, Update};
use recorder::Recording;
use transcribe::{Engine, MODELS, Model, Segment, clock};
use voices::Voice;

const LANGUAGES: [(&str, &str); 6] = [
    ("de", "Deutsch"),
    ("en", "Englisch"),
    ("auto", "Automatisch"),
    ("fr", "Französisch"),
    ("es", "Spanisch"),
    ("it", "Italienisch"),
];

const SPEAKER_MODES: [(Speakers, &str); 7] = [
    (Speakers::Auto, "Automatisch"),
    (Speakers::Count(2), "2 Personen"),
    (Speakers::Count(3), "3 Personen"),
    (Speakers::Count(4), "4 Personen"),
    (Speakers::Count(5), "5 Personen"),
    (Speakers::Count(6), "6 Personen"),
    (Speakers::Off, "Aus"),
];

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

/// The transcript on screen.
struct Doc {
    source: PathBuf,
    duration: f32,
    segments: Vec<Segment>,
    /// Editable names, one per speaker.
    names: Vec<String>,
    /// Voice embedding per segment, for merging speakers.
    embeddings: Vec<Option<Vec<f32>>>,
    /// Per speaker, the learned voice it was recognized as and the similarity.
    recognized: Vec<Option<(String, f32)>>,
    finished: bool,
}

/// Consecutive segments of one speaker, shown as one paragraph.
struct Paragraph {
    start: f32,
    speaker: Option<usize>,
    segments: std::ops::Range<usize>,
}

impl Doc {
    fn paragraphs(&self) -> Vec<Paragraph> {
        let mut paragraphs: Vec<Paragraph> = Vec::new();
        let mut length = 0;
        for (i, s) in self.segments.iter().enumerate() {
            if let Some(last) = paragraphs.last_mut() {
                let previous = &self.segments[i - 1];
                let same_speaker = last.speaker == s.speaker;
                // Without speakers, pauses and length make the paragraphs.
                let pause = s.start - previous.end > if s.speaker.is_some() { 8.0 } else { 2.0 };
                let sentence_end = previous.text.ends_with(['.', '?', '!']);
                if same_speaker && !pause && !(length > 700 && sentence_end) {
                    last.segments.end = i + 1;
                    length += s.text.len();
                    continue;
                }
            }
            paragraphs.push(Paragraph { start: s.start, speaker: s.speaker, segments: i..i + 1 });
            length = s.text.len();
        }
        paragraphs
    }

    fn text_of(&self, paragraph: &Paragraph) -> String {
        let mut text = String::new();
        for s in &self.segments[paragraph.segments.clone()] {
            if !text.is_empty() && !s.text.starts_with([',', '.', '?', '!']) {
                text.push(' ');
            }
            text.push_str(&s.text);
        }
        text
    }

    /// The mean probability per speaker over the paragraph's segments, longer ones counting
    /// more; empty when the segments have none, as after a manual assignment.
    fn probabilities(&self, paragraph: &Paragraph) -> Vec<f32> {
        let mut sum = vec![0.0f32; self.names.len()];
        let mut weight = 0.0;
        for s in &self.segments[paragraph.segments.clone()] {
            if s.probabilities.len() == sum.len() {
                let w = s.end - s.start;
                sum.iter_mut().zip(&s.probabilities).for_each(|(a, p)| *a += p * w);
                weight += w;
            }
        }
        if weight == 0.0 {
            return Vec::new();
        }
        sum.iter().map(|p| p / weight).collect()
    }

    /// Speaking time per speaker in seconds.
    fn speaking_time(&self) -> Vec<f32> {
        let mut time = vec![0.0; self.names.len()];
        for s in &self.segments {
            if let Some(t) = s.speaker.and_then(|sp| time.get_mut(sp)) {
                *t += s.end - s.start;
            }
        }
        time
    }

    /// Gives the paragraph's segments to `speaker`; a choice by hand counts as certain.
    fn reassign(&mut self, segments: std::ops::Range<usize>, speaker: usize) {
        for s in &mut self.segments[segments] {
            s.speaker = Some(speaker);
            s.probabilities.clear();
            if s.overlap == Some(speaker) {
                s.overlap = None;
            }
        }
    }

    /// The other speakers talking at the same time somewhere in the paragraph.
    fn overlaps(&self, paragraph: &Paragraph) -> Vec<usize> {
        let mut others: Vec<usize> = Vec::new();
        for s in &self.segments[paragraph.segments.clone()] {
            if let Some(o) = s.overlap.filter(|o| !others.contains(o)) {
                others.push(o);
            }
        }
        others
    }

    /// The mean voice of `speaker`, to be learned under its name.
    fn voice_of(&self, speaker: usize) -> Option<Voice> {
        let centroids = speakers::centroids(&self.segments, &self.embeddings, self.names.len());
        let embedding = centroids.into_iter().nth(speaker).flatten()?;
        Some(Voice { name: self.names[speaker].trim().to_string(), embedding })
    }

    fn merge(&mut self, from: usize, into: usize) {
        // Rescoring would undo the assignments made by hand.
        let manual: Vec<usize> = (0..self.segments.len())
            .filter(|&i| self.segments[i].probabilities.is_empty())
            .collect();
        let speakers = self.names.len();
        speakers::merge(&mut self.segments, &self.embeddings, from, into, speakers);
        for i in manual {
            self.segments[i].probabilities.clear();
        }
        self.names.remove(from);
        if from < self.recognized.len() {
            self.recognized.remove(from);
        }
    }

    fn name(&self, speaker: usize) -> &str {
        self.names.get(speaker).map_or("?", String::as_str)
    }

    /// The transcript as plain text, Markdown or SubRip subtitles, chosen by the file extension.
    fn export(&self, extension: &str) -> String {
        let mut out = String::new();
        match extension {
            "srt" => {
                for (i, s) in self.segments.iter().enumerate() {
                    let speaker = s.speaker.map(|sp| format!("{}: ", self.name(sp))).unwrap_or_default();
                    let _ = writeln!(
                        out,
                        "{}\n{} --> {}\n{speaker}{}\n",
                        i + 1,
                        srt_time(s.start),
                        srt_time(s.end),
                        s.text
                    );
                }
            }
            "md" => {
                let _ = writeln!(out, "# {}\n", file_name(&self.source));
                for p in self.paragraphs() {
                    match p.speaker {
                        Some(sp) => {
                            let _ = writeln!(out, "**{}** · _{}_  ", self.name(sp), clock(p.start));
                        }
                        None => {
                            let _ = writeln!(out, "_{}_  ", clock(p.start));
                        }
                    }
                    let _ = writeln!(out, "{}\n", self.text_of(&p));
                }
            }
            _ => {
                for p in self.paragraphs() {
                    match p.speaker {
                        Some(sp) => {
                            let _ = writeln!(out, "[{}] {}:", clock(p.start), self.name(sp));
                        }
                        None => {
                            let _ = writeln!(out, "[{}]", clock(p.start));
                        }
                    }
                    let _ = writeln!(out, "{}\n", self.text_of(&p));
                }
            }
        }
        out.trim_end().to_string() + "\n"
    }
}

fn srt_time(seconds: f32) -> String {
    let ms = (seconds.max(0.0) * 1000.0) as u64;
    format!("{:02}:{:02}:{:02},{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

struct Transcriber {
    model: Model,
    language: &'static str,
    speakers: Speakers,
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
    voices: Vec<Voice>,
    /// The name for the voice being learned.
    voice_name: String,
    voice_recording: Option<Recording>,
    learning: bool,
    engine: Engine,
    sender: Sender<Event>,
    events: Receiver<Event>,
}

impl Default for Transcriber {
    fn default() -> Self {
        let (sender, events) = channel();
        // The best model that is already downloaded, else the recommended one.
        let model = MODELS.iter().copied().find(Model::is_downloaded).unwrap_or(MODELS[0]);
        Transcriber {
            model,
            language: "de",
            speakers: Speakers::Auto,
            recording: None,
            levels: VecDeque::new(),
            level_sampled: Instant::now(),
            busy: None,
            download: None,
            error: None,
            notice: None,
            doc: None,
            open_at_start: std::env::args_os().nth(1).map(PathBuf::from),
            voices: voices::load(),
            voice_name: String::new(),
            voice_recording: None,
            learning: false,
            engine: Engine::default(),
            sender,
            events,
        }
    }
}

impl Transcriber {
    fn notify(&self, ui: &Ui<'_>) -> Notify {
        Notify { sender: self.sender.clone(), waker: ui.waker() }
    }

    fn handle_events(&mut self, ui: &mut Ui<'_>) {
        while let Ok(event) = self.events.try_recv() {
            match event {
                Event::Recorded(Ok(path)) => self.start_transcription(ui, path),
                Event::Recorded(Err(e)) => self.error = Some(format!("Aufnahme: {e:#}")),
                Event::Job(update) => self.apply(update),
                Event::Finished(result) => self.finish(ui, result),
                Event::VoiceRecorded(Ok(path)) => {
                    let name = self.voice_name.trim().to_string();
                    let notify = self.notify(ui);
                    self.learning = true;
                    std::thread::spawn(move || {
                        let result = voices::learn(&name, &path);
                        let _ = std::fs::remove_file(&path);
                        notify.send(Event::VoiceLearned(result));
                    });
                }
                Event::VoiceRecorded(Err(e)) => self.error = Some(format!("Aufnahme: {e:#}")),
                Event::VoiceLearned(result) => {
                    self.learning = false;
                    match result.and_then(|v| voices::save(&v).map(|()| v)) {
                        Ok(voice) => {
                            ui.toast(format_args!("Stimme „{}“ gelernt", voice.name));
                            self.voice_name.clear();
                            self.voices = voices::load();
                        }
                        Err(e) => self.error = Some(format!("Stimme lernen: {e:#}")),
                    }
                }
                Event::Download(fraction) => self.download = Some(fraction),
                Event::Downloaded(result) => {
                    self.download = None;
                    match result {
                        Ok(()) => {
                            ui.toast(format_args!("Modell {} ist bereit", self.model.name));
                        }
                        Err(e) => self.error = Some(format!("Download: {e:#}")),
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
        let busy = self.busy.take();
        let Some(doc) = &mut self.doc else { return };
        match result {
            Ok(transcript) => {
                doc.segments = transcript.segments;
                doc.embeddings = transcript.embeddings;
                doc.names = (0..transcript.speakers)
                    .map(|i| match transcript.recognized.get(i) {
                        Some(Some((name, _))) => name.clone(),
                        _ => format!("Sprecher {}", i + 1),
                    })
                    .collect();
                doc.recognized = transcript.recognized;
                doc.finished = true;
                self.notice = transcript
                    .speaker_error
                    .map(|e| format!("Sprecher konnten nicht getrennt werden: {e}"));
                if doc.segments.is_empty() {
                    ui.toast("Keine Sprache erkannt");
                } else {
                    let seconds = busy.map_or(0, |b| b.started.elapsed().as_secs());
                    ui.toast(format_args!(
                        "Fertig: {} Audio in {} transkribiert",
                        clock(doc.duration),
                        clock(seconds as f32)
                    ));
                }
                // A recording keeps its transcript beside it.
                if doc.source.starts_with(data_dir().join("aufnahmen")) && !doc.segments.is_empty() {
                    let _ = std::fs::write(doc.source.with_extension("txt"), doc.export("txt"));
                }
            }
            Err(e) => {
                doc.finished = true;
                if busy.is_some_and(|b| b.cancel.load(Ordering::Relaxed)) {
                    ui.toast("Transkription abgebrochen");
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
        self.recording = Some(Recording::start(path, move |r| notify.send(Event::Recorded(r))));
    }

    fn start_transcription(&mut self, ui: &Ui<'_>, file: PathBuf) {
        if !self.model.is_downloaded() {
            self.error = Some(format!(
                "Das Modell {} fehlt; bitte zuerst herunterladen. Die Datei liegt unter {}",
                self.model.name,
                file.display()
            ));
            return;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let settings = Settings {
            model: self.model,
            language: (self.language != "auto").then_some(self.language),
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
            stage: "Wird vorbereitet…",
            recognition: 0.0,
            diarization: (self.speakers != Speakers::Off).then_some(0.0),
            matching: None,
            diarization_started: None,
            started: Instant::now(),
            cancel,
        });
        self.doc = Some(Doc {
            source: file,
            duration: 0.0,
            segments: Vec::new(),
            names: Vec::new(),
            embeddings: Vec::new(),
            recognized: Vec::new(),
            finished: false,
        });
    }

    fn header(&mut self, ui: &mut Ui<'_>) {
        let locked = self.busy.is_some() || self.download.is_some() || self.recording.is_some();
        let models: Vec<(Model, String)> = MODELS
            .iter()
            .map(|m| {
                let mark = if m.is_downloaded() { "" } else { "  ↓" };
                (*m, format!("{}{mark}", m.name))
            })
            .collect();
        ui.row().w_fill().gap(16).items_end().children(|ui| {
            ui.column().gap(2).children(|ui| {
                ui.title("Transcriber");
                ui.text("Aufnehmen, transkribieren, Sprecher trennen – alles auf diesem Rechner")
                    .muted()
                    .text_sm();
            });
            ui.spacer();
            ui.column().gap(4).children(|ui| {
                ui.text("Modell").muted().text_sm();
                ui.select(&mut self.model, &models).w(290).disabled(locked);
            });
            ui.column().gap(4).children(|ui| {
                ui.text("Sprache").muted().text_sm();
                ui.select(&mut self.language, &LANGUAGES).w(150).disabled(self.busy.is_some());
            });
            ui.column().gap(4).children(|ui| {
                ui.text("Sprecher").muted().text_sm();
                ui.select(&mut self.speakers, &SPEAKER_MODES)
                    .w(150)
                    .disabled(self.busy.is_some())
                    .tooltip("Personenzahl vorgeben, wenn bekannt: das trennt deutlich besser");
            });
        });
    }

    fn model_notice(&mut self, ui: &mut Ui<'_>) {
        if self.model.is_downloaded() {
            return;
        }
        ui.card().w_fill().p(16).gap(10).children(|ui| {
            ui.text(format_args!(
                "Das Modell „{}“ (≈ {} MB) ist noch nicht heruntergeladen.",
                self.model.name, self.model.size_mb
            ));
            match self.download {
                Some(fraction) => {
                    ui.row().w_fill().gap(12).items_center().children(|ui| {
                        ui.progress(fraction as f64).w_fill();
                        ui.text(format_args!("{:.0} %", fraction * 100.0)).muted().mono();
                    });
                }
                None => {
                    if ui.button("Herunterladen").icon(IconName::Download).primary().clicked() {
                        self.start_download(ui);
                    }
                }
            }
        });
    }

    fn controls(&mut self, ui: &mut Ui<'_>) {
        if let Some(recording) = &self.recording {
            if self.level_sampled.elapsed() >= Duration::from_millis(60) {
                self.level_sampled = Instant::now();
                self.levels.push_back(recording.level());
                while self.levels.len() > 48 {
                    self.levels.pop_front();
                }
            }
            ui.request_repaint_after(Duration::from_millis(60));
        }
        ui.card().w_fill().p(16).children(|ui| {
            ui.row().w_fill().gap(16).items_center().children(|ui| {
                match &self.recording {
                    Some(recording) => {
                        let stop = ui.button("Stopp").icon(IconName::Stop).danger().large();
                        if stop.clicked() {
                            recording.stop();
                            self.recording = None;
                        } else {
                            ui.text(clock(recording.elapsed().as_secs_f32())).mono().text_size(22);
                            level_meter(ui, &self.levels);
                        }
                    }
                    None => {
                        let start = ui
                            .button("Aufnahme starten")
                            .icon(IconName::Mic)
                            .primary()
                            .large()
                            .disabled(self.busy.is_some());
                        if start.clicked() {
                            self.start_recording(ui);
                        }
                        ui.text("oder eine Audiodatei ins Fenster ziehen").muted();
                    }
                }
                ui.spacer();
                let label = format!("Stimmen ({})", self.voices.len());
                if ui.button(label).icon(IconName::Users).ghost().large().clicked() {
                    ui.open_dialog("voices");
                }
                let open = ui
                    .button("Datei öffnen…")
                    .icon(IconName::FileAudio)
                    .outline()
                    .large()
                    .disabled(self.busy.is_some() || self.recording.is_some());
                if open.clicked() {
                    let dialog = FileDialog::open_file().filter("Audio und Video", &AUDIO_EXTENSIONS);
                    ui.show_file_dialog("open", dialog);
                }
            });
        });
        if let Some(path) = ui.file_dialog_result("open").and_then(|p| p.first()).cloned() {
            self.start_transcription(ui, path);
        }

        if let Some(busy) = &self.busy {
            ui.request_repaint_after(Duration::from_secs(1));
            let elapsed = busy.started.elapsed().as_secs_f32();
            let remaining = busy.remaining();
            let mut cancelled = false;
            ui.card().w_fill().p(16).gap(10).children(|ui| {
                ui.row().w_fill().gap(12).items_center().children(|ui| {
                    ui.spinner();
                    ui.text(busy.stage).font_weight(FontWeight::SEMIBOLD);
                    ui.spacer();
                    let mut status = format!("{} vergangen", clock(elapsed));
                    if let Some(r) = remaining {
                        let _ = write!(status, " · noch ca. {}", clock(r));
                    }
                    ui.text(status).muted().text_sm();
                    cancelled = ui.button("Abbrechen").ghost().small().clicked();
                });
                progress_line(ui, "Text", busy.recognition, None);
                if let Some(d) = busy.diarization {
                    let searching = busy.diarization_started.is_none();
                    progress_line(ui, "Sprecher", d, searching.then_some("Sprachabschnitte werden gesucht…"));
                }
                if let Some(m) = busy.matching {
                    progress_line(ui, "Abgleich", m, None);
                }
            });
            if cancelled {
                busy.cancel.store(true, Ordering::Relaxed);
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
        let Some(doc) = &mut self.doc else {
            ui.column().fill().items_center().justify_center().children(|ui| {
                ui.empty("Noch kein Transkript")
                    .icon(IconName::Mic)
                    .description("Starte eine Aufnahme oder öffne eine Audiodatei.");
            });
            return;
        };
        let mut close = false;
        let mut export = false;
        let mut copy = false;
        let mut merge: Option<(usize, usize)> = None;
        let mut reassign: Option<(std::ops::Range<usize>, usize)> = None;
        let mut save_voice: Option<usize> = None;
        ui.card().w_fill().fill().p(0).children(|ui| {
            ui.row().w_fill().px(20).py(14).gap(12).items_center().children(|ui| {
                ui.column().gap(2).children(|ui| {
                    ui.heading(file_name(&doc.source));
                    let mut meta = clock(doc.duration);
                    if !doc.names.is_empty() {
                        let _ = write!(meta, " · {} Sprecher", doc.names.len());
                    }
                    if !doc.finished {
                        meta.push_str(" · läuft");
                    }
                    ui.text(meta).muted().text_sm();
                });
                ui.spacer();
                let empty = doc.segments.is_empty() || !doc.finished;
                copy = ui.button("Kopieren").icon(IconName::Copy).outline().disabled(empty).clicked();
                export = ui.button("Exportieren…").icon(IconName::Save).outline().disabled(empty).clicked();
                close = ui
                    .button("Schließen")
                    .icon(IconName::Close)
                    .ghost()
                    .disabled(!doc.finished)
                    .clicked();
            });
            if !doc.names.is_empty() {
                let time = doc.speaking_time();
                let others: Vec<String> = doc.names.clone();
                ui.flow().w_fill().px(20).pb(12).gap(14).children(|ui| {
                    for (i, name) in doc.names.iter_mut().enumerate() {
                        ui.key(i, |ui| {
                            ui.row().gap(6).items_center().children(|ui| {
                                speaker_dot(ui, i);
                                ui.text_input(name).w(140).placeholder("Name");
                                ui.text(clock(time[i])).mono().muted().text_sm();
                                if let Some(Some((voice, sim))) = doc.recognized.get(i) {
                                    ui.badge("erkannt").success().tooltip(format!(
                                        "Gelernte Stimme „{voice}“, Ähnlichkeit {sim:.2}"
                                    ));
                                }
                                if doc.finished {
                                    let more = ui
                                        .button("")
                                        .icon(IconName::ChevronDown)
                                        .ghost()
                                        .small()
                                        .tooltip("Stimme speichern oder zusammenführen")
                                        .response();
                                    ui.dropdown_menu(&more).children(|ui| {
                                        if ui.menu_item("Als Stimme speichern").icon(IconName::UserPlus).clicked() {
                                            save_voice = Some(i);
                                        }
                                        if others.len() > 1 {
                                            ui.menu_separator();
                                            ui.menu_label("Zusammenführen mit");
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
            }
            ui.separator();
            if doc.segments.is_empty() {
                ui.column().fill().items_center().justify_center().children(|ui| {
                    ui.text("Der Text erscheint hier, sobald die ersten Sätze erkannt sind.").muted();
                });
                return;
            }
            let paragraphs = doc.paragraphs();
            let doc = &*doc;
            let list = ui.list(paragraphs.len()).estimated_row_height(96).fill();
            let list = if doc.finished { list } else { list.stick_to_end() };
            list.show(|ui, row| {
                let p = &paragraphs[row];
                ui.row().w_fill().px(20).py(10).gap(16).items_start().children(|ui| {
                    ui.column().w(64).pt(5).children(|ui| {
                        ui.text(clock(p.start)).mono().muted().text_sm();
                    });
                    ui.column().w_fill().gap(4).children(|ui| {
                        if let Some(sp) = p.speaker {
                            ui.row().gap(8).items_center().children(|ui| {
                                speaker_dot(ui, sp);
                                let name = ui
                                    .button(doc.name(sp))
                                    .ghost()
                                    .small()
                                    .disabled(!doc.finished)
                                    .tooltip("Anderem Sprecher zuordnen")
                                    .response();
                                ui.dropdown_menu(&name).children(|ui| {
                                    ui.menu_label("Absatz zuordnen zu");
                                    for (j, other) in doc.names.iter().enumerate() {
                                        if j != sp && ui.menu_item(other).clicked() {
                                            reassign = Some((p.segments.clone(), j));
                                        }
                                    }
                                });
                                certainty(ui, doc, p, sp);
                                let others = doc.overlaps(p);
                                if !others.is_empty() {
                                    let names: Vec<&str> = others.iter().map(|&o| doc.name(o)).collect();
                                    ui.badge(format_args!("überlappend: {}", names.join(", ")))
                                        .tooltip("Hier reden mehrere gleichzeitig; Text der anderen kann fehlen oder vermischt sein");
                                }
                            });
                        }
                        ui.text(doc.text_of(p)).selectable();
                    });
                });
            });
        });

        if let Some((from, into)) = merge {
            let doc = self.doc.as_mut().unwrap();
            let (from_name, into_name) = (doc.names[from].clone(), doc.names[into].clone());
            doc.merge(from, into);
            ui.toast(format_args!("{from_name} mit {into_name} zusammengeführt"));
        }
        if let Some((segments, speaker)) = reassign {
            self.doc.as_mut().unwrap().reassign(segments, speaker);
        }
        if let Some(speaker) = save_voice {
            let doc = self.doc.as_ref().unwrap();
            match doc.voice_of(speaker) {
                Some(voice) if voice.name.is_empty() => self.error = Some("Bitte dem Sprecher zuerst einen Namen geben.".into()),
                Some(voice) => match voices::save(&voice) {
                    Ok(()) => {
                        ui.toast(format_args!("Stimme „{}“ gespeichert", voice.name));
                        self.voices = voices::load();
                    }
                    Err(e) => self.error = Some(format!("Stimme speichern: {e:#}")),
                },
                None => self.error = Some("Für diesen Sprecher gibt es keine Stimmdaten.".into()),
            }
        }
        let doc = self.doc.as_ref().unwrap();
        if copy {
            ui.copy_text(doc.export("txt"));
            ui.toast("In die Zwischenablage kopiert");
        }
        if export {
            let stem = doc.source.file_stem().map(|s| s.to_string_lossy().into_owned());
            let name = format!("{}.txt", stem.unwrap_or_else(|| "transkript".into()));
            let dialog = FileDialog::save_file()
                .file_name(name)
                .filter("Text", &["txt"])
                .filter("Markdown", &["md"])
                .filter("Untertitel (SRT)", &["srt"]);
            ui.show_file_dialog("export", dialog);
        }
        if let Some(path) = ui.file_dialog_result("export").and_then(|p| p.first()).cloned() {
            let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("txt");
            match std::fs::write(&path, doc.export(&extension.to_lowercase())) {
                Ok(()) => {
                    ui.toast(format_args!("Gespeichert: {}", path.display()));
                }
                Err(e) => self.error = Some(format!("Speichern: {e}")),
            }
        }
        if close {
            self.doc = None;
        }
    }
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
        ui.dialog("voices").title("Stimmen").children(|ui| {
            ui.column().w(460).gap(12).children(|ui| {
                ui.text("Gelernte Stimmen bekommen in Transkripten automatisch ihren Namen.")
                    .muted()
                    .text_sm();
                if self.voices.is_empty() {
                    ui.text("Noch keine Stimme gelernt.").muted();
                }
                for voice in &self.voices {
                    ui.key(&voice.name, |ui| {
                        ui.row().w_fill().gap(8).items_center().children(|ui| {
                            ui.icon(IconName::User);
                            ui.text(&voice.name);
                            ui.spacer();
                            if ui.button("").icon(IconName::Trash).ghost().small().tooltip("Löschen").clicked() {
                                delete = Some(voice.name.clone());
                            }
                        });
                    });
                }
                ui.separator();
                ui.text("Neue Stimme").font_weight(FontWeight::SEMIBOLD);
                ui.text("Etwa 30 Sekunden frei sprechen oder etwas vorlesen, möglichst mit dem Mikrofon, das du sonst auch nutzt.")
                    .muted()
                    .text_sm();
                ui.row().w_fill().gap(8).items_center().children(|ui| {
                    ui.text_input(&mut self.voice_name)
                        .placeholder("Name")
                        .w_fill()
                        .disabled(self.voice_recording.is_some() || self.learning);
                    match &self.voice_recording {
                        Some(r) => {
                            let label = format!("Stopp  {}", clock(r.elapsed().as_secs_f32()));
                            stop = ui.button(label).icon(IconName::Stop).danger().clicked();
                        }
                        None => {
                            let blocked = self.voice_name.trim().is_empty()
                                || self.learning
                                || self.recording.is_some();
                            start = ui
                                .button("Aufnehmen")
                                .icon(IconName::Mic)
                                .primary()
                                .loading(self.learning)
                                .disabled(blocked)
                                .clicked();
                        }
                    }
                });
                if self.voice_recording.is_some() {
                    level_meter(ui, &self.levels);
                }
                if self.learning {
                    ui.text("Stimme wird gelernt…").muted().text_sm();
                }
            });
        });
        if let Some(name) = delete {
            match voices::delete(&name) {
                Ok(()) => self.voices = voices::load(),
                Err(e) => self.error = Some(format!("Stimme löschen: {e:#}")),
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
                    ui.text(format_args!("{:.0} %", fraction * 100.0)).mono().text_sm();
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
        .map(|(sp, p)| format!("{}: {:.0} %", doc.name(*sp), p * 100.0))
        .collect::<Vec<_>>()
        .join("\n");
    ui.badge(format_args!("unsicher · {:.0} %", p * 100.0)).warning().tooltip(tip);
}

fn speaker_dot(ui: &mut Ui<'_>, speaker: usize) {
    ui.canvas(10, 10).paint(|p| {
        p.rounded(Rect::new(0.0, 0.0, 10.0, 10.0), 5.0, speaker_color(speaker));
    });
}

/// Bars of the recent input level, newest on the right.
fn level_meter(ui: &mut Ui<'_>, levels: &VecDeque<f32>) {
    ui.canvas(48 * 5, 32).paint(|p| {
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
    fn ui(&mut self, ui: &mut Ui<'_>) {
        self.handle_events(ui);
        if let Some(path) = self.open_at_start.take() {
            self.start_transcription(ui, path);
        }
        let dropped = ui.dropped_files().first().cloned();
        if let Some(path) = dropped {
            if self.busy.is_none() && self.recording.is_none() {
                self.start_transcription(ui, path);
            }
        }
        self.voices_dialog(ui);
        ui.column().fill().p(24).gap(16).children(|ui| {
            self.header(ui);
            self.model_notice(ui);
            self.controls(ui);
            self.transcript(ui);
        });
    }
}

fn main() -> Result<(), cpui::Error> {
    let options = Options::new("Transcriber").size(1040, 780).min_size(760, 560);
    cpui::run(options, Transcriber::default())
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Renders a finished transcript with an uncertain paragraph to `TRANSCRIBER_SNAPSHOT`;
    /// run with `--ignored`.
    #[test]
    #[ignore]
    fn snapshot_finished() {
        let mut app = Transcriber { open_at_start: None, ..Transcriber::default() };
        let lines = [
            (0, 0.97, "Guten Morgen, wir fangen mit dem Budget an. Das letzte Quartal lag über dem Plan."),
            (1, 0.93, "Ja, dazu habe ich eine Frage zu den Zahlen aus Frankreich."),
            (2, 0.58, "Die kommen erst nächste Woche, die Buchhaltung ist noch nicht fertig."),
            (0, 0.95, "Gut, dann nehmen wir das in die nächste Runde mit."),
        ];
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
                    ..Segment::default()
                }
            })
            .collect();
        app.doc = Some(Doc {
            source: PathBuf::from("aufnahme-2026-12-10-203034.ogg"),
            duration: 3240.0,
            segments,
            names: vec!["Anna".into(), "Sprecher 2".into(), "Sprecher 3".into()],
            embeddings: Vec::new(),
            recognized: vec![Some(("Anna".into(), 0.71)), None, None],
            finished: true,
        });
        let mut target = cpui::Offscreen::new(1040.0, 700.0, 1.0).unwrap();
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
mod live_tests {
    use super::*;

    /// Records from the microphone for two seconds while drawing the UI, as a click on
    /// "Aufnahme starten" does; run with `--ignored`.
    #[test]
    #[ignore]
    fn recording_draws() {
        let mut app = Transcriber { open_at_start: None, ..Transcriber::default() };
        let mut target = cpui::Offscreen::new(1040.0, 780.0, 1.0).unwrap();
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
        app.recording.take().unwrap().stop();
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
