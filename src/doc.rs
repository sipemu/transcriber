//! The transcript on screen: segments, speaker names and the voice data behind them, saved in
//! the history as JSON.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::speakers;
use crate::tr;
use crate::transcribe::{Segment, clock};
use crate::voices::{Sample, Voice};

/// The transcript on screen.
#[derive(Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Doc {
    /// Names the file in the history; the time it was made, as `2026-12-11-163405`.
    pub id: String,
    pub source: PathBuf,
    pub duration: f32,
    pub segments: Vec<Segment>,
    /// Editable names, one per speaker.
    pub names: Vec<String>,
    /// Voice embedding per segment, for merging speakers.
    pub embeddings: Vec<Option<Vec<f32>>>,
    /// Per speaker, the learned voice it was recognized as and the similarity.
    pub recognized: Vec<Option<(String, f32)>>,
    /// Summary, decisions and tasks written by a language model, if asked for.
    pub summary: Option<String>,
    /// What the user wrote about the recording.
    pub details: Details,
    /// The paragraphs in another language, if asked for.
    pub translation: Option<Translation>,
    /// The folder the transcript was last put into in the cloud folder, to update it there.
    pub stored: Option<PathBuf>,
    pub finished: bool,
    /// The decoded audio, loaded when the transcript is finished or opened.
    #[serde(skip)]
    pub audio: Option<Arc<Vec<f32>>>,
    /// The loudest sample in each of `PEAKS` equal stretches of the audio, for the waveform.
    #[serde(skip)]
    pub peaks: Vec<f32>,
    /// Whether the audio is being decoded.
    #[serde(skip)]
    pub loading_audio: bool,
    /// A preview transcribed while recording, replaced when the recording ends.
    #[serde(skip)]
    pub live: bool,
    /// Changed since it was last saved.
    #[serde(skip)]
    pub dirty: bool,
}

/// Words Whisper gave a lower probability count as unsure.
pub const UNSURE_WORD: f32 = 0.4;

/// How one speaker took part in the conversation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpeakerStats {
    /// Speaking time in seconds and as a share of everyone's.
    pub time: f32,
    pub share: f32,
    /// Turns: stretches of speech without another speaker in between.
    pub turns: usize,
    /// The longest turn in seconds.
    pub longest: f32,
    pub words: usize,
    /// Times this speaker talked while another one was speaking.
    pub interruptions: usize,
}

/// A name and notes for a transcript, entered by the user; empty fields are unset.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Details {
    /// Replaces the name made from the file.
    pub title: String,
    /// When it began, as "11.12.2026 14:00"; replaces the time of a recording.
    pub start: String,
    pub place: String,
    /// What it was, such as "Abteilungssitzung".
    pub occasion: String,
    /// Keywords, separated by commas.
    pub tags: String,
    /// The people invited, as the calendar names them, separated by commas.
    pub attendees: String,
    pub notes: String,
}

/// How a start is shown in the language in use: "11.12.2026 14:00" or "2026-12-11 14:00".
pub fn start_format() -> &'static str {
    tr!("%d.%m.%Y %H:%M", "%Y-%m-%d %H:%M")
}

impl Details {
    /// The start entered by the user, if it can be read, in either language's form.
    pub fn start(&self) -> Option<chrono::NaiveDateTime> {
        ["%d.%m.%Y %H:%M", "%Y-%m-%d %H:%M"]
            .into_iter()
            .find_map(|format| chrono::NaiveDateTime::parse_from_str(self.start.trim(), format).ok())
    }
}

/// A translation of the paragraphs, each by the index of its first segment.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Translation {
    pub language: String,
    pub paragraphs: Vec<(usize, String)>,
}

impl Translation {
    pub fn of(&self, paragraph: &Paragraph) -> Option<&str> {
        self.paragraphs.iter().find(|(first, _)| *first == paragraph.segments.start).map(|(_, t)| t.as_str())
    }
}

/// Consecutive segments of one speaker, shown as one paragraph.
pub struct Paragraph {
    pub start: f32,
    pub speaker: Option<usize>,
    pub segments: std::ops::Range<usize>,
}

impl Doc {
    pub fn new(source: PathBuf) -> Doc {
        Doc {
            id: chrono::Local::now().format("%Y-%m-%d-%H%M%S").to_string(),
            source,
            ..Doc::default()
        }
    }

    /// The name shown in the history: the date for recordings, else the file name.
    pub fn title(&self) -> String {
        match self.details.title.trim() {
            "" => title_of(&self.source),
            title => title.to_string(),
        }
    }

    /// When the conversation began: the start entered by the user, else the time of the app's
    /// own recording. A file opened from elsewhere has none until it is entered.
    pub fn began(&self) -> Option<chrono::NaiveDateTime> {
        self.details.start().or_else(|| {
            let stem = self.source.file_stem()?.to_string_lossy().into_owned();
            chrono::NaiveDateTime::parse_from_str(stem.strip_prefix("aufnahme-")?, "%Y-%m-%d-%H%M%S").ok()
        })
    }

    /// The minutes' header as label and value: date, time, length, place, occasion,
    /// participants with their share of the talk, keywords and notes; empty ones left out.
    pub fn header(&self) -> Vec<(&'static str, String)> {
        let mut rows = Vec::new();
        if let Some(began) = self.began() {
            let ended = began + chrono::Duration::seconds(self.duration.round() as i64);
            let (from, to) = (began.format("%H:%M"), ended.format("%H:%M"));
            rows.push((tr!("Datum", "Date"), crate::lang::date(began)));
            rows.push((tr!("Uhrzeit", "Time"), tr!("{} – {} Uhr", "{} – {}", from, to)));
        }
        rows.push((tr!("Dauer", "Duration"), clock(self.duration)));
        rows.push((tr!("Ort", "Place"), self.details.place.trim().to_string()));
        rows.push((tr!("Anlass", "Occasion"), self.details.occasion.trim().to_string()));
        let people: Vec<String> = self
            .statistics()
            .iter()
            .enumerate()
            .map(|(i, s)| tr!("{} ({:.0} %)", "{} ({:.0}%)", self.name(i), s.share * 100.0))
            .collect();
        rows.push((tr!("Teilnehmende", "Participants"), people.join(", ")));
        rows.push((tr!("Eingeladen", "Invited"), self.details.attendees.trim().to_string()));
        rows.push((tr!("Schlagwörter", "Keywords"), self.details.tags.trim().to_string()));
        rows.push((tr!("Notizen", "Notes"), self.details.notes.trim().to_string()));
        rows.retain(|(_, v)| !v.is_empty());
        rows
    }

    /// The word being spoken at `time` in the paragraph, the last one that started, as the
    /// index of its segment within the paragraph and of the word within the segment.
    pub fn spoken_word(&self, paragraph: &Paragraph, time: f32) -> Option<(usize, usize)> {
        let segments = &self.segments[paragraph.segments.clone()];
        let words = segments
            .iter()
            .enumerate()
            .flat_map(|(i, s)| s.words.iter().enumerate().map(move |(j, w)| (i, j, w.start)));
        words.filter(|&(_, _, start)| start <= time).last().map(|(i, j, _)| (i, j))
    }

    /// Replaces word `word` of segment `segment` by `text`, keeping punctuation that followed
    /// it; a word set by hand counts as certain.
    pub fn correct_word(&mut self, segment: usize, word: usize, text: &str) {
        let Some(s) = self.segments.get_mut(segment) else { return };
        let Some(w) = s.words.get_mut(word) else { return };
        let core = w.text.trim_end_matches(['.', ',', '?', '!', ':', ';']);
        let punctuation = w.text[core.len()..].to_string();
        let text = text.trim();
        w.text = if text.ends_with(['.', ',', '?', '!', ':', ';']) { text.to_string() } else { format!("{text}{punctuation}") };
        w.probability = 1.0;
        let mut joined = String::new();
        for w in &s.words {
            if !joined.is_empty() && !w.text.starts_with(['.', ',', '?', '!', ':', ';']) {
                joined.push(' ');
            }
            joined.push_str(&w.text);
        }
        s.text = joined;
        self.translation = None;
        self.dirty = true;
    }

    /// Puts `new` in place of the segments in `range`, as after transcribing them again. The
    /// new segments keep the speaker of the old ones.
    pub fn replace_segments(&mut self, range: std::ops::Range<usize>, mut new: Vec<Segment>) {
        let Some(old) = self.segments.get(range.clone()) else { return };
        let speaker = old.first().and_then(|s| s.speaker);
        for s in &mut new {
            s.speaker = speaker;
        }
        let count = new.len();
        self.segments.splice(range.clone(), new);
        if self.embeddings.len() >= range.end {
            self.embeddings.splice(range, std::iter::repeat_n(None, count));
        }
        self.translation = None;
        self.dirty = true;
    }

    /// The paragraph that contains `time`, by index.
    pub fn paragraph_at(paragraphs: &[Paragraph], time: f32) -> Option<usize> {
        paragraphs.iter().rposition(|p| p.start <= time)
    }

    /// Replaces the text of a paragraph's segments by `text`, as one segment.
    pub fn edit(&mut self, segments: std::ops::Range<usize>, text: &str) {
        let first = segments.start;
        let last = &self.segments[segments.end - 1];
        let (end, overlap) = (last.end, self.segments[segments.clone()].iter().find_map(|s| s.overlap));
        let embedding = speakers::mean_embedding(&self.embeddings[segments.clone()]);
        let segment = &mut self.segments[first];
        segment.text = text.trim().to_string();
        segment.end = end;
        segment.words.clear();
        segment.overlap = overlap;
        // Paragraphs shift; a translation would no longer match them.
        self.translation = None;
        // The probabilities of the first segment stand for the paragraph.
        self.segments.drain(first + 1..segments.end);
        if self.embeddings.len() > first {
            self.embeddings[first] = embedding;
            self.embeddings.drain(first + 1..segments.end.min(self.embeddings.len()));
        }
        self.dirty = true;
    }

    pub fn paragraphs(&self) -> Vec<Paragraph> {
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

    pub fn text_of(&self, paragraph: &Paragraph) -> String {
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
    pub fn probabilities(&self, paragraph: &Paragraph) -> Vec<f32> {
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

    /// How each speaker took part, in the order of `names`.
    pub fn statistics(&self) -> Vec<SpeakerStats> {
        let mut stats = vec![SpeakerStats::default(); self.names.len()];
        let mut turn: Option<(usize, f32, f32)> = None;
        let close = |turn: Option<(usize, f32, f32)>, stats: &mut Vec<SpeakerStats>| {
            if let Some((sp, start, end)) = turn {
                stats[sp].turns += 1;
                stats[sp].longest = stats[sp].longest.max(end - start);
            }
        };
        for s in &self.segments {
            let Some(sp) = s.speaker.filter(|&sp| sp < stats.len()) else { continue };
            stats[sp].time += s.end - s.start;
            stats[sp].words += s.text.split_whitespace().count();
            if let Some(o) = s.overlap.filter(|&o| o < stats.len()) {
                stats[o].interruptions += 1;
            }
            match &mut turn {
                Some((current, _, end)) if *current == sp => *end = s.end,
                _ => {
                    close(turn.take(), &mut stats);
                    turn = Some((sp, s.start, s.end));
                }
            }
        }
        close(turn, &mut stats);
        let total: f32 = stats.iter().map(|s| s.time).sum();
        for s in &mut stats {
            s.share = if total > 0.0 { s.time / total } else { 0.0 };
        }
        stats
    }

    /// Speaking time per speaker in seconds.
    pub fn speaking_time(&self) -> Vec<f32> {
        let mut time = vec![0.0; self.names.len()];
        for s in &self.segments {
            if let Some(t) = s.speaker.and_then(|sp| time.get_mut(sp)) {
                *t += s.end - s.start;
            }
        }
        time
    }

    /// Adds a speaker the recognition missed and gives the paragraph's segments to them.
    pub fn new_speaker(&mut self, segments: std::ops::Range<usize>) {
        let speaker = self.names.len();
        self.names.push(tr!("Sprecher {}", "Speaker {}", speaker + 1));
        if self.recognized.len() < self.names.len() {
            self.recognized.resize(self.names.len(), None);
        }
        // The other segments' probabilities do not know the new speaker; one more, unlikely.
        for s in &mut self.segments {
            if !s.probabilities.is_empty() {
                s.probabilities.push(0.0);
            }
        }
        self.reassign(segments, speaker);
    }

    /// Gives the paragraph's segments to `speaker`; a choice by hand counts as certain.
    pub fn reassign(&mut self, segments: std::ops::Range<usize>, speaker: usize) {
        self.dirty = true;
        for s in &mut self.segments[segments] {
            s.speaker = Some(speaker);
            s.probabilities.clear();
            if s.overlap == Some(speaker) {
                s.overlap = None;
            }
        }
    }

    /// The other speakers talking at the same time somewhere in the paragraph.
    pub fn overlaps(&self, paragraph: &Paragraph) -> Vec<usize> {
        let mut others: Vec<usize> = Vec::new();
        for s in &self.segments[paragraph.segments.clone()] {
            if let Some(o) = s.overlap.filter(|o| !others.contains(o)) {
                others.push(o);
            }
        }
        others
    }

    /// Gives speakers still called "Sprecher N" the learned voice of a person invited, if close
    /// enough: invited people are likely there, so a lower similarity counts. Returns the names
    /// given.
    pub fn name_invited(&mut self, voices: &[Voice]) -> Vec<String> {
        let invited: Vec<String> = self.details.attendees.split(',').map(|a| a.trim().to_lowercase()).filter(|a| !a.is_empty()).collect();
        // A voice belongs to an invited person if the names are the same, or the voice is
        // called by the first name only.
        let candidates: Vec<Voice> = voices
            .iter()
            .filter(|v| {
                let name = v.name.trim().to_lowercase();
                invited.iter().any(|a| *a == name || a.starts_with(&format!("{name} ")))
            })
            .filter(|v| !self.names.iter().any(|n| n.trim() == v.name.trim()))
            .cloned()
            .collect();
        if candidates.is_empty() {
            return Vec::new();
        }
        let unnamed = |i: usize, name: &str| {
            name == format!("Sprecher {}", i + 1) || name == format!("Speaker {}", i + 1)
        };
        let centroids: Vec<Option<Vec<f32>>> = speakers::centroids(&self.segments, &self.embeddings, self.names.len())
            .into_iter()
            .enumerate()
            .map(|(i, c)| c.filter(|_| unnamed(i, self.names[i].trim())))
            .collect();
        let mut given = Vec::new();
        for (i, found) in crate::voices::recognize_at(&centroids, &candidates, crate::voices::INVITED_SIMILARITY).into_iter().enumerate() {
            if let Some((v, sim)) = found {
                self.names[i] = candidates[v].name.clone();
                if let Some(slot) = self.recognized.get_mut(i) {
                    *slot = Some((candidates[v].name.clone(), sim));
                }
                given.push(candidates[v].name.clone());
                self.dirty = true;
            }
        }
        given
    }

    /// The mean voice of `speaker` in this transcript, to be learned under its name.
    pub fn sample_of(&self, speaker: usize) -> Option<Sample> {
        let centroids = speakers::centroids(&self.segments, &self.embeddings, self.names.len());
        let embedding = centroids.into_iter().nth(speaker).flatten()?;
        let seconds = self
            .segments
            .iter()
            .zip(&self.embeddings)
            .filter(|(s, e)| s.speaker == Some(speaker) && e.is_some())
            .map(|(s, _)| s.end - s.start)
            .sum();
        Some(Sample { source: self.id.clone(), seconds, embedding })
    }

    pub fn merge(&mut self, from: usize, into: usize) {
        self.dirty = true;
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

    pub fn name(&self, speaker: usize) -> &str {
        self.names.get(speaker).map_or("?", String::as_str)
    }

    /// The transcript as plain text, Markdown or SubRip subtitles, chosen by the file extension.
    /// The paragraph's words, each with whether Whisper was unsure of it.
    pub fn marked_words(&self, paragraph: &Paragraph) -> Vec<(String, bool)> {
        let mut words = Vec::new();
        for s in &self.segments[paragraph.segments.clone()] {
            if s.words.is_empty() {
                words.extend(s.text.split_whitespace().map(|w| (w.to_string(), false)));
            } else {
                words.extend(s.words.iter().map(|w| (w.text.clone(), w.probability < UNSURE_WORD)));
            }
        }
        words
    }

    /// The paragraph's text with each unsure word wrapped by `mark`.
    pub fn text_marked(&self, paragraph: &Paragraph, mark: impl Fn(&str) -> String) -> String {
        let mut text = String::new();
        for (word, unsure) in self.marked_words(paragraph) {
            if !text.is_empty() && !word.starts_with(['.', ',', '?', '!', ':', ';']) {
                text.push(' ');
            }
            text.push_str(&if unsure { mark(&word) } else { word });
        }
        text
    }

    /// Notes on a paragraph whose speaker is uncertain or where others talk at the same time,
    /// such as "Sprecher unsicher, 58 %; überlappend mit Ben".
    pub fn paragraph_notes(&self, paragraph: &Paragraph) -> Option<String> {
        let mut notes = Vec::new();
        if let Some(sp) = paragraph.speaker {
            if let Some(&p) = self.probabilities(paragraph).get(sp) {
                if p < speakers::UNCERTAIN_BELOW {
                    notes.push(tr!("Sprecher unsicher, {:.0} %", "speaker uncertain, {:.0}%", p * 100.0));
                }
            }
        }
        let others = self.overlaps(paragraph);
        if !others.is_empty() {
            let names: Vec<&str> = others.iter().map(|&o| self.name(o)).collect();
            notes.push(tr!("überlappend mit {}", "overlapping with {}", names.join(", ")));
        }
        (!notes.is_empty()).then(|| notes.join("; "))
    }

    /// The transcript as text, Markdown or SubRip subtitles, chosen by the file extension.
    /// With `marked`, unsure words are marked ([Wort?] in text, ==Wort== in Markdown) and
    /// paragraphs with an uncertain speaker or overlapping speech get a note.
    pub fn export_marked(&self, extension: &str, marked: bool) -> String {
        if !marked || extension == "srt" {
            return self.export(extension);
        }
        let mut out = String::new();
        let markdown = extension == "md";
        if markdown {
            let _ = writeln!(out, "# {}\n", self.title());
            for (label, value) in self.header() {
                let _ = writeln!(out, "{label}: {value}  ");
            }
            let _ = writeln!(
                out,
                "{}",
                tr!(
                    "\n_==Markiert==: Wörter, die Whisper nicht sicher erkannt hat._\n",
                    "\n_==Marked==: words Whisper did not recognize with certainty._\n"
                )
            );
        } else {
            let _ = writeln!(out, "{}", tr!("[Wort?] = nicht sicher erkannt\n", "[word?] = not recognized with certainty\n"));
        }
        for p in self.paragraphs() {
            let who = p.speaker.map(|sp| self.name(sp).to_string());
            let note = self.paragraph_notes(&p).map(|n| format!(" ({n})")).unwrap_or_default();
            match (markdown, who) {
                (true, Some(who)) => {
                    let _ = writeln!(out, "**{who}** · _{}_{note}  ", clock(p.start));
                }
                (true, None) => {
                    let _ = writeln!(out, "_{}_{note}  ", clock(p.start));
                }
                (false, Some(who)) => {
                    let _ = writeln!(out, "[{}] {who}:{note}", clock(p.start));
                }
                (false, None) => {
                    let _ = writeln!(out, "[{}]{note}", clock(p.start));
                }
            }
            let text = if markdown {
                self.text_marked(&p, |w| format!("=={w}=="))
            } else {
                self.text_marked(&p, |w| format!("[{w}?]"))
            };
            let _ = writeln!(out, "{text}\n");
        }
        out.trim_end().to_string() + "\n"
    }

    pub fn export(&self, extension: &str) -> String {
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
                let _ = writeln!(out, "# {}\n", self.title());
                for (label, value) in self.header() {
                    let _ = writeln!(out, "{label}: {value}  ");
                }
                out.push('\n');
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

/// How many stretches the waveform has; enough for a wide window.
pub const PEAKS: usize = 2400;

/// The loudest sample in each of `count` equal stretches of `audio`.
pub fn peaks(audio: &[f32], count: usize) -> Vec<f32> {
    let size = audio.len().div_ceil(count).max(1);
    audio.chunks(size).map(|c| c.iter().fold(0.0f32, |m, s| m.max(s.abs()))).collect()
}

fn file_name(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// "Aufnahme 10.12.2026 20:30" for the app's own recordings, else the file name.
fn title_of(source: &Path) -> String {
    let name = file_name(source);
    let stem = source.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    match chrono::NaiveDateTime::parse_from_str(stem.trim_start_matches("aufnahme-"), "%Y-%m-%d-%H%M%S") {
        Ok(t) if stem.starts_with("aufnahme-") => {
            tr!("Aufnahme {} {}", "Recording {} {}", crate::lang::date(t), t.format("%H:%M"))
        }
        _ if name.is_empty() => tr!("Transkript", "Transcript").into(),
        _ => name,
    }
}

/// A transcript in the history, without its segments.
#[derive(Serialize, Deserialize, Clone, Default)]
#[serde(default)]
pub struct Entry {
    pub id: String,
    pub title: String,
    pub duration: f32,
    pub speakers: usize,
    /// The first words of the transcript.
    pub preview: String,
}

impl Entry {
    /// When the transcript was made, from its id.
    pub fn created(&self) -> Option<chrono::NaiveDateTime> {
        chrono::NaiveDateTime::parse_from_str(&self.id, "%Y-%m-%d-%H%M%S").ok()
    }

    /// "Heute", "Diese Woche" or "Älter", counted back from `today`.
    pub fn group(&self, today: chrono::NaiveDate) -> &'static str {
        match self.created().map(|c| (today - c.date()).num_days()) {
            Some(0) => tr!("Heute", "Today"),
            Some(1..=6) => tr!("Diese Woche", "This week"),
            _ => tr!("Älter", "Older"),
        }
    }
}

/// The first `words` words of the transcript.
fn preview(doc: &Doc, words: usize) -> String {
    let text = doc.segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ");
    let mut preview: Vec<&str> = text.split_whitespace().take(words + 1).collect();
    let more = preview.len() > words;
    preview.truncate(words);
    preview.join(" ") + if more { " …" } else { "" }
}

fn history_dir() -> PathBuf {
    crate::download::data_dir().join("transkripte")
}

/// Saves the transcript and its entry in the history.
pub fn save(doc: &Doc) -> anyhow::Result<()> {
    std::fs::create_dir_all(history_dir())?;
    let entry = Entry {
        id: doc.id.clone(),
        title: doc.title(),
        duration: doc.duration,
        speakers: doc.names.len(),
        preview: preview(doc, 16),
    };
    std::fs::write(history_dir().join(format!("{}.json", doc.id)), serde_json::to_vec(doc)?)?;
    std::fs::write(history_dir().join(format!("{}.entry.json", doc.id)), serde_json::to_vec(&entry)?)?;
    Ok(())
}

/// The history, newest first.
pub fn history() -> Vec<Entry> {
    let Ok(dir) = std::fs::read_dir(history_dir()) else { return Vec::new() };
    let mut entries: Vec<Entry> = dir
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".entry.json"))
        .filter_map(|e| serde_json::from_slice(&std::fs::read(e.path()).ok()?).ok())
        .collect();
    entries.sort_by(|a, b| b.id.cmp(&a.id));
    entries
}

pub fn load(id: &str) -> anyhow::Result<Doc> {
    let bytes = std::fs::read(history_dir().join(format!("{id}.json")))?;
    Ok(serde_json::from_slice(&bytes)?)
}

/// Removes a transcript from the history; its audio file stays.
pub fn delete(id: &str) -> anyhow::Result<()> {
    std::fs::remove_file(history_dir().join(format!("{id}.json")))?;
    std::fs::remove_file(history_dir().join(format!("{id}.entry.json")))?;
    Ok(())
}

fn srt_time(seconds: f32) -> String {
    let ms = (seconds.max(0.0) * 1000.0) as u64;
    format!("{:02}:{:02}:{:02},{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}


#[cfg(test)]
mod tests {
    use super::*;

    fn doc() -> Doc {
        let segment = |start: f32, text: &str, speaker| Segment {
            start,
            end: start + 2.0,
            text: text.into(),
            speaker: Some(speaker),
            ..Segment::default()
        };
        Doc {
            id: "2026-12-11-120000".into(),
            source: PathBuf::from("/tmp/aufnahme-2026-12-11-120000.ogg"),
            duration: 8.0,
            segments: vec![segment(0.0, "Hallo", 0), segment(2.0, "zusammen.", 0), segment(4.0, "Hi.", 1)],
            names: vec!["Anna".into(), "Ben".into()],
            embeddings: vec![Some(vec![1.0, 0.0]), Some(vec![0.0, 1.0]), None],
            finished: true,
            ..Doc::default()
        }
    }

    #[test]
    fn counts_turns_and_interruptions() {
        let mut d = doc();
        d.segments.push(Segment { start: 6.0, end: 7.0, text: "Ja".into(), speaker: Some(0), ..Segment::default() });
        d.segments[2].overlap = Some(0);
        let stats = d.statistics();
        assert_eq!(stats[0].turns, 2);
        assert_eq!(stats[0].longest, 4.0);
        assert_eq!(stats[0].words, 3);
        assert_eq!(stats[0].interruptions, 1);
        assert_eq!(stats[1].turns, 1);
        assert!((stats[0].share - 5.0 / 7.0).abs() < 1e-6);
    }

    #[test]
    fn groups_the_history_by_age() {
        let entry = |id: &str| Entry { id: id.into(), ..Entry::default() };
        let today = chrono::NaiveDate::from_ymd_opt(2026, 12, 11).unwrap();
        assert_eq!(entry("2026-12-11-080000").group(today), "Heute");
        assert_eq!(entry("2026-12-07-080000").group(today), "Diese Woche");
        assert_eq!(entry("2026-11-30-080000").group(today), "Älter");
        assert_eq!(preview(&doc(), 2), "Hallo zusammen. …");
    }

    #[test]
    fn corrects_a_word_and_keeps_its_punctuation() {
        let word = |text: &str| crate::transcribe::Word { start: 0.0, end: 0.3, text: text.into(), probability: 0.2 };
        let mut d = doc();
        d.segments[0].words = vec![word("Hallo"), word("Kubanetes.")];
        d.correct_word(0, 1, "Kubernetes");
        assert_eq!(d.segments[0].text, "Hallo Kubernetes.");
        assert_eq!(d.segments[0].words[1].probability, 1.0);
        assert!(d.dirty);
    }

    #[test]
    fn names_speakers_after_invited_voices() {
        let voice = |name: &str, e: Vec<f32>| crate::voices::Voice { name: name.into(), embedding: e, samples: Vec::new() };
        // Anna is 0.68 alike speaker 1 and not at all speaker 2.
        let anna = vec![0.68, 0.0, (1.0f32 - 0.68 * 0.68).sqrt()];
        let mut d = doc();
        d.names = vec!["Sprecher 1".into(), "Sprecher 2".into()];
        d.recognized = vec![None, None];
        d.embeddings = vec![Some(vec![1.0, 0.0, 0.0]), Some(vec![1.0, 0.0, 0.0]), Some(vec![0.0, 1.0, 0.0])];
        d.details.attendees = "Anna Schmidt, Cara".into();
        // Anna is invited and 0.68 alike, under the usual 0.72; Ben is closer but not invited.
        let voices = [voice("Anna", anna), voice("Ben", vec![0.0, 1.0, 0.0])];
        assert_eq!(d.name_invited(&voices), ["Anna"]);
        assert_eq!(d.names, ["Anna", "Sprecher 2"]);
        // Named once, she is not named again.
        assert!(d.name_invited(&voices).is_empty());
    }

    #[test]
    fn a_name_of_ones_own_replaces_the_file_name() {
        let mut d = doc();
        assert_eq!(d.title(), "Aufnahme 11.12.2026 12:00");
        d.details.title = "Abteilungssitzung Dezember".into();
        d.details.place = "Vereinsheim".into();
        assert_eq!(d.title(), "Abteilungssitzung Dezember");
        assert!(d.header().contains(&("Ort", "Vereinsheim".into())));
    }

    #[test]
    fn marks_unsure_words_in_exports() {
        let word = |text: &str, probability| crate::transcribe::Word { start: 0.0, end: 0.3, text: text.into(), probability };
        let mut d = doc();
        d.segments[0].words = vec![word("Hallo", 0.9)];
        d.segments[1].words = vec![word("zusammen.", 0.2)];
        assert!(d.export_marked("txt", true).contains("Hallo [zusammen.?]"));
        assert!(d.export_marked("md", true).contains("Hallo ==zusammen.=="));
        assert!(d.export_marked("txt", false).contains("Hallo zusammen."));
    }

    #[test]
    fn replaces_segments_and_keeps_the_speaker() {
        let mut d = doc();
        let new = vec![Segment { start: 0.0, end: 4.0, text: "Hallo zusammen!".into(), ..Segment::default() }];
        d.replace_segments(0..2, new);
        assert_eq!(d.segments.len(), 2);
        assert_eq!(d.embeddings.len(), 2);
        assert_eq!(d.segments[0].speaker, Some(0));
        assert_eq!(d.text_of(&d.paragraphs()[0]), "Hallo zusammen!");
    }

    #[test]
    fn adds_a_missed_speaker() {
        let mut d = doc();
        d.new_speaker(2..3);
        assert_eq!(d.names, ["Anna", "Ben", "Sprecher 3"]);
        assert_eq!(d.segments[2].speaker, Some(2));
        assert!(d.dirty);
    }

    #[test]
    fn finds_the_word_being_spoken() {
        let word = |start: f32, text: &str| crate::transcribe::Word {
            start,
            end: start + 0.3,
            text: text.into(),
            probability: 1.0,
        };
        let mut d = doc();
        d.segments[0].words = vec![word(0.0, "Hallo")];
        d.segments[1].words = vec![word(2.0, "zusammen.")];
        let p = &d.paragraphs()[0];
        assert_eq!(d.spoken_word(p, 0.5), Some((0, 0)));
        assert_eq!(d.spoken_word(p, 2.4), Some((1, 0)));
    }

    #[test]
    fn editing_a_paragraph_makes_it_one_segment() {
        let mut d = doc();
        let p = &d.paragraphs()[0];
        assert_eq!(d.text_of(p), "Hallo zusammen.");
        d.edit(p.segments.clone(), "Hallo, zusammen!");
        assert_eq!(d.segments.len(), 2);
        assert_eq!(d.embeddings.len(), 2);
        assert_eq!((d.segments[0].start, d.segments[0].end), (0.0, 4.0));
        assert_eq!(d.text_of(&d.paragraphs()[0]), "Hallo, zusammen!");
        assert!(d.dirty);
    }

    #[test]
    fn keeps_names_and_segments_through_json() {
        let d = doc();
        let back: Doc = serde_json::from_slice(&serde_json::to_vec(&d).unwrap()).unwrap();
        assert_eq!(back.names, d.names);
        assert_eq!(back.segments.len(), 3);
        assert_eq!(back.export("txt"), d.export("txt"));
        assert_eq!(d.title(), "Aufnahme 11.12.2026 12:00");
    }
}
