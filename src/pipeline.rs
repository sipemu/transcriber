//! One transcription job: decode the file, recognize speech and find the speakers in parallel,
//! then give each segment its speaker.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use anyhow::Result;

use crate::{diarize, speakers, voices};
use crate::transcribe::{Callbacks, Decode, Engine, Model, Segment, load_audio};
use crate::tr;

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum Speakers {
    Off,
    Auto,
    Count(u32),
}

pub struct Settings {
    pub model: Model,
    pub decode: Decode,
    pub speakers: Speakers,
}

pub enum Update {
    Stage(&'static str),
    /// Duration of the decoded audio in seconds.
    Duration(f32),
    Recognition(f32),
    Diarization(f32),
    /// Progress of the voice comparison per sentence.
    Matching(f32),
    Segment(Segment),
}

pub struct Transcript {
    pub segments: Vec<Segment>,
    /// The voice embedding of each segment, kept for merging speakers later.
    pub embeddings: Vec<Option<Vec<f32>>>,
    pub speakers: usize,
    /// For each speaker, the learned voice it was recognized as and the similarity.
    pub recognized: Vec<Option<(String, f32)>>,
    /// Why speakers could not be told apart, if they were to be.
    pub speaker_error: Option<String>,
    /// The user's own speaker, found in a recording with the microphone and the computer's sound
    /// side by side.
    pub own: Option<usize>,
}

pub fn run(
    file: &Path,
    settings: Settings,
    engine: &Engine,
    cancel: &Arc<AtomicBool>,
    send: impl Fn(Update) + Clone + Send + 'static,
) -> Result<Transcript> {
    send(Update::Stage(tr!("Audio wird gelesen…", "Reading audio…")));
    let audio = Arc::new(load_audio(file)?);
    if audio.is_empty() {
        anyhow::bail!("{}", tr!("Die Datei enthält kein Audio", "The file contains no audio"));
    }
    send(Update::Duration(audio.len() as f32 / 16_000.0));

    if settings.speakers != Speakers::Off {
        diarize::ensure_models(|_| {})?;
    }
    let diarization = match settings.speakers {
        Speakers::Off => None,
        _ => {
            let audio = audio.clone();
            let send = send.clone();
            Some(std::thread::spawn(move || {
                let started = std::time::Instant::now();
                let turns = diarize::diarize_in_pieces(&audio, move |f| send(Update::Diarization(f)));
                crate::log::line(format_args!("Sprechersuche: {:.1} s", started.elapsed().as_secs_f32()));
                turns
            }))
        }
    };

    let callbacks = Callbacks {
        loading_model: Box::new({
            let send = send.clone();
            move || send(Update::Stage(tr!("Modell wird geladen…", "Loading model…")))
        }),
        progress: Box::new({
            let send = send.clone();
            move |p| {
                send(Update::Stage(tr!("Transkription läuft…", "Transcribing…")));
                send(Update::Recognition(p as f32 / 100.0));
            }
        }),
        segment: Box::new({
            let send = send.clone();
            move |s| send(Update::Segment(s))
        }),
    };
    let started = std::time::Instant::now();
    let mut segments =
        engine.transcribe(&audio, settings.model, &settings.decode, cancel, callbacks)?;
    crate::log::line(format_args!("Spracherkennung: {:.1} s für {:.0} s Audio", started.elapsed().as_secs_f32(), audio.len() as f32 / 16_000.0));

    let mut speakers = 0;
    let mut speaker_error = None;
    let mut embeddings = Vec::new();
    let mut recognized = Vec::new();
    let mut own = None;
    if let Some(handle) = diarization {
        // Compare the voices of the sentences while the speaker clustering still runs.
        send(Update::Stage(tr!("Stimmen werden verglichen…", "Comparing voices…")));
        let started = std::time::Instant::now();
        let matching = {
            let send = send.clone();
            speakers::embed_segments(&audio, &segments, &diarize::embedding_model(), move |f| {
                send(Update::Matching(f))
            })
        };
        crate::log::line(format_args!("Stimmen je Satz: {:.1} s für {} Sätze", started.elapsed().as_secs_f32(), segments.len()));
        send(Update::Stage(tr!("Sprecher werden zugeordnet…", "Assigning speakers…")));
        let waited = std::time::Instant::now();
        let joined = handle.join();
        crate::log::line(format_args!("Warten auf die Sprechersuche: {:.1} s", waited.elapsed().as_secs_f32()));
        match (joined, matching) {
            (Ok(Ok(turns)), Ok(e)) => {
                let pieces = diarize::split_at_turns(std::mem::take(&mut segments), &turns);
                // Pieces cut out of a segment need embeddings of their own.
                let new: Vec<Segment> =
                    pieces.iter().filter(|(_, from)| from.is_none()).map(|(s, _)| s.clone()).collect();
                let mut new_embeddings =
                    speakers::embed_segments(&audio, &new, &diarize::embedding_model(), |_| {})?
                        .into_iter();
                for (segment, from) in pieces {
                    embeddings.push(match from {
                        Some(i) => e[i].clone(),
                        None => new_embeddings.next().flatten(),
                    });
                    segments.push(segment);
                }
                let raw: Vec<Option<usize>> = segments.iter().map(|s| s.speaker).collect();
                // A count asked for is reached from the automatic result: merging similar voices
                // first, then the most similar ones until the count is left (the benchmark gave
                // fewer errors so than sherpa-onnx clustering to the count).
                speakers = speakers::refine(&mut segments, &embeddings, false);
                if let Speakers::Count(n) = settings.speakers
                    && speakers > n as usize
                {
                    speakers::merge_to(&mut segments, &embeddings, n as usize);
                    speakers = speakers::refine(&mut segments, &embeddings, true);
                }
                diarize::mark_overlaps(&mut segments, &raw, &turns);
                if crate::recorder::two_channels(file) {
                    let channels = crate::transcribe::load_channel(file, 0).and_then(|m| Ok((m, crate::transcribe::load_channel(file, 1)?)));
                    if let Ok((microphone, system)) = channels {
                        own = speakers::own_voice(&mut segments, &microphone, &system, speakers);
                    }
                }
                let known = voices::load();
                let centroids = speakers::centroids(&segments, &embeddings, speakers);
                recognized = voices::recognize(&centroids, &known)
                    .into_iter()
                    .map(|r| r.map(|(v, sim)| (known[v].name.clone(), sim)))
                    .collect();
                // The user is known by the microphone, whatever the voices say.
                if let Some(slot) = own.and_then(|o| recognized.get_mut(o)) {
                    *slot = None;
                }
            }
            (Ok(Err(e)), _) | (_, Err(e)) => speaker_error = Some(format!("{e:#}")),
            (Err(_), _) => speaker_error = Some(tr!("Sprechererkennung ist abgestürzt", "Speaker recognition crashed").into()),
        }
    }
    Ok(Transcript { segments, embeddings, speakers, recognized, speaker_error, own })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcribe::MODELS;

    /// Transcribes `TRANSCRIBER_SAMPLE` with the tiny model and prints the speakers; run with
    /// `--ignored`. `TRANSCRIBER_SPEAKERS` fixes their number.
    #[test]
    #[ignore]
    fn transcribes_with_speakers() {
        let sample = std::env::var("TRANSCRIBER_SAMPLE").expect("TRANSCRIBER_SAMPLE");
        let speakers = match std::env::var("TRANSCRIBER_SPEAKERS") {
            Ok(n) if n == "0" => Speakers::Off,
            Ok(n) => Speakers::Count(n.parse().unwrap()),
            Err(_) => Speakers::Auto,
        };
        let file = std::env::var("TRANSCRIBER_MODEL").unwrap_or("ggml-tiny.bin".into());
        let model = *MODELS.iter().find(|m| m.file == file).unwrap();
        if !model.is_downloaded() {
            model.download(|_| {}).unwrap();
        }
        let decode = Decode { language: Some("de"), skip_silence: true, ..Decode::default() };
        let settings = Settings { model, decode, speakers };
        let cancel = Arc::new(AtomicBool::new(false));
        let started = std::time::Instant::now();
        let t = run(Path::new(&sample), settings, &Engine::default(), &cancel, |_| {}).unwrap();
        for s in &t.segments {
            println!("{:6.1} {:6.1} {:?} {}", s.start, s.end, s.speaker, s.text);
        }
        println!("{} speakers, {:?}, error {:?}", t.speakers, started.elapsed(), t.speaker_error);
        assert!(!t.segments.is_empty());
        assert!(t.speaker_error.is_none());
        assert!(speakers == Speakers::Off || t.speakers >= 2);
    }
}
