//! Learned voices: a name with the voice of each meeting or recording it was learned from,
//! and their mean, stored as one file per voice. Speakers whose voice is close enough to a
//! learned one get its name.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::download::data_dir;
use crate::transcribe::{Segment, load_audio};
use crate::{diarize, speakers};
use crate::tr;

/// A speaker is a learned voice when their mean embeddings are at least this similar (cosine).
/// In a meeting of five, 30 s of each person matched the rest of their speech with 0.79 to 0.94
/// and the other people with at most 0.63; missing a voice beats naming the wrong person.
pub const MATCH_SIMILARITY: f32 = 0.72;
/// The same for a voice whose person was invited to the meeting, who is likely there: above the
/// 0.63 other people reached in that meeting.
pub const INVITED_SIMILARITY: f32 = 0.66;
/// Length of the pieces a learning recording is cut into; each gives one embedding.
const PIECE_SECONDS: f32 = 3.0;
/// Pieces quieter than this share of the loud pieces' level are pauses and left out. Relative,
/// because recordings differ widely in level: a meeting microphone gave an RMS around 0.004.
const SPEECH_LEVEL: f32 = 0.4;
/// Below this RMS a piece is silence whatever the rest of the recording.
const SILENCE_RMS: f32 = 0.0005;
/// A learning recording needs this much speech.
const MIN_SPEECH_SECONDS: f32 = 15.0;

/// A learned voice: what it was learned from, and their mean.
#[derive(Clone, Debug)]
pub struct Voice {
    pub name: String,
    /// The samples' mean voice, weighted by their speech, of length 1.
    pub embedding: Vec<f32>,
    pub samples: Vec<Sample>,
}

/// The voice of one meeting or learning recording.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    /// Where it comes from: the transcript's id, or the learning recording's name. A sample
    /// from the same source replaces the earlier one.
    pub source: String,
    /// Seconds of speech in it, its weight in the mean.
    pub seconds: f32,
    pub embedding: Vec<f32>,
}

/// The weight of a voice saved before samples were kept: about one learning recording.
const EARLIER_SECONDS: f32 = 30.0;

impl Voice {
    pub fn new(name: &str, samples: Vec<Sample>) -> Voice {
        let len = samples.first().map_or(0, |s| s.embedding.len());
        let mut sum = vec![0.0; len];
        for sample in samples.iter().filter(|s| s.embedding.len() == len) {
            sum.iter_mut().zip(&sample.embedding).for_each(|(a, b)| *a += b * sample.seconds);
        }
        let norm = sum.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            sum.iter_mut().for_each(|x| *x /= norm);
        }
        Voice { name: name.to_string(), embedding: sum, samples }
    }

    /// The voice with `sample` added, in place of an earlier one from the same source.
    pub fn with(&self, sample: Sample) -> Voice {
        let mut samples: Vec<Sample> = self.samples.iter().filter(|s| s.source != sample.source).cloned().collect();
        samples.push(sample);
        Voice::new(&self.name, samples)
    }

    /// Seconds of speech the voice was learned from.
    pub fn seconds(&self) -> f32 {
        self.samples.iter().map(|s| s.seconds).sum()
    }

    /// What it was learned from, as "3 Aufnahmen · 12 min".
    pub fn extent(&self) -> String {
        let minutes = (self.seconds() / 60.0).round().max(1.0);
        match self.samples.len() {
            1 => tr!("1 Aufnahme · {} min", "1 recording · {} min", minutes),
            n => tr!("{} Aufnahmen · {} min", "{} recordings · {} min", n, minutes),
        }
    }
}

#[derive(Serialize, Deserialize)]
struct File {
    name: String,
    samples: Vec<Sample>,
}

fn voices_dir() -> PathBuf {
    data_dir().join("stimmen")
}

fn file_of(name: &str) -> PathBuf {
    let safe: String =
        name.chars().map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' }).collect();
    voices_dir().join(format!("{safe}.voice"))
}

/// The learned voices, sorted by name; unreadable files are skipped.
pub fn load() -> Vec<Voice> {
    let Ok(entries) = std::fs::read_dir(voices_dir()) else { return Vec::new() };
    let mut voices: Vec<Voice> = entries
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "voice"))
        .filter_map(|e| read(&e.path()).ok())
        .collect();
    voices.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    voices
}

/// A voice file: JSON with its samples, or the earlier form of the name on one line and the
/// mean voice on the next, which counts as one sample.
fn read(path: &Path) -> Result<Voice> {
    let text = std::fs::read_to_string(path)?;
    if let Ok(file) = serde_json::from_str::<File>(&text) {
        return Ok(Voice::new(&file.name, file.samples));
    }
    let (name, numbers) = text.split_once('\n').context(tr!("Stimmdatei ohne Werte", "Voice file without values"))?;
    let embedding = numbers.trim().split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
    Ok(Voice::new(name, vec![Sample { source: String::new(), seconds: EARLIER_SECONDS, embedding }]))
}

pub fn save(voice: &Voice) -> Result<()> {
    std::fs::create_dir_all(voices_dir())?;
    let file = File { name: voice.name.clone(), samples: voice.samples.clone() };
    std::fs::write(file_of(&voice.name), serde_json::to_vec(&file)?)?;
    Ok(())
}

/// Adds `sample` to the voice called `name`, or starts that voice, and saves it.
pub fn add(name: &str, sample: Sample) -> Result<Voice> {
    let voice = match read(&file_of(name)) {
        Ok(earlier) => earlier.with(sample),
        Err(_) => Voice::new(name, vec![sample]),
    };
    save(&voice)?;
    Ok(voice)
}

pub fn delete(name: &str) -> Result<()> {
    std::fs::remove_file(file_of(name))?;
    Ok(())
}

/// The voice of a recording of one person speaking.
pub fn learn(recording: &Path) -> Result<Sample> {
    let audio = load_audio(recording)?;
    let piece = (PIECE_SECONDS * 16_000.0) as usize;
    let levels: Vec<f32> = audio.chunks_exact(piece).map(rms).collect();
    // The level of the loud pieces: the 80th percentile.
    let mut sorted = levels.clone();
    sorted.sort_by(f32::total_cmp);
    let loud = sorted.get(sorted.len() * 4 / 5).copied().unwrap_or(0.0);
    let threshold = (loud * SPEECH_LEVEL).max(SILENCE_RMS);
    let pieces: Vec<Segment> = levels
        .iter()
        .enumerate()
        .filter(|&(_, &level)| level >= threshold)
        .map(|(i, _)| Segment {
            start: i as f32 * PIECE_SECONDS,
            end: (i + 1) as f32 * PIECE_SECONDS,
            speaker: Some(0),
            ..Segment::default()
        })
        .collect();
    let speech = pieces.len() as f32 * PIECE_SECONDS;
    if speech < MIN_SPEECH_SECONDS {
        bail!(
            "{}",
            tr!(
                "Zu wenig Sprache erkannt ({:.0} s); bitte mindestens {:.0} s sprechen",
                "Too little speech ({:.0} s); please speak for at least {:.0} s",
                speech,
                MIN_SPEECH_SECONDS
            )
        );
    }
    diarize::ensure_models(|_| {})?;
    let embeddings = speakers::embed_segments(&audio, &pieces, &diarize::embedding_model(), |_| {})?;
    let centroid = speakers::centroids(&pieces, &embeddings, 1).remove(0);
    let source = recording.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    Ok(Sample { source, seconds: speech, embedding: centroid.context(tr!("Keine Stimme erkannt", "No voice found"))? })
}

fn rms(samples: &[f32]) -> f32 {
    (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt()
}

/// For each speaker, the learned voice it is and how similar they are. Each voice names at
/// most one speaker, the most similar pairs going first.
pub fn recognize(centroids: &[Option<Vec<f32>>], voices: &[Voice]) -> Vec<Option<(usize, f32)>> {
    recognize_at(centroids, voices, MATCH_SIMILARITY)
}

/// `recognize` with a threshold of its own.
pub fn recognize_at(centroids: &[Option<Vec<f32>>], voices: &[Voice], threshold: f32) -> Vec<Option<(usize, f32)>> {
    let mut pairs: Vec<(usize, usize, f32)> = Vec::new();
    for (s, c) in centroids.iter().enumerate() {
        let Some(c) = c else { continue };
        for (v, voice) in voices.iter().enumerate() {
            if voice.embedding.len() == c.len() {
                let sim: f32 = c.iter().zip(&voice.embedding).map(|(a, b)| a * b).sum();
                if sim >= threshold {
                    pairs.push((s, v, sim));
                }
            }
        }
    }
    pairs.sort_by(|a, b| b.2.total_cmp(&a.2));
    let mut result = vec![None; centroids.len()];
    let mut taken = vec![false; voices.len()];
    for (s, v, sim) in pairs {
        if result[s].is_none() && !taken[v] {
            result[s] = Some((v, sim));
            taken[v] = true;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Learns a voice from `TRANSCRIBER_SAMPLE` without saving it; run with `--ignored`.
    #[test]
    #[ignore]
    fn learns_from_recording() {
        let sample = std::env::var("TRANSCRIBER_SAMPLE").unwrap();
        let voice = learn(Path::new(&sample)).unwrap();
        let norm: f32 = voice.embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        println!("{} values, norm {norm:.3}", voice.embedding.len());
        assert!((norm - 1.0).abs() < 1e-3);
    }

    #[test]
    fn grows_with_each_meeting_by_its_speech() {
        let sample = |source: &str, seconds, embedding: Vec<f32>| Sample { source: source.into(), seconds, embedding };
        let anna = Voice::new("Anna", vec![sample("a", 60.0, vec![1.0, 0.0])]);
        let anna = anna.with(sample("b", 60.0, vec![0.0, 1.0]));
        let half = std::f32::consts::FRAC_1_SQRT_2;
        assert!((anna.embedding[0] - half).abs() < 1e-6 && (anna.embedding[1] - half).abs() < 1e-6);
        assert_eq!(anna.seconds(), 120.0);
        // The same meeting again replaces its sample rather than counting twice.
        let anna = anna.with(sample("b", 180.0, vec![0.0, 1.0]));
        assert_eq!((anna.samples.len(), anna.seconds()), (2, 240.0));
        assert!(anna.embedding[1] > anna.embedding[0]);
    }

    #[test]
    fn reads_earlier_voice_files_as_one_sample() {
        let path = std::env::temp_dir().join(format!("transcriber-voice-{}.voice", std::process::id()));
        std::fs::write(&path, "Anna\n0.6,0.8\n").unwrap();
        let voice = read(&path).unwrap();
        assert_eq!((voice.name.as_str(), voice.samples.len(), voice.seconds()), ("Anna", 1, EARLIER_SECONDS));
        assert!((voice.embedding[0] - 0.6).abs() < 1e-6);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn each_voice_names_one_speaker() {
        let voices = vec![
            Voice { name: "Anna".into(), embedding: vec![1.0, 0.0], samples: Vec::new() },
            Voice { name: "Ben".into(), embedding: vec![0.0, 1.0], samples: Vec::new() },
        ];
        // Speakers 0 and 2 both resemble Anna, 2 more so; 0 also resembles Ben. Speaker 1
        // resembles nobody.
        let centroids = vec![Some(vec![0.6, 0.8]), Some(vec![-1.0, 0.0]), Some(vec![0.95, 0.31])];
        let found = recognize(&centroids, &voices);
        assert_eq!(found[2].map(|f| f.0), Some(0));
        assert_eq!(found[0].map(|f| f.0), Some(1));
        assert_eq!(found[1], None);
    }
}
