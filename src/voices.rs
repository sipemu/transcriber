//! Learned voices: a name with a mean voice embedding, stored as one text file per voice.
//! Speakers whose voice is close enough to a learned one get its name.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::download::data_dir;
use crate::transcribe::{Segment, load_audio};
use crate::{diarize, speakers};
use crate::tr;

/// A speaker is a learned voice when their mean embeddings are at least this similar (cosine).
/// In a meeting of five, 30 s of each person matched the rest of their speech with 0.79 to 0.94
/// and the other people with at most 0.63; missing a voice beats naming the wrong person.
pub const MATCH_SIMILARITY: f32 = 0.72;
/// Length of the pieces a learning recording is cut into; each gives one embedding.
const PIECE_SECONDS: f32 = 3.0;
/// Pieces quieter than this share of the loud pieces' level are pauses and left out. Relative,
/// because recordings differ widely in level: a meeting microphone gave an RMS around 0.004.
const SPEECH_LEVEL: f32 = 0.4;
/// Below this RMS a piece is silence whatever the rest of the recording.
const SILENCE_RMS: f32 = 0.0005;
/// A learning recording needs this much speech.
const MIN_SPEECH_SECONDS: f32 = 15.0;

#[derive(Clone, Debug)]
pub struct Voice {
    pub name: String,
    pub embedding: Vec<f32>,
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

fn read(path: &Path) -> Result<Voice> {
    let text = std::fs::read_to_string(path)?;
    let (name, numbers) = text.split_once('\n').context(tr!("Stimmdatei ohne Werte", "Voice file without values"))?;
    let embedding = numbers.trim().split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
    Ok(Voice { name: name.to_string(), embedding })
}

pub fn save(voice: &Voice) -> Result<()> {
    std::fs::create_dir_all(voices_dir())?;
    let numbers: Vec<String> = voice.embedding.iter().map(|x| x.to_string()).collect();
    std::fs::write(file_of(&voice.name), format!("{}\n{}\n", voice.name, numbers.join(",")))?;
    Ok(())
}

pub fn delete(name: &str) -> Result<()> {
    std::fs::remove_file(file_of(name))?;
    Ok(())
}

/// Learns a voice from a recording of one person speaking.
pub fn learn(name: &str, recording: &Path) -> Result<Voice> {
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
    Ok(Voice { name: name.to_string(), embedding: centroid.context(tr!("Keine Stimme erkannt", "No voice found"))? })
}

fn rms(samples: &[f32]) -> f32 {
    (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt()
}

/// For each speaker, the learned voice it is and how similar they are. Each voice names at
/// most one speaker, the most similar pairs going first.
pub fn recognize(centroids: &[Option<Vec<f32>>], voices: &[Voice]) -> Vec<Option<(usize, f32)>> {
    let mut pairs: Vec<(usize, usize, f32)> = Vec::new();
    for (s, c) in centroids.iter().enumerate() {
        let Some(c) = c else { continue };
        for (v, voice) in voices.iter().enumerate() {
            if voice.embedding.len() == c.len() {
                let sim: f32 = c.iter().zip(&voice.embedding).map(|(a, b)| a * b).sum();
                if sim >= MATCH_SIMILARITY {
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
        let voice = learn("Test", Path::new(&sample)).unwrap();
        let norm: f32 = voice.embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        println!("{} values, norm {norm:.3}", voice.embedding.len());
        assert!((norm - 1.0).abs() < 1e-3);
    }

    #[test]
    fn each_voice_names_one_speaker() {
        let voices = vec![
            Voice { name: "Anna".into(), embedding: vec![1.0, 0.0] },
            Voice { name: "Ben".into(), embedding: vec![0.0, 1.0] },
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
