//! NVIDIA's Parakeet TDT 0.6B v3 through sherpa-onnx: fast on the CPU, 25 European languages
//! with German among them, the language found by itself. It gives no word times, so Silero VAD
//! cuts the audio into stretches of speech and each becomes one segment.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail};
use sherpa_rs::transducer::{TransducerConfig, TransducerRecognizer};

use crate::transcribe::{Segment, speech_pieces, vad_model};
use crate::tr;

pub const FILE: &str = "parakeet-tdt-0.6b-v3";
const DIR: &str = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8";
pub const URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2";
pub const SHA256: &str = "1495e91b59d7fc53ddca91f3431758ec99f8fa253fdb0e1e851be0f72b14b0f9";
/// Longer stretches of speech are cut, at their quietest moment, into pieces of at most this.
const MAX_PIECE_SECONDS: f32 = 20.0;

/// The unpacked model folder inside `models`.
pub fn model_dir(models: &Path) -> PathBuf {
    models.join(DIR)
}

/// Unpacks the downloaded archive into `models`.
pub fn unpack(archive: &Path, models: &Path) -> Result<()> {
    let ok = std::process::Command::new("tar").arg("xjf").arg(archive).arg("-C").arg(models).status()?.success();
    let _ = std::fs::remove_file(archive);
    if !ok || !model_dir(models).join("tokens.txt").is_file() {
        bail!("{}", tr!("Parakeet konnte nicht entpackt werden", "Could not unpack Parakeet"));
    }
    Ok(())
}

pub fn transcribe(
    dir: &Path,
    audio: &[f32],
    cancel: &AtomicBool,
    mut progress: impl FnMut(i32),
    mut on_segment: impl FnMut(Segment),
) -> Result<Vec<Segment>> {
    let file = |name: &str| dir.join(name).to_str().map(str::to_string).context(tr!("Pfad ist kein UTF-8", "Path is not UTF-8"));
    let config = TransducerConfig {
        encoder: file("encoder.int8.onnx")?,
        decoder: file("decoder.int8.onnx")?,
        joiner: file("joiner.int8.onnx")?,
        tokens: file("tokens.txt")?,
        model_type: "nemo_transducer".into(),
        num_threads: std::thread::available_parallelism().map_or(4, |n| n.get()).min(8) as i32,
        sample_rate: 16_000,
        feature_dim: 80,
        decoding_method: "greedy_search".into(),
        provider: Some(crate::diarize::provider().into()),
        ..TransducerConfig::default()
    };
    let mut recognizer = TransducerRecognizer::new(config).map_err(|e| anyhow::anyhow!("Parakeet: {e}"))?;
    let pieces = split_long(speech_pieces(audio, &vad_model()?)?, audio);
    let mut segments = Vec::new();
    for (i, (start, end)) in pieces.iter().copied().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            bail!("{}", tr!("Abgebrochen", "Cancelled"));
        }
        let (from, to) = ((start * 16_000.0) as usize, ((end * 16_000.0) as usize).min(audio.len()));
        let text = recognizer.transcribe(16_000, &audio[from..to]).trim().to_string();
        if !text.is_empty() {
            let segment = Segment { start, end, text, ..Segment::default() };
            on_segment(segment.clone());
            segments.push(segment);
        }
        progress(((i + 1) * 100 / pieces.len().max(1)) as i32);
    }
    Ok(segments)
}

/// Cuts stretches longer than `MAX_PIECE_SECONDS` at the quietest 100 ms in their second half.
fn split_long(pieces: Vec<(f32, f32)>, audio: &[f32]) -> Vec<(f32, f32)> {
    let mut out = Vec::new();
    for (mut start, end) in pieces {
        while end - start > MAX_PIECE_SECONDS {
            let window = 1_600;
            let from = ((start + MAX_PIECE_SECONDS / 2.0) * 16_000.0) as usize;
            let to = (((start + MAX_PIECE_SECONDS) * 16_000.0) as usize).min(audio.len().saturating_sub(window));
            let energy = |at: usize| audio[at..at + window].iter().map(|s| s * s).sum::<f32>();
            let cut = (from..to.max(from + 1)).step_by(window / 2).min_by(|&a, &b| energy(a).total_cmp(&energy(b)));
            let cut = cut.map_or(start + MAX_PIECE_SECONDS, |c| (c + window / 2) as f32 / 16_000.0);
            out.push((start, cut));
            start = cut;
        }
        out.push((start, end));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_long_speech_into_pieces() {
        let audio = vec![0.1f32; 16_000 * 50];
        let pieces = split_long(vec![(0.0, 50.0)], &audio);
        assert!(pieces.len() >= 3);
        assert!(pieces.iter().all(|(s, e)| e - s <= MAX_PIECE_SECONDS + 0.01));
        assert_eq!(pieces.last().unwrap().1, 50.0);
    }
}
