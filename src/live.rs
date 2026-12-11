//! Transcription while recording: every few seconds the new audio goes to Whisper, cut at the
//! quietest moment so that no word is split. The text is a preview; after the recording, the
//! whole file is transcribed again with speakers.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::recorder::Shared;
use crate::transcribe::{Callbacks, Decode, Engine, Model, Segment};

const RATE: usize = 16_000;
/// How much new audio waits before it is transcribed.
const CHUNK_SECONDS: usize = 8;
/// The cut is placed at the quietest 100 ms within this much audio before the chunk's end.
const CUT_SEARCH_SECONDS: f32 = 1.5;
/// A chunk quieter than this (RMS) is silence and skipped: Whisper makes up text in silence.
const SILENCE_RMS: f32 = 0.002;

/// Transcribes the recording's audio as it comes until `stop` is set, then the rest.
/// `send` gets each segment with times from the start of the recording.
pub fn run(
    shared: Arc<Shared>,
    stop: Arc<AtomicBool>,
    engine: Engine,
    model: Model,
    decode: Decode,
    send: impl Fn(Segment),
) {
    let mut pending: Vec<f32> = Vec::new();
    // Seconds of the recording already transcribed or skipped.
    let mut done = 0.0f32;
    let never = Arc::new(AtomicBool::new(false));
    loop {
        std::thread::sleep(Duration::from_millis(500));
        let stopping = stop.load(Ordering::Relaxed);
        let (samples, rate) = shared.take_live();
        if rate > 0 {
            pending.extend(resample(&samples, rate as usize));
        }
        if pending.len() < CHUNK_SECONDS * RATE && !(stopping && !pending.is_empty()) {
            if stopping {
                return;
            }
            continue;
        }
        let cut = if stopping { pending.len() } else { quietest_cut(&pending) };
        let chunk: Vec<f32> = pending.drain(..cut).collect();
        if rms(&chunk) >= SILENCE_RMS {
            let callbacks = Callbacks {
                loading_model: Box::new(|| {}),
                progress: Box::new(|_| {}),
                segment: Box::new(|_| {}),
            };
            if let Ok(segments) = engine.transcribe(&chunk, model, &decode, &never, callbacks) {
                for mut s in segments {
                    s.start += done;
                    s.end += done;
                    for w in &mut s.words {
                        w.start += done;
                        w.end += done;
                    }
                    send(s);
                }
            }
        }
        done += chunk.len() as f32 / RATE as f32;
    }
}

/// Linear interpolation from `rate` to 16 kHz.
fn resample(samples: &[f32], rate: usize) -> Vec<f32> {
    if rate == RATE || samples.is_empty() {
        return samples.to_vec();
    }
    let step = rate as f64 / RATE as f64;
    let n = (samples.len() as f64 / step) as usize;
    (0..n)
        .map(|i| {
            let at = i as f64 * step;
            let j = at as usize;
            let next = samples.get(j + 1).copied().unwrap_or(samples[j]);
            samples[j] + (next - samples[j]) * (at - j as f64) as f32
        })
        .collect()
}

/// The end of the quietest 100 ms near the end of `audio`, where a cut splits no word.
fn quietest_cut(audio: &[f32]) -> usize {
    let window = RATE / 10;
    let from = audio.len().saturating_sub((CUT_SEARCH_SECONDS * RATE as f32) as usize);
    (from..audio.len().saturating_sub(window))
        .step_by(window / 4)
        .min_by(|&a, &b| rms(&audio[a..a + window]).total_cmp(&rms(&audio[b..b + window])))
        .map_or(audio.len(), |start| start + window / 2)
}

fn rms(samples: &[f32]) -> f32 {
    (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds `TRANSCRIBER_SAMPLE` in real time as from a microphone and prints the live
    /// segments; run with `--ignored`.
    #[test]
    #[ignore]
    fn transcribes_while_recording() {
        let sample = std::env::var("TRANSCRIBER_SAMPLE").unwrap();
        let audio = crate::transcribe::load_audio(std::path::Path::new(&sample)).unwrap();
        let shared = Arc::new(Shared::default());
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = {
            let (shared, stop) = (shared.clone(), stop.clone());
            let model = crate::transcribe::MODELS[0];
            let decode = Decode { language: Some("de"), ..Decode::default() };
            std::thread::spawn(move || run(shared, stop, Engine::default(), model, decode, |s| tx.send(s).unwrap()))
        };
        let started = std::time::Instant::now();
        for second in audio.chunks(RATE) {
            shared.push(second, RATE as u32);
            std::thread::sleep(Duration::from_secs(1));
            while let Ok(s) = rx.try_recv() {
                println!("{:5.1}s  {:6.2}-{:6.2} {}", started.elapsed().as_secs_f32(), s.start, s.end, s.text);
            }
        }
        stop.store(true, Ordering::Relaxed);
        worker.join().unwrap();
        for s in rx.try_iter() {
            println!("{:5.1}s  {:6.2}-{:6.2} {}", started.elapsed().as_secs_f32(), s.start, s.end, s.text);
        }
    }

    #[test]
    fn halves_48_to_16_khz() {
        let samples: Vec<f32> = (0..48).map(|i| i as f32).collect();
        let out = resample(&samples, 48_000);
        assert_eq!(out.len(), 16);
        assert_eq!(out[1], 3.0);
    }

    #[test]
    fn cuts_in_the_pause() {
        // Eight seconds of tone with a pause from 7.2 to 7.4 s.
        let audio: Vec<f32> = (0..8 * RATE)
            .map(|i| {
                let t = i as f32 / RATE as f32;
                if (7.2..7.4).contains(&t) { 0.0 } else { (t * 900.0).sin() * 0.3 }
            })
            .collect();
        let cut = quietest_cut(&audio) as f32 / RATE as f32;
        assert!((7.2..=7.4).contains(&cut), "{cut}");
    }
}
