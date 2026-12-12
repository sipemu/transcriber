//! Microphone capture: records the default input device into a mono WAV file.
//!
//! cpal streams are not `Send` on every platform, so the stream lives on its own thread for the
//! whole recording. The UI holds a stop channel and the state shared with the stream: level,
//! pause, and the samples waiting for live transcription.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat};
use crate::tr;

type Writer = Arc<Mutex<Option<hound::WavWriter<std::io::BufWriter<std::fs::File>>>>>;

/// State the audio stream and the UI share.
#[derive(Default)]
pub struct Shared {
    /// Peak level of the last audio block, as f32 bits.
    level: AtomicU32,
    paused: AtomicBool,
    /// Mono samples at the device rate, recorded since live transcription last took them.
    live: Mutex<Vec<f32>>,
    rate: AtomicU32,
}

impl Shared {
    /// The mono samples recorded since the last call, and their sample rate.
    pub fn take_live(&self) -> (Vec<f32>, u32) {
        let samples = std::mem::take(&mut *self.live.lock().unwrap());
        (samples, self.rate.load(Ordering::Relaxed))
    }

    /// Adds samples as if the microphone had recorded them.
    #[cfg(test)]
    pub fn push(&self, samples: &[f32], rate: u32) {
        self.rate.store(rate, Ordering::Relaxed);
        self.live.lock().unwrap().extend_from_slice(samples);
    }
}

pub struct Recording {
    stop: Sender<()>,
    shared: Arc<Shared>,
    started: Instant,
    /// Time spent paused, not counting a pause still going on.
    paused_for: Duration,
    paused_since: Option<Instant>,
}

impl Recording {
    /// Starts recording to `path`. `done` is called on the recording thread with the finished
    /// file, or with the error that stopped it.
    pub fn start(path: PathBuf, done: impl FnOnce(Result<PathBuf>) + Send + 'static) -> Recording {
        let (stop, stopped) = channel();
        let shared = Arc::new(Shared::default());
        let stream_shared = shared.clone();
        std::thread::spawn(move || {
            let result = record(&path, &stream_shared, || {
                let _ = stopped.recv();
            });
            done(result.map(|()| compress(path)));
        });
        Recording { stop, shared, started: Instant::now(), paused_for: Duration::ZERO, paused_since: None }
    }

    pub fn stop(&self) {
        let _ = self.stop.send(());
    }

    pub fn shared(&self) -> Arc<Shared> {
        self.shared.clone()
    }

    /// Pauses or resumes; while paused, nothing is written.
    pub fn set_paused(&mut self, paused: bool) {
        match (paused, self.paused_since) {
            (true, None) => self.paused_since = Some(Instant::now()),
            (false, Some(since)) => {
                self.paused_for += since.elapsed();
                self.paused_since = None;
            }
            _ => {}
        }
        self.shared.paused.store(paused, Ordering::Relaxed);
    }

    pub fn paused(&self) -> bool {
        self.paused_since.is_some()
    }

    /// Peak level of the last audio block, 0.0 to 1.0.
    pub fn level(&self) -> f32 {
        if self.paused() { 0.0 } else { f32::from_bits(self.shared.level.load(Ordering::Relaxed)) }
    }

    /// The length of the recording so far, without pauses.
    pub fn elapsed(&self) -> Duration {
        let pause = self.paused_since.map_or(Duration::ZERO, |s| s.elapsed());
        self.started.elapsed().saturating_sub(self.paused_for + pause)
    }
}

fn record(path: &PathBuf, shared: &Arc<Shared>, wait: impl FnOnce()) -> Result<()> {
    let host = cpal::default_host();
    let device = host.default_input_device().context(tr!("Kein Mikrofon gefunden", "No microphone found"))?;
    let config = device.default_input_config().context(tr!("Mikrofon liefert kein Format", "The microphone gives no format"))?;
    let channels = config.channels() as usize;
    shared.rate.store(config.sample_rate(), Ordering::Relaxed);
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: config.sample_rate(),
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let writer: Writer = Arc::new(Mutex::new(Some(hound::WavWriter::create(path, spec)?)));

    let err_fn = |err| eprintln!("Audio-Fehler: {err}");
    let stream = match config.sample_format() {
        SampleFormat::I16 => {
            let (w, l) = (writer.clone(), shared.clone());
            device.build_input_stream(
                config.into(),
                move |data: &[i16], _: &_| write_block(data, channels, &w, &l),
                err_fn,
                None,
            )?
        }
        SampleFormat::I32 => {
            let (w, l) = (writer.clone(), shared.clone());
            device.build_input_stream(
                config.into(),
                move |data: &[i32], _: &_| write_block(data, channels, &w, &l),
                err_fn,
                None,
            )?
        }
        SampleFormat::F32 => {
            let (w, l) = (writer.clone(), shared.clone());
            device.build_input_stream(
                config.into(),
                move |data: &[f32], _: &_| write_block(data, channels, &w, &l),
                err_fn,
                None,
            )?
        }
        other => return Err(anyhow!("{}", tr!("Nicht unterstütztes Sampleformat {}", "Unsupported sample format {}", other))),
    };
    stream.play()?;
    wait();
    drop(stream);
    shared.level.store(0, Ordering::Relaxed);
    let writer = writer.lock().unwrap().take().context(tr!("Aufnahme bereits beendet", "Recording already ended"))?;
    writer.finalize()?;
    Ok(())
}

/// Converts the WAV file to Opus, about a tenth of its size, and returns the file to keep.
/// The WAV file stays if ffmpeg is missing or fails.
fn compress(wav: PathBuf) -> PathBuf {
    let ogg = wav.with_extension("ogg");
    let converted = crate::platform::command(crate::platform::ffmpeg())
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(&wav)
        .args(["-c:a", "libopus", "-b:a", "48k"])
        .arg(&ogg)
        .status()
        .is_ok_and(|s| s.success());
    if converted {
        let _ = std::fs::remove_file(&wav);
        ogg
    } else {
        wav
    }
}

/// Mixes interleaved frames down to mono, appends them to the file and the live buffer and
/// updates the peak level; while paused, drops them.
fn write_block<T>(data: &[T], channels: usize, writer: &Writer, shared: &Shared)
where
    T: Sample,
    f32: FromSample<T>,
{
    if shared.paused.load(Ordering::Relaxed) {
        return;
    }
    let mono: Vec<f32> = data
        .chunks(channels)
        .map(|frame| frame.iter().map(|&s| f32::from_sample(s)).sum::<f32>() / channels as f32)
        .collect();
    let peak = mono.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    if let Ok(mut guard) = writer.lock() {
        if let Some(writer) = guard.as_mut() {
            for &s in &mono {
                let _ = writer.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16);
            }
        }
    }
    if let Ok(mut live) = shared.live.lock() {
        live.extend_from_slice(&mono);
    }
    shared.level.store(peak.min(1.0).to_bits(), Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records 1.5 s from the default microphone; run with `--ignored`.
    #[test]
    #[ignore]
    fn records_from_microphone() {
        let path = std::env::temp_dir().join("transcriber-test.wav");
        let (done, finished) = channel();
        let recording = Recording::start(path.clone(), move |r| done.send(r).unwrap());
        std::thread::sleep(Duration::from_millis(1500));
        recording.stop();
        let path = finished.recv_timeout(Duration::from_secs(10)).unwrap().unwrap();
        let seconds = crate::transcribe::load_audio(&path).unwrap().len() as f32 / 16_000.0;
        println!("recorded {seconds:.2} s to {}", path.display());
        assert!(seconds > 1.0);
        std::fs::remove_file(path).unwrap();
    }
}
