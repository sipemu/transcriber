//! Microphone capture: records the default input device into a mono WAV file.
//!
//! cpal streams are not `Send` on every platform, so the stream lives on its own thread for the
//! whole recording. The UI only holds a stop channel and the current input level.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat};

type Writer = Arc<Mutex<Option<hound::WavWriter<std::io::BufWriter<std::fs::File>>>>>;

pub struct Recording {
    stop: Sender<()>,
    level: Arc<AtomicU32>,
    started: Instant,
}

impl Recording {
    /// Starts recording to `path`. `done` is called on the recording thread with the finished
    /// file, or with the error that stopped it.
    pub fn start(path: PathBuf, done: impl FnOnce(Result<PathBuf>) + Send + 'static) -> Recording {
        let (stop, stopped) = channel();
        let level = Arc::new(AtomicU32::new(0));
        let level_in = level.clone();
        std::thread::spawn(move || {
            let result = record(&path, &level_in, || {
                let _ = stopped.recv();
            });
            done(result.map(|()| compress(path)));
        });
        Recording { stop, level, started: Instant::now() }
    }

    pub fn stop(&self) {
        let _ = self.stop.send(());
    }

    /// Peak level of the last audio block, 0.0 to 1.0.
    pub fn level(&self) -> f32 {
        f32::from_bits(self.level.load(Ordering::Relaxed))
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }
}

fn record(path: &PathBuf, level: &Arc<AtomicU32>, wait: impl FnOnce()) -> Result<()> {
    let host = cpal::default_host();
    let device = host.default_input_device().context("Kein Mikrofon gefunden")?;
    let config = device.default_input_config().context("Mikrofon liefert kein Format")?;
    let channels = config.channels() as usize;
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
            let (w, l) = (writer.clone(), level.clone());
            device.build_input_stream(
                config.into(),
                move |data: &[i16], _: &_| write_block(data, channels, &w, &l),
                err_fn,
                None,
            )?
        }
        SampleFormat::I32 => {
            let (w, l) = (writer.clone(), level.clone());
            device.build_input_stream(
                config.into(),
                move |data: &[i32], _: &_| write_block(data, channels, &w, &l),
                err_fn,
                None,
            )?
        }
        SampleFormat::F32 => {
            let (w, l) = (writer.clone(), level.clone());
            device.build_input_stream(
                config.into(),
                move |data: &[f32], _: &_| write_block(data, channels, &w, &l),
                err_fn,
                None,
            )?
        }
        other => return Err(anyhow!("Nicht unterstütztes Sampleformat {other}")),
    };
    stream.play()?;
    wait();
    drop(stream);
    level.store(0, Ordering::Relaxed);
    let writer = writer.lock().unwrap().take().context("Aufnahme bereits beendet")?;
    writer.finalize()?;
    Ok(())
}

/// Converts the WAV file to Opus, about a tenth of its size, and returns the file to keep.
/// The WAV file stays if ffmpeg is missing or fails.
fn compress(wav: PathBuf) -> PathBuf {
    let ogg = wav.with_extension("ogg");
    let converted = std::process::Command::new("ffmpeg")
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

/// Mixes interleaved frames down to mono, appends them and updates the peak level.
fn write_block<T>(data: &[T], channels: usize, writer: &Writer, level: &AtomicU32)
where
    T: Sample,
    f32: FromSample<T>,
{
    let mut peak = 0.0f32;
    let Ok(mut guard) = writer.lock() else { return };
    let Some(writer) = guard.as_mut() else { return };
    for frame in data.chunks(channels) {
        let sum: f32 = frame.iter().map(|&s| f32::from_sample(s)).sum();
        let mono = sum / channels as f32;
        peak = peak.max(mono.abs());
        let _ = writer.write_sample((mono.clamp(-1.0, 1.0) * i16::MAX as f32) as i16);
    }
    level.store(peak.min(1.0).to_bits(), Ordering::Relaxed);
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
