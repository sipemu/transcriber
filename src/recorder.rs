//! Microphone capture: records the default input device into a mono WAV file, and optionally
//! the computer's own sound beside it (the other side of an online meeting). Then the file is
//! stereo, the microphone on the left and the computer's sound on the right, and tagged so: a
//! sentence heard only on the left is the user's own.
//!
//! The computer's sound comes on Windows and macOS (14.6 and later) from cpal's loopback, an
//! input stream on the output device, and on Linux from PulseAudio's or PipeWire's monitor of the
//! default output, read through ffmpeg.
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
    /// The computer's sound beside the microphone: its own level and pause, no live buffer.
    system: Option<Arc<Shared>>,
    /// Why the computer's sound could not be recorded, once known.
    system_error: Mutex<Option<String>>,
    /// Whether samples also go to `live`.
    no_live: bool,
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
    /// Stops the recording of the computer's sound, if there is one.
    stop_system: Option<Sender<()>>,
    shared: Arc<Shared>,
    started: Instant,
    /// Time spent paused, not counting a pause still going on.
    paused_for: Duration,
    paused_since: Option<Instant>,
}

impl Recording {
    /// Starts recording the microphone to `path`. `done` is called on the recording thread with
    /// the finished file, or with the error that stopped it.
    pub fn start(path: PathBuf, done: impl FnOnce(Result<PathBuf>) + Send + 'static) -> Recording {
        Recording::start_with(path, false, done)
    }

    /// Like `start`, with `system` also the computer's own sound, mixed into the same file when
    /// the recording ends. If that sound cannot be recorded, the microphone still is, and
    /// `system_error` says why.
    pub fn start_with(path: PathBuf, system: bool, done: impl FnOnce(Result<PathBuf>) + Send + 'static) -> Recording {
        let (stop, stopped) = channel();
        let system_shared = system.then(|| Arc::new(Shared { no_live: true, ..Shared::default() }));
        let shared = Arc::new(Shared { system: system_shared.clone(), ..Shared::default() });
        let (stop_system, system_thread) = match system_shared {
            Some(system_shared) => {
                let (stop, stopped) = channel::<()>();
                let file = path.with_extension("system.wav");
                let (errors, thread_shared) = (shared.clone(), system_shared.clone());
                let thread = std::thread::spawn(move || {
                    let result = record_system(&file, &thread_shared, || {
                        let _ = stopped.recv();
                    });
                    if let Err(e) = &result {
                        *errors.system_error.lock().unwrap() = Some(format!("{e:#}"));
                    }
                    result.map(|()| file)
                });
                (Some(stop), Some(thread))
            }
            None => (None, None),
        };
        let stream_shared = shared.clone();
        std::thread::spawn(move || {
            let result = record(&path, &stream_shared, || {
                let _ = stopped.recv();
            });
            // The computer's sound ends with the microphone (`stop` ends both).
            let system_file = system_thread.and_then(|t| t.join().ok()).and_then(Result::ok);
            done(result.map(|()| {
                if let Some(file) = system_file {
                    mix(&path, &file);
                }
                compress(path)
            }));
        });
        Recording { stop, stop_system, shared, started: Instant::now(), paused_for: Duration::ZERO, paused_since: None }
    }

    pub fn stop(&self) {
        if let Some(stop) = &self.stop_system {
            let _ = stop.send(());
        }
        let _ = self.stop.send(());
    }

    /// Why the computer's sound is not being recorded, if it was asked for and failed.
    pub fn system_error(&self) -> Option<String> {
        self.shared.system_error.lock().unwrap().clone()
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
        if let Some(system) = &self.shared.system {
            system.paused.store(paused, Ordering::Relaxed);
        }
    }

    pub fn paused(&self) -> bool {
        self.paused_since.is_some()
    }

    /// Peak level of the last audio block, 0.0 to 1.0; with the computer's sound, the louder of
    /// the two.
    pub fn level(&self) -> f32 {
        if self.paused() {
            return 0.0;
        }
        let level = |s: &Shared| f32::from_bits(s.level.load(Ordering::Relaxed));
        level(&self.shared).max(self.shared.system.as_deref().map_or(0.0, level))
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
    capture(&device, config, path, shared, wait)
}

/// The computer's sound through cpal's loopback: an input stream on the output device.
#[cfg(any(windows, target_os = "macos"))]
fn record_system(path: &PathBuf, shared: &Arc<Shared>, wait: impl FnOnce()) -> Result<()> {
    let host = cpal::default_host();
    let device = host.default_output_device().context(tr!("Kein Ausgabegerät gefunden", "No output device found"))?;
    let config = device.default_output_config().context(tr!("Ausgabegerät liefert kein Format", "The output device gives no format"))?;
    capture(&device, config, path, shared, wait)
}

/// The computer's sound from the monitor of the default output (PulseAudio, or PipeWire's
/// PulseAudio server), read through ffmpeg as raw samples.
#[cfg(target_os = "linux")]
fn record_system(path: &PathBuf, shared: &Arc<Shared>, wait: impl FnOnce()) -> Result<()> {
    use std::io::Read;
    const RATE: u32 = 48_000;
    let mut child = crate::platform::command(crate::platform::ffmpeg())
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-f", "pulse", "-i", "@DEFAULT_MONITOR@"])
        .args(["-ac", "1", "-ar", &RATE.to_string(), "-f", "f32le", "-"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .context(tr!("ffmpeg konnte nicht gestartet werden", "Could not start ffmpeg"))?;
    let mut stdout = child.stdout.take().context("ffmpeg stdout")?;
    let spec = hound::WavSpec { channels: 1, sample_rate: RATE, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let writer: Writer = Arc::new(Mutex::new(Some(hound::WavWriter::create(path, spec)?)));
    let (reader_writer, reader_shared) = (writer.clone(), shared.clone());
    let reader = std::thread::spawn(move || {
        let mut buf = vec![0u8; 4096];
        let mut read = 0usize;
        loop {
            match stdout.read(&mut buf[read..]) {
                Ok(0) | Err(_) => break read,
                Ok(n) => {
                    let whole = (read + n) / 4 * 4;
                    let samples: Vec<f32> =
                        buf[..whole].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                    write_block(&samples, 1, &reader_writer, &reader_shared);
                    buf.copy_within(whole..read + n, 0);
                    read = read + n - whole;
                }
            }
        }
    });
    // ffmpeg gives up at once when there is no monitor, or no PulseAudio input built in.
    std::thread::sleep(Duration::from_millis(500));
    if let Ok(Some(status)) = child.try_wait() {
        let _ = reader.join();
        anyhow::bail!(
            "{}",
            tr!(
                "Ton des Rechners nicht verfügbar (ffmpeg mit PulseAudio, Status {}); nur das Mikrofon wird aufgenommen",
                "The computer's sound is not available (ffmpeg with PulseAudio, status {}); only the microphone is recorded",
                status
            )
        );
    }
    wait();
    let _ = child.kill();
    let _ = child.wait();
    let _ = reader.join();
    shared.level.store(0, Ordering::Relaxed);
    let writer = writer.lock().unwrap().take().context(tr!("Aufnahme bereits beendet", "Recording already ended"))?;
    writer.finalize()?;
    Ok(())
}

#[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
fn record_system(_path: &PathBuf, _shared: &Arc<Shared>, _wait: impl FnOnce()) -> Result<()> {
    anyhow::bail!("{}", tr!("Ton des Rechners geht hier nicht", "The computer's sound is not supported here"))
}

/// Records `device` with `config` into a mono WAV file until `wait` returns.
fn capture(device: &cpal::Device, config: cpal::SupportedStreamConfig, path: &PathBuf, shared: &Arc<Shared>, wait: impl FnOnce()) -> Result<()> {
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

/// The tag of a recording with the microphone on the left and the computer's sound on the right.
pub const TWO_CHANNELS: &str = "transcriber: microphone left, computer sound right";

/// Puts the computer's sound beside the microphone in one stereo WAV file, and removes the
/// separate file. Decoded to mono, as for transcription, the two are mixed. The microphone's
/// file stays as it was if ffmpeg fails.
fn mix(microphone: &PathBuf, system: &PathBuf) {
    let mixed = microphone.with_extension("mixed.wav");
    let ok = crate::platform::command(crate::platform::ffmpeg())
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(microphone)
        .arg("-i")
        .arg(system)
        .args(["-filter_complex", "[0:a][1:a]amerge=inputs=2[a]", "-map", "[a]", "-ac", "2"])
        .args(["-metadata", &format!("comment={TWO_CHANNELS}")])
        .arg(&mixed)
        .status()
        .is_ok_and(|s| s.success());
    if ok && std::fs::rename(&mixed, microphone).is_ok() {
        let _ = std::fs::remove_file(system);
    } else {
        let _ = std::fs::remove_file(&mixed);
        crate::log::line(format_args!("Mischen mit dem Ton des Rechners fehlgeschlagen; {} bleibt", system.display()));
    }
}

/// Whether `path` is a recording with the microphone and the computer's sound side by side. Ogg
/// keeps the tag with the audio stream rather than the file, so it is read from what ffmpeg
/// prints about the file.
pub fn two_channels(path: &std::path::Path) -> bool {
    let output = crate::platform::command(crate::platform::ffmpeg()).args(["-nostdin", "-hide_banner", "-i"]).arg(path).output();
    output.is_ok_and(|o| String::from_utf8_lossy(&o.stderr).contains(TWO_CHANNELS))
}

/// Converts the WAV file to Opus, about a tenth of its size, and returns the file to keep.
/// The WAV file stays if ffmpeg is missing or fails.
fn compress(wav: PathBuf) -> PathBuf {
    let ogg = wav.with_extension("ogg");
    let stereo = hound::WavReader::open(&wav).is_ok_and(|r| r.spec().channels == 2);
    let converted = crate::platform::command(crate::platform::ffmpeg())
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(&wav)
        .args(["-c:a", "libopus", "-b:a", if stereo { "64k" } else { "48k" }])
        .args(if stereo { vec!["-metadata".to_string(), format!("comment={TWO_CHANNELS}")] } else { Vec::new() })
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
    if !shared.no_live {
        if let Ok(mut live) = shared.live.lock() {
            live.extend_from_slice(&mono);
        }
    }
    shared.level.store(peak.min(1.0).to_bits(), Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records 2 s of microphone and computer sound while a tone plays, and checks the tone is in
    /// the mixed file; run with `--ignored`.
    #[test]
    #[ignore]
    fn records_the_computers_sound() {
        let path = std::env::temp_dir().join("transcriber-system-test.wav");
        let (done, finished) = channel();
        let recording = Recording::start_with(path.clone(), true, move |r| done.send(r).unwrap());
        std::thread::sleep(Duration::from_millis(600));
        let _ = crate::platform::command("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-re", "-f", "lavfi", "-i", "sine=frequency=880:duration=1", "-f", "pulse", "default"])
            .status();
        std::thread::sleep(Duration::from_millis(400));
        assert_eq!(recording.system_error(), None);
        recording.stop();
        let path = finished.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let audio = crate::transcribe::load_audio(&path).unwrap();
        let peak = audio.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        println!("{:.2} s, peak {peak:.3}, {}", audio.len() as f32 / 16_000.0, path.display());
        assert!(!path.with_extension("system.wav").exists());
        assert!(two_channels(&path), "not tagged as two channels");
        assert!(peak > 0.05, "the tone is missing");
        std::fs::remove_file(path).unwrap();
    }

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
