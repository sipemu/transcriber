//! Plays 16 kHz mono audio on the default output device, from a given position.
//!
//! Like the recorder, the cpal stream lives on its own thread; the UI holds the stop flag and
//! reads the position.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample};
use crate::tr;

const RATE: f64 = 16_000.0;

pub struct Player {
    stop: Arc<AtomicBool>,
    finished: Arc<AtomicBool>,
    /// The sample being played, at 16 kHz.
    position: Arc<AtomicU64>,
}

impl Player {
    /// Starts playing `audio` at `from` seconds.
    pub fn start(audio: Arc<Vec<f32>>, from: f32) -> Player {
        let stop = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));
        let position = Arc::new(AtomicU64::new((from.max(0.0) as f64 * RATE) as u64));
        let player = Player { stop: stop.clone(), finished: finished.clone(), position: position.clone() };
        std::thread::spawn(move || {
            if let Err(e) = play(audio, &stop, &finished, &position) {
                eprintln!("Wiedergabe: {e:#}");
            }
            finished.store(true, Ordering::Relaxed);
        });
        player
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Whether the audio ended, was stopped or could not be played.
    pub fn finished(&self) -> bool {
        self.finished.load(Ordering::Relaxed)
    }

    /// The position in seconds.
    pub fn position(&self) -> f32 {
        (self.position.load(Ordering::Relaxed) as f64 / RATE) as f32
    }
}

/// A short two-note chime, rising for a start and falling for a stop, played in the
/// background.
pub fn chime(rising: bool) {
    let (low, high) = (660.0f32, 880.0f32);
    let notes = if rising { [low, high] } else { [high, low] };
    let mut samples = Vec::new();
    for frequency in notes {
        let n = (RATE * 0.09) as usize;
        samples.extend((0..n).map(|i| {
            let t = i as f32 / RATE as f32;
            // Faded in and out so that it does not click.
            let fade = (i.min(n - i) as f32 / 400.0).min(1.0);
            (t * frequency * std::f32::consts::TAU).sin() * 0.15 * fade
        }));
    }
    std::thread::spawn(move || {
        let player = Player::start(Arc::new(samples), 0.0);
        while !player.finished() {
            std::thread::sleep(Duration::from_millis(20));
        }
    });
}

impl Drop for Player {
    fn drop(&mut self) {
        self.stop();
    }
}

fn play(
    audio: Arc<Vec<f32>>,
    stop: &Arc<AtomicBool>,
    finished: &Arc<AtomicBool>,
    position: &Arc<AtomicU64>,
) -> Result<()> {
    let device = cpal::default_host().default_output_device().context(tr!("Kein Ausgabegerät", "No output device"))?;
    let config = device.default_output_config().context(tr!("Ausgabegerät liefert kein Format", "The output device gives no format"))?;
    let stream = match config.sample_format() {
        SampleFormat::F32 => build::<f32>(&device, config.into(), audio, finished, position)?,
        SampleFormat::I16 => build::<i16>(&device, config.into(), audio, finished, position)?,
        SampleFormat::I32 => build::<i32>(&device, config.into(), audio, finished, position)?,
        other => return Err(anyhow!("{}", tr!("Nicht unterstütztes Sampleformat {}", "Unsupported sample format {}", other))),
    };
    stream.play()?;
    while !stop.load(Ordering::Relaxed) && !finished.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

/// An output stream that resamples `audio` to the device rate by linear interpolation and
/// copies it to every channel.
fn build<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    audio: Arc<Vec<f32>>,
    finished: &Arc<AtomicBool>,
    position: &Arc<AtomicU64>,
) -> Result<cpal::Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels as usize;
    let step = RATE / config.sample_rate as f64;
    let mut at = position.load(Ordering::Relaxed) as f64;
    let (finished, position) = (finished.clone(), position.clone());
    let stream = device.build_output_stream(
        config,
        move |data: &mut [T], _: &_| {
            for frame in data.chunks_mut(channels) {
                let i = at as usize;
                let value = match (audio.get(i), audio.get(i + 1)) {
                    (Some(&a), Some(&b)) => a + (b - a) * (at - i as f64) as f32,
                    (Some(&a), None) => a,
                    _ => {
                        finished.store(true, Ordering::Relaxed);
                        0.0
                    }
                };
                frame.iter_mut().for_each(|s| *s = T::from_sample(value));
                at += step;
            }
            position.store(at as u64, Ordering::Relaxed);
        },
        |err| eprintln!("Wiedergabefehler: {err}"),
        None,
    )?;
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plays half a second of silence on the default output; run with `--ignored`.
    #[test]
    #[ignore]
    fn plays_to_the_end() {
        let player = Player::start(Arc::new(vec![0.0; 8_000]), 0.0);
        std::thread::sleep(Duration::from_millis(1500));
        assert!(player.finished());
        assert!(player.position() >= 0.49, "{}", player.position());
    }
}
