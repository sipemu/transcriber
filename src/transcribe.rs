//! Whisper models (download and cache) and speech recognition on 16 kHz mono audio.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::download::{data_dir, download};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Model {
    pub name: &'static str,
    pub file: &'static str,
    pub size_mb: u32,
}

pub const MODELS: [Model; 6] = [
    Model { name: "large-v3-turbo (q5, empfohlen)", file: "ggml-large-v3-turbo-q5_0.bin", size_mb: 547 },
    Model { name: "large-v3-turbo", file: "ggml-large-v3-turbo.bin", size_mb: 1620 },
    Model { name: "medium", file: "ggml-medium.bin", size_mb: 1530 },
    Model { name: "small", file: "ggml-small.bin", size_mb: 488 },
    Model { name: "base", file: "ggml-base.bin", size_mb: 148 },
    Model { name: "tiny", file: "ggml-tiny.bin", size_mb: 78 },
];

impl Model {
    pub fn path(&self) -> PathBuf {
        data_dir().join("models").join(self.file)
    }

    pub fn is_downloaded(&self) -> bool {
        self.path().is_file()
    }

    pub fn download(&self, progress: impl FnMut(f32)) -> Result<()> {
        let url = format!("https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{}", self.file);
        download(&url, &self.path(), progress)
    }
}

/// Decodes any audio or video file to 16 kHz mono f32 with ffmpeg.
pub fn load_audio(path: &Path) -> Result<Vec<f32>> {
    let output = Command::new("ffmpeg")
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(["-f", "f32le", "-ac", "1", "-ar", "16000", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("ffmpeg konnte nicht gestartet werden (installiert?)")?;
    if !output.status.success() {
        bail!("ffmpeg: {}", String::from_utf8_lossy(&output.stderr).trim());
    }
    Ok(output
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// A word with its time in seconds; punctuation belongs to the word before it.
#[derive(Clone, Debug)]
pub struct Word {
    pub start: f32,
    pub end: f32,
    pub text: String,
}

#[derive(Clone, Debug, Default)]
pub struct Segment {
    /// Start and end in seconds.
    pub start: f32,
    pub end: f32,
    pub text: String,
    pub speaker: Option<usize>,
    /// Probability per speaker from the voice of this segment alone; empty when unknown.
    pub probabilities: Vec<f32>,
    /// Another speaker talking at the same time for part of the segment.
    pub overlap: Option<usize>,
    /// The words with their times, for splitting the segment where the speaker changes.
    pub words: Vec<Word>,
}

/// Keeps the last loaded model so that consecutive transcriptions skip loading it.
#[derive(Clone, Default)]
pub struct Engine {
    loaded: Arc<Mutex<Option<(Model, WhisperContext)>>>,
}

pub struct Callbacks {
    pub loading_model: Box<dyn FnMut() + Send>,
    /// Percent done, 0 to 100.
    pub progress: Box<dyn FnMut(i32) + Send>,
    /// Each segment as soon as it is recognized; the final result may still differ.
    pub segment: Box<dyn FnMut(Segment) + Send>,
}

impl Engine {
    pub fn transcribe(
        &self,
        audio: &[f32],
        model: Model,
        language: Option<&str>,
        cancel: &Arc<AtomicBool>,
        mut callbacks: Callbacks,
    ) -> Result<Vec<Segment>> {
        let mut loaded = self.loaded.lock().unwrap();
        if loaded.as_ref().is_none_or(|(m, _)| *m != model) {
            (callbacks.loading_model)();
            *loaded = None;
            let path = model.path();
            let mut params = WhisperContextParameters::default();
            params.gpu_device(gpu_device());
            let ctx = WhisperContext::new_with_params(
                path.to_str().context("Modellpfad ist kein UTF-8")?,
                params,
            )
            .context("Modell konnte nicht geladen werden")?;
            *loaded = Some((model, ctx));
        }
        let ctx = &loaded.as_ref().unwrap().1;
        let mut state = ctx.create_state().context("Whisper-State")?;

        // Greedy decoding: beam search is several times slower on the CPU and did not finish two
        // minutes of audio in ten minutes on Vulkan (whisper-rs 0.16).
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 5 });
        params.set_language(Some(language.unwrap_or("auto")));
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(12);
        params.set_n_threads(threads as i32);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        // Short segments that end at word boundaries can be given to the right speaker.
        params.set_token_timestamps(true);
        params.set_split_on_word(true);
        params.set_max_len(120);

        let mut progress = callbacks.progress;
        progress(0);
        params.set_progress_callback_safe(move |p: i32| progress(p));
        let mut on_segment = callbacks.segment;
        params.set_segment_callback_safe(move |s: whisper_rs::SegmentCallbackData| {
            let text = s.text.trim();
            if !text.is_empty() {
                on_segment(Segment {
                    start: s.start_timestamp as f32 / 100.0,
                    end: s.end_timestamp as f32 / 100.0,
                    text: text.to_string(),
                    ..Segment::default()
                });
            }
        });

        // whisper-rs 0.16's `set_abort_callback_safe` casts its boxed closure to the wrong type
        // and aborts at once, so the flag is handed to the raw callback instead.
        unsafe extern "C" fn should_abort(flag: *mut std::ffi::c_void) -> bool {
            unsafe { (*(flag as *const AtomicBool)).load(Ordering::Relaxed) }
        }
        // SAFETY: `cancel` outlives `state.full`, which is the only caller of the callback.
        unsafe {
            params.set_abort_callback(Some(should_abort));
            params.set_abort_callback_user_data(Arc::as_ptr(cancel) as *mut std::ffi::c_void);
        }

        let result = state.full(params, audio);
        if cancel.load(Ordering::Relaxed) {
            bail!("Abgebrochen");
        }
        result.context("Transkription fehlgeschlagen")?;
        let eot = ctx.token_eot();
        Ok(state
            .as_iter()
            .map(|s| Segment {
                start: s.start_timestamp() as f32 / 100.0,
                end: s.end_timestamp() as f32 / 100.0,
                text: s.to_str_lossy().map(|t| t.trim().to_string()).unwrap_or_default(),
                words: words(&s, eot),
                ..Segment::default()
            })
            .filter(|s| !s.text.is_empty())
            .collect())
    }
}

/// The words of a segment from its tokens. A token starting with a space starts a word; the
/// bytes of a word are joined before decoding, as a token may hold half of a character.
fn words(segment: &whisper_rs::WhisperSegment<'_>, eot: i32) -> Vec<Word> {
    let mut words: Vec<(f32, f32, Vec<u8>)> = Vec::new();
    for i in 0..segment.n_tokens() {
        let Some(token) = segment.get_token(i) else { continue };
        let data = token.token_data();
        if data.id >= eot {
            continue;
        }
        let Ok(bytes) = token.to_bytes() else { continue };
        let (start, end) = (data.t0 as f32 / 100.0, data.t1 as f32 / 100.0);
        match words.last_mut() {
            Some(word) if !bytes.starts_with(b" ") => {
                word.1 = end;
                word.2.extend_from_slice(bytes);
            }
            _ => words.push((start, end, bytes.to_vec())),
        }
    }
    words
        .into_iter()
        .map(|(start, end, bytes)| Word {
            start,
            end,
            text: String::from_utf8_lossy(&bytes).trim().to_string(),
        })
        .filter(|w| !w.text.is_empty())
        .collect()
}

/// Vulkan lists an integrated GPU first on many laptops; prefer a dedicated card, which is
/// several times faster.
#[cfg(feature = "gpu")]
fn gpu_device() -> i32 {
    let devices = whisper_rs::vulkan::list_devices();
    let integrated = |name: &str| name.contains("Intel") || name.contains("llvmpipe");
    devices.iter().find(|d| !integrated(&d.name)).or(devices.first()).map_or(0, |d| d.id)
}

#[cfg(not(feature = "gpu"))]
fn gpu_device() -> i32 {
    0
}

pub fn clock(seconds: f32) -> String {
    let s = seconds.max(0.0) as u32;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    } else {
        format!("{:02}:{:02}", s / 60, s % 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Times `TRANSCRIBER_MODEL` (a file name) on `TRANSCRIBER_SAMPLE`; run with `--ignored`.
    #[test]
    #[ignore]
    fn speed() {
        let sample = std::env::var("TRANSCRIBER_SAMPLE").expect("TRANSCRIBER_SAMPLE");
        let file = std::env::var("TRANSCRIBER_MODEL").unwrap_or("ggml-tiny.bin".into());
        let model = *MODELS.iter().find(|m| m.file == file).expect("unknown model");
        let audio = load_audio(Path::new(&sample)).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let callbacks = Callbacks {
            loading_model: Box::new(|| {}),
            progress: Box::new(|_| {}),
            segment: Box::new(|_| {}),
        };
        let started = std::time::Instant::now();
        let segments = Engine::default().transcribe(&audio, model, Some("de"), &cancel, callbacks).unwrap();
        let seconds = audio.len() as f32 / 16_000.0;
        let took = started.elapsed().as_secs_f32();
        println!("{file}: {seconds:.0} s audio in {took:.1} s ({:.1}x realtime), {} segments", seconds / took, segments.len());
    }
}
