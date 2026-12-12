//! Whisper models (download and cache) and speech recognition on 16 kHz mono audio.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::download::{data_dir, download};
use crate::tr;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Model {
    pub name: &'static str,
    pub file: &'static str,
    pub size_mb: u32,
    /// SHA256 of the file from Hugging Face; `None` for models placed in the folder by hand.
    pub sha256: Option<&'static str>,
}

pub const MODELS: [Model; 9] = [
    Model { name: "large-v3-turbo (q5, empfohlen)", file: "ggml-large-v3-turbo-q5_0.bin", size_mb: 547, sha256: Some("394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2") },
    Model { name: "large-v3 (q5, genauer)", file: "ggml-large-v3-q5_0.bin", size_mb: 1080, sha256: Some("d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1") },
    Model { name: "large-v3 (am genauesten)", file: "ggml-large-v3.bin", size_mb: 3100, sha256: Some("64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2") },
    Model { name: "large-v3-turbo", file: "ggml-large-v3-turbo.bin", size_mb: 1620, sha256: Some("1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69") },
    Model { name: "medium", file: "ggml-medium.bin", size_mb: 1530, sha256: Some("6c14d5adee5f86394037b4e4e8b59f1673b6cee10e3cf0b11bbdbee79c156208") },
    Model { name: "small", file: "ggml-small.bin", size_mb: 488, sha256: Some("1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b") },
    Model { name: "base", file: "ggml-base.bin", size_mb: 148, sha256: Some("60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe") },
    Model {
        name: "Parakeet V3 (schnell ohne Grafikkarte)",
        file: crate::parakeet::FILE,
        size_mb: 487,
        sha256: Some(crate::parakeet::SHA256),
    },
    Model { name: "tiny", file: "ggml-tiny.bin", size_mb: 78, sha256: Some("be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21") },
];

/// The built-in models, then any other `ggml-*.bin` placed in the models folder by hand.
pub fn models() -> Vec<Model> {
    let mut models = MODELS.to_vec();
    let Ok(entries) = std::fs::read_dir(data_dir().join("models")) else { return models };
    let mut own: Vec<(String, u64)> = entries
        .filter_map(|e| e.ok())
        .filter_map(|e| Some((e.file_name().into_string().ok()?, e.metadata().ok()?.len())))
        .filter(|(name, _)| name.starts_with("ggml-") && name.ends_with(".bin") && !name.contains("silero"))
        .filter(|(name, _)| !MODELS.iter().any(|m| m.file == name))
        .collect();
    own.sort();
    for (file, bytes) in own {
        let stem = file.trim_start_matches("ggml-").trim_end_matches(".bin");
        // A few names for the whole run of the app.
        let name: &'static str = Box::leak(tr!("{} (eigenes Modell)", "{} (own model)", stem).into_boxed_str());
        let file: &'static str = Box::leak(file.into_boxed_str());
        models.push(Model { name, file, size_mb: (bytes / 1_000_000) as u32, sha256: None });
    }
    models
}

impl Model {
    /// The name shown, in the language in use.
    pub fn label(&self) -> String {
        if !crate::lang::english() {
            return self.name.to_string();
        }
        self.name
            .replace("empfohlen", "recommended")
            .replace("am genauesten", "most accurate")
            .replace("genauer", "more accurate")
            .replace("schnell ohne Grafikkarte", "fast without a graphics card")
    }

    pub fn path(&self) -> PathBuf {
        let models = data_dir().join("models");
        if self.is_parakeet() { crate::parakeet::model_dir(&models) } else { models.join(self.file) }
    }

    /// Parakeet instead of Whisper.
    pub fn is_parakeet(&self) -> bool {
        self.file == crate::parakeet::FILE
    }

    pub fn is_downloaded(&self) -> bool {
        if self.is_parakeet() { self.path().join("tokens.txt").is_file() } else { self.path().is_file() }
    }

    pub fn download(&self, progress: impl FnMut(f32)) -> Result<()> {
        if self.is_parakeet() {
            let models = data_dir().join("models");
            let archive = models.join("parakeet.tar.bz2");
            download(crate::parakeet::URL, &archive, self.sha256, progress)?;
            return crate::parakeet::unpack(&archive, &models);
        }
        let url = format!("https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{}", self.file);
        download(&url, &self.path(), self.sha256, progress)
    }
}

const VAD_FILE: &str = "ggml-silero-v5.1.2.bin";

/// The Silero model whisper.cpp uses to skip silence; downloaded on first use (under 1 MB).
pub fn vad_model() -> Result<PathBuf> {
    let path = data_dir().join("models").join(VAD_FILE);
    if !path.is_file() {
        let url = format!("https://huggingface.co/ggml-org/whisper-vad/resolve/main/{VAD_FILE}");
        download(&url, &path, Some("29940d98d42b91fbd05ce489f3ecf7c72f0a42f027e4875919a28fb4c04ea2cf"), |_| {})?;
    }
    Ok(path)
}

/// Silence put between the speech pieces handed to Whisper, so words of two pieces stay apart.
const PIECE_GAP_SECONDS: f32 = 0.2;

/// Where the speech pieces handed to Whisper lie in the original audio. whisper.cpp maps its
/// own VAD back to the original times only in `whisper_full`, which whisper-rs' state-based
/// `full` does not call, so the app cuts out the speech and maps the times itself.
#[derive(Clone, Debug, Default)]
struct SpeechMap {
    /// Start in the shortened audio, start in the original, length; all in seconds.
    pieces: Vec<(f32, f32, f32)>,
}

impl SpeechMap {
    fn to_original(&self, t: f32) -> f32 {
        let i = self.pieces.partition_point(|p| p.0 <= t).saturating_sub(1);
        match self.pieces.get(i) {
            Some(&(at, original, length)) => original + (t - at).clamp(0.0, length),
            None => t,
        }
    }
}

/// The speech of `audio` with the pauses cut out, and where each piece came from.
fn cut_silence(audio: &[f32], vad_model: &Path) -> Result<(Vec<f32>, SpeechMap)> {
    let gap = vec![0.0f32; (PIECE_GAP_SECONDS * 16_000.0) as usize];
    let mut speech = Vec::new();
    let mut map = SpeechMap::default();
    for (start, end) in speech_pieces(audio, vad_model)? {
        let from = ((start * 16_000.0) as usize).min(audio.len());
        let to = ((end * 16_000.0) as usize).min(audio.len());
        if to <= from {
            continue;
        }
        if !speech.is_empty() {
            speech.extend_from_slice(&gap);
        }
        let at = speech.len() as f32 / 16_000.0;
        map.pieces.push((at, from as f32 / 16_000.0, (to - from) as f32 / 16_000.0));
        speech.extend_from_slice(&audio[from..to]);
    }
    Ok((speech, map))
}

/// The stretches of speech in `audio`, start and end in seconds, found by Silero VAD.
pub fn speech_pieces(audio: &[f32], vad_model: &Path) -> Result<Vec<(f32, f32)>> {
    let mut ctx_params = whisper_rs::WhisperVadContextParams::new();
    ctx_params.set_n_threads(4);
    ctx_params.set_use_gpu(false);
    let mut ctx = whisper_rs::WhisperVadContext::new(
        vad_model.to_str().context(tr!("Pfad ist kein UTF-8", "Path is not UTF-8"))?,
        ctx_params,
    )
    .context(tr!("VAD-Modell konnte nicht geladen werden", "Could not load the VAD model"))?;
    let mut params = whisper_rs::WhisperVadParams::new();
    // Pauses within a sentence stay; only longer silence is cut.
    params.set_min_silence_duration(500);
    params.set_speech_pad(200);
    let segments = ctx.segments_from_samples(params, audio).context(tr!("VAD fehlgeschlagen", "VAD failed"))?;
    Ok(segments.map(|s| (s.start / 100.0, s.end / 100.0)).collect())
}

/// How to decode speech.
#[derive(Clone, Debug, Default)]
pub struct Decode {
    /// ISO code such as "de", or `None` to detect the language.
    pub language: Option<&'static str>,
    /// Names and terms that occur, given to Whisper as context; empty for none.
    pub vocabulary: String,
    /// Skip silence before decoding; avoids text made up in pauses.
    pub skip_silence: bool,
    /// Write English whatever the language spoken.
    pub translate: bool,
}

/// Decodes any audio or video file to 16 kHz mono f32 with ffmpeg.
pub fn load_audio(path: &Path) -> Result<Vec<f32>> {
    decode(path, &["-ac", "1"])
}

/// One channel of a stereo file (0 left, 1 right) at 16 kHz.
pub fn load_channel(path: &Path, channel: u8) -> Result<Vec<f32>> {
    decode(path, &["-af", &format!("pan=mono|c0=c{channel}")])
}

fn decode(path: &Path, mono: &[&str]) -> Result<Vec<f32>> {
    let output = crate::platform::command(crate::platform::ffmpeg())
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(mono)
        .args(["-f", "f32le", "-ar", "16000", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context(tr!("ffmpeg konnte nicht gestartet werden (installiert?)", "Could not start ffmpeg (is it installed?)"))?;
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
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Word {
    pub start: f32,
    pub end: f32,
    pub text: String,
    /// The lowest probability Whisper gave any of the word's tokens.
    pub probability: f32,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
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
    /// When the loaded model last finished a transcription.
    used: Arc<Mutex<Option<std::time::Instant>>>,
}

pub struct Callbacks {
    pub loading_model: Box<dyn FnMut() + Send>,
    /// Percent done, 0 to 100.
    pub progress: Box<dyn FnMut(i32) + Send>,
    /// Each segment as soon as it is recognized; the final result may still differ.
    pub segment: Box<dyn FnMut(Segment) + Send>,
}

impl Engine {
    /// Frees the Whisper model's memory, on the graphics card too, when it has not been used for
    /// `idle`; it is loaded again by the next transcription. Returns whether it did.
    pub fn unload_if_idle(&self, idle: std::time::Duration) -> bool {
        // A transcription in progress holds the lock.
        let Ok(mut loaded) = self.loaded.try_lock() else { return false };
        let unused = self.used.lock().unwrap().is_none_or(|t| t.elapsed() >= idle);
        if loaded.is_some() && unused {
            *loaded = None;
            return true;
        }
        false
    }

    pub fn transcribe(
        &self,
        audio: &[f32],
        model: Model,
        decode: &Decode,
        cancel: &Arc<AtomicBool>,
        mut callbacks: Callbacks,
    ) -> Result<Vec<Segment>> {
        if model.is_parakeet() {
            let progress = callbacks.progress;
            let segment = callbacks.segment;
            return crate::parakeet::transcribe(&model.path(), audio, cancel, progress, segment);
        }
        let mut loaded = self.loaded.lock().unwrap();
        if loaded.as_ref().is_none_or(|(m, _)| *m != model) {
            (callbacks.loading_model)();
            *loaded = None;
            let path = model.path();
            let mut params = WhisperContextParameters::default();
            params.gpu_device(gpu_device());
            let ctx = WhisperContext::new_with_params(
                path.to_str().context(tr!("Modellpfad ist kein UTF-8", "Model path is not UTF-8"))?,
                params,
            )
            .context(tr!("Modell konnte nicht geladen werden", "Could not load the model"))?;
            *loaded = Some((model, ctx));
        }
        let ctx = &loaded.as_ref().unwrap().1;
        let mut state = ctx.create_state().context("Whisper-State")?;

        // Greedy decoding: beam search is several times slower on the CPU and did not finish two
        // minutes of audio in ten minutes on Vulkan (whisper-rs 0.16).
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 5 });
        params.set_language(Some(decode.language.unwrap_or("auto")));
        params.set_translate(decode.translate);
        let vocabulary = decode.vocabulary.trim();
        if !vocabulary.is_empty() {
            // Whisper continues the style of its prompt, so a sentence suits better than a list.
            params.set_initial_prompt(&format!("Im Gespräch kommen vor: {vocabulary}."));
        }
        let (shortened, map) = if decode.skip_silence {
            let (speech, map) = cut_silence(audio, &vad_model()?)?;
            (Some(speech), map)
        } else {
            (None, SpeechMap::default())
        };
        let input = shortened.as_deref().unwrap_or(audio);
        if input.is_empty() {
            return Ok(Vec::new());
        }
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
        let live_map = map.clone();
        params.set_segment_callback_safe(move |s: whisper_rs::SegmentCallbackData| {
            let text = s.text.trim();
            if !text.is_empty() {
                on_segment(Segment {
                    start: live_map.to_original(s.start_timestamp as f32 / 100.0),
                    end: live_map.to_original(s.end_timestamp as f32 / 100.0),
                    text: text.to_string(),
                    ..Segment::default()
                });
            }
        });

        // whisper-rs 0.16's `set_abort_callback_safe` casts its boxed closure to the wrong type
        // and aborts at once, so the flag is handed to the raw callback instead. Reported as
        // https://codeberg.org/tazz4843/whisper-rs/issues/277, fixed by pull request 278.
        unsafe extern "C" fn should_abort(flag: *mut std::ffi::c_void) -> bool {
            unsafe { (*(flag as *const AtomicBool)).load(Ordering::Relaxed) }
        }
        // SAFETY: `cancel` outlives `state.full`, which is the only caller of the callback.
        unsafe {
            params.set_abort_callback(Some(should_abort));
            params.set_abort_callback_user_data(Arc::as_ptr(cancel) as *mut std::ffi::c_void);
        }

        let result = state.full(params, input);
        *self.used.lock().unwrap() = Some(std::time::Instant::now());
        if cancel.load(Ordering::Relaxed) {
            bail!("{}", tr!("Abgebrochen", "Cancelled"));
        }
        result.context(tr!("Transkription fehlgeschlagen", "Transcription failed"))?;
        let eot = ctx.token_eot();
        Ok(state
            .as_iter()
            .map(|s| Segment {
                start: map.to_original(s.start_timestamp() as f32 / 100.0),
                end: map.to_original(s.end_timestamp() as f32 / 100.0),
                text: s.to_str_lossy().map(|t| t.trim().to_string()).unwrap_or_default(),
                words: words(&s, eot)
                    .into_iter()
                    .map(|w| Word { start: map.to_original(w.start), end: map.to_original(w.end), ..w })
                    .collect(),
                ..Segment::default()
            })
            .filter(|s| !s.text.is_empty())
            .collect())
    }
}

/// The words of a segment from its tokens. A token starting with a space starts a word; the
/// bytes of a word are joined before decoding, as a token may hold half of a character.
fn words(segment: &whisper_rs::WhisperSegment<'_>, eot: i32) -> Vec<Word> {
    let mut words: Vec<(f32, f32, Vec<u8>, f32)> = Vec::new();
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
                word.3 = word.3.min(data.p);
            }
            _ => words.push((start, end, bytes.to_vec(), data.p)),
        }
    }
    words
        .into_iter()
        .map(|(start, end, bytes, probability)| Word {
            start,
            end,
            text: String::from_utf8_lossy(&bytes).trim().to_string(),
            probability,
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

    #[test]
    fn maps_times_back_to_the_original() {
        // Speech at 10-12 s and 20-23 s, joined with a 0.2 s gap.
        let map = SpeechMap { pieces: vec![(0.0, 10.0, 2.0), (2.2, 20.0, 3.0)] };
        assert_eq!(map.to_original(1.0), 11.0);
        assert_eq!(map.to_original(2.1), 12.0);
        assert_eq!(map.to_original(2.7), 20.5);
        assert_eq!(SpeechMap::default().to_original(4.0), 4.0);
    }

    /// Times `TRANSCRIBER_MODEL` (a file name) on `TRANSCRIBER_SAMPLE`; run with `--ignored`.
    #[test]
    #[ignore]
    fn speed() {
        let sample = std::env::var("TRANSCRIBER_SAMPLE").expect("TRANSCRIBER_SAMPLE");
        let file = std::env::var("TRANSCRIBER_MODEL").unwrap_or("ggml-tiny.bin".into());
        let model = *MODELS.iter().find(|m| m.file == file).expect("unknown model");
        if !model.is_downloaded() {
            model.download(|_| {}).unwrap();
        }
        let audio = load_audio(Path::new(&sample)).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let callbacks = Callbacks {
            loading_model: Box::new(|| {}),
            progress: Box::new(|_| {}),
            segment: Box::new(|_| {}),
        };
        let decode = Decode {
            language: Some("de"),
            skip_silence: std::env::var("TRANSCRIBER_VAD").is_ok(),
            ..Decode::default()
        };
        let started = std::time::Instant::now();
        let segments = Engine::default().transcribe(&audio, model, &decode, &cancel, callbacks).unwrap();
        let seconds = audio.len() as f32 / 16_000.0;
        let took = started.elapsed().as_secs_f32();
        println!("{file}: {seconds:.0} s audio in {took:.1} s ({:.1}x realtime), {} segments", seconds / took, segments.len());
        for s in segments.iter().step_by(segments.len().max(5) / 5) {
            println!("  {:7.2} {:7.2} {}", s.start, s.end, s.text.chars().take(30).collect::<String>());
        }
    }
}
