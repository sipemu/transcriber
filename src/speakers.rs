//! Speaker assignment per sentence: an embedding for every recognized segment, compared with
//! the speakers' mean embeddings, gives each segment a probability per speaker.
//!
//! The clustering of sherpa-onnx splits real recordings into far too many speakers (19 for a
//! meeting of five), so small and similar clusters are merged before the segments are assigned.

use std::ffi::CString;

use anyhow::{Context, Result, bail};
use sherpa_rs::sherpa_rs_sys as sys;

use crate::transcribe::Segment;
use crate::tr;

/// Segments shorter than this carry too little voice for a reliable embedding.
const MIN_EMBEDDING_SECONDS: f32 = 1.0;
/// Clusters whose mean embeddings are at least this similar (cosine) are one speaker, and a
/// cluster with less speech than `MIN_SPEAKER_SHARE` of the total is folded into the others.
/// Chosen on seven meetings of known speaker count (one German with five people, six English
/// AMI meetings with four, single room microphone): this pair found the right count in four
/// and was one off in the other three; 0.72 with 1 % was right in one. Checked on six German
/// conversations of two to six speakers built from VoxPopuli (`eval/voxpopuli_meetings.py`):
/// right in five, one off with six speakers; no other setting did better on all thirteen. In
/// the benchmark's sentences, halves of one speaker were 0.93 to 0.99 alike and different
/// speakers at most 0.66, so 0.70 lies in the gap, near its lower end.
pub const MERGE_SIMILARITY: f32 = 0.70;
const MIN_SPEAKER_SHARE: f32 = 0.02;
/// How sharply the similarities to the speakers decide a sentence's probabilities: the slope
/// of a logistic regression "same speaker ~ similarity + similarity × ln(seconds)" fitted with
/// credentia on the benchmark's sentences (2 453 pairs from 605 sentences, December 2026):
/// 27.34 (q05–q95 24.44–30.23) and −3.93 (−4.80 to −3.07) per ln second. Longer sentences need
/// more similarity; the intercept cancels in the softmax over speakers.
const SLOPE: f32 = 27.34;
const SLOPE_PER_LN_SECOND: f32 = -3.93;
/// Assignments less probable than this are marked as uncertain.
pub const UNCERTAIN_BELOW: f32 = 0.8;

/// Computes one normalized embedding per segment, `None` for segments that are too short.
pub fn embed_segments(
    audio: &[f32],
    segments: &[Segment],
    model: &std::path::Path,
    mut progress: impl FnMut(f32),
) -> Result<Vec<Option<Vec<f32>>>> {
    let model = CString::new(model.to_str().context(tr!("Pfad ist kein UTF-8", "Path is not UTF-8"))?)?;
    let provider = CString::new(crate::diarize::provider()).unwrap();
    let config = sys::SherpaOnnxSpeakerEmbeddingExtractorConfig {
        model: model.as_ptr(),
        num_threads: 4,
        debug: 0,
        provider: provider.as_ptr(),
    };
    let mut embeddings = Vec::with_capacity(segments.len());
    // SAFETY: every stream and embedding is freed right after use, the extractor at the end.
    unsafe {
        let extractor = sys::SherpaOnnxCreateSpeakerEmbeddingExtractor(&config);
        if extractor.is_null() {
            bail!("{}", tr!("Sprechermerkmale: Modell konnte nicht geladen werden", "Voice features: could not load the model"));
        }
        let dim = sys::SherpaOnnxSpeakerEmbeddingExtractorDim(extractor) as usize;
        for (i, s) in segments.iter().enumerate() {
            let from = ((s.start * 16_000.0) as usize).min(audio.len());
            let to = ((s.end * 16_000.0) as usize).min(audio.len());
            if s.end - s.start < MIN_EMBEDDING_SECONDS || to <= from {
                embeddings.push(None);
                continue;
            }
            let stream = sys::SherpaOnnxSpeakerEmbeddingExtractorCreateStream(extractor);
            sys::SherpaOnnxOnlineStreamAcceptWaveform(
                stream,
                16_000,
                audio[from..to].as_ptr(),
                (to - from) as i32,
            );
            sys::SherpaOnnxOnlineStreamInputFinished(stream);
            let mut embedding = None;
            if sys::SherpaOnnxSpeakerEmbeddingExtractorIsReady(extractor, stream) != 0 {
                let v = sys::SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(extractor, stream);
                if !v.is_null() {
                    embedding = Some(normalized(std::slice::from_raw_parts(v, dim).to_vec()));
                    sys::SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding(v);
                }
            }
            sys::SherpaOnnxDestroyOnlineStream(stream);
            embeddings.push(embedding);
            if i % 10 == 0 {
                progress(i as f32 / segments.len() as f32);
            }
        }
        sys::SherpaOnnxDestroySpeakerEmbeddingExtractor(extractor);
    }
    progress(1.0);
    Ok(embeddings)
}

fn normalized(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

/// The normalized mean of the embeddings there are, or `None` without any.
pub fn mean_embedding(embeddings: &[Option<Vec<f32>>]) -> Option<Vec<f32>> {
    let mut sum: Option<Vec<f32>> = None;
    for e in embeddings.iter().flatten() {
        let s = sum.get_or_insert_with(|| vec![0.0; e.len()]);
        s.iter_mut().zip(e).for_each(|(a, b)| *a += b);
    }
    sum.map(normalized)
}

/// Where a sentence was heard, in a recording with the microphone and the computer's sound
/// side by side.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Side {
    /// Only on the microphone: the user.
    Own,
    /// From the computer: the other side of the call.
    Other,
    Unclear,
}

fn rms(audio: &[f32], start: f32, end: f32) -> f32 {
    let (a, b) = ((start * 16_000.0) as usize, (end * 16_000.0) as usize);
    let part = &audio[a.min(audio.len())..b.min(audio.len())];
    (part.iter().map(|s| s * s).sum::<f32>() / part.len().max(1) as f32).sqrt()
}

fn median(mut values: Vec<f32>) -> f32 {
    values.sort_by(f32::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

/// Each sentence's side, from its loudness on each channel relative to that channel's typical
/// speech. The computer's channel carries no echo of the room, so near silence there means the
/// sentence was spoken here.
fn sides(segments: &[Segment], microphone: &[f32], system: &[f32]) -> Vec<Side> {
    let mic: Vec<f32> = segments.iter().map(|s| rms(microphone, s.start, s.end)).collect();
    let sys: Vec<f32> = segments.iter().map(|s| rms(system, s.start, s.end)).collect();
    // Typical speech on each channel: the median of the louder half.
    let typical = |v: &[f32]| {
        let loud = median(v.to_vec());
        median(v.iter().copied().filter(|&x| x >= loud).collect())
    };
    let (mic_typical, sys_typical) = (typical(&mic), typical(&sys));
    mic.iter()
        .zip(&sys)
        .map(|(&m, &s)| {
            let (m, s) = (m / mic_typical.max(1e-6), s / sys_typical.max(1e-6));
            if s < 0.15 && m > 0.3 {
                Side::Own
            } else if s > 0.4 {
                Side::Other
            } else {
                Side::Unclear
            }
        })
        .collect()
}

/// Finds the user among the speakers of a recording with the microphone and the computer's sound
/// side by side: the speaker with most of the sentences heard only on the microphone. Those
/// sentences go to that speaker, and sentences that clearly came from the computer leave it for
/// their next most likely speaker. Returns the user's speaker, if the recording tells.
pub fn own_voice(segments: &mut [Segment], microphone: &[f32], system: &[f32], speakers: usize) -> Option<usize> {
    if speakers == 0 {
        return None;
    }
    let sides = sides(segments, microphone, system);
    let mut own_time = vec![0.0f32; speakers];
    let mut time = vec![0.0f32; speakers];
    for (s, side) in segments.iter().zip(&sides) {
        if let Some(sp) = s.speaker.filter(|&sp| sp < speakers) {
            time[sp] += s.end - s.start;
            if *side == Side::Own {
                own_time[sp] += s.end - s.start;
            }
        }
    }
    let (own, best) = own_time.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1))?;
    // Ten seconds of speech only on the microphone, mostly from one speaker.
    if best < 10.0 || best < 0.6 * own_time.iter().sum::<f32>() {
        return None;
    }
    for (s, side) in segments.iter_mut().zip(&sides) {
        match side {
            Side::Own if s.speaker != Some(own) => {
                s.speaker = Some(own);
                s.probabilities.clear();
            }
            Side::Other if s.speaker == Some(own) && speakers > 1 => {
                let next = s
                    .probabilities
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != own)
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap_or(if own == 0 { 1 } else { 0 });
                s.speaker = Some(next);
                s.probabilities.clear();
            }
            _ => {}
        }
    }
    Some(own)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Mean embedding per speaker, weighted by segment length; `None` for a speaker without any.
pub fn centroids(
    segments: &[Segment],
    embeddings: &[Option<Vec<f32>>],
    speakers: usize,
) -> Vec<Option<Vec<f32>>> {
    let mut sums: Vec<Option<Vec<f32>>> = vec![None; speakers];
    for (s, e) in segments.iter().zip(embeddings) {
        let (Some(sp), Some(e)) = (s.speaker, e) else { continue };
        let Some(sum) = sums.get_mut(sp) else { continue };
        let sum = sum.get_or_insert_with(|| vec![0.0; e.len()]);
        let weight = s.end - s.start;
        sum.iter_mut().zip(e).for_each(|(a, b)| *a += b * weight);
    }
    sums.into_iter().map(|s| s.map(normalized)).collect()
}

/// Similarity of `embedding` to each speaker; speakers without a centroid score -1.
fn similarities(embedding: &[f32], centroids: &[Option<Vec<f32>>]) -> Vec<f32> {
    centroids.iter().map(|c| c.as_deref().map_or(-1.0, |c| dot(embedding, c))).collect()
}

/// A sentence's probability per speaker from its similarities, for a sentence `seconds` long.
fn softmax(similarities: &[f32], seconds: f32) -> Vec<f32> {
    let slope = (SLOPE + SLOPE_PER_LN_SECOND * seconds.max(0.5).ln()).max(1.0);
    let max = similarities.iter().copied().fold(f32::MIN, f32::max);
    let exp: Vec<f32> = similarities.iter().map(|s| ((s - max) * slope).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.iter().map(|e| e / sum).collect()
}

/// Folds clusters with little speech into the others and merges similar ones, then gives each
/// segment the most similar speaker and its probabilities. With `fixed`, the number of speakers
/// was chosen by the user and is kept. Returns the number of speakers.
pub fn refine(segments: &mut [Segment], embeddings: &[Option<Vec<f32>>], fixed: bool) -> usize {
    // For tuning another embedding model in the benchmark.
    let merge = std::env::var("TRANSCRIBER_MERGE").ok().and_then(|m| m.parse().ok()).unwrap_or(MERGE_SIMILARITY);
    refine_with(segments, embeddings, fixed, merge, MIN_SPEAKER_SHARE)
}

fn refine_with(
    segments: &mut [Segment],
    embeddings: &[Option<Vec<f32>>],
    fixed: bool,
    merge_similarity: f32,
    min_share: f32,
) -> usize {
    let mut speakers = segments.iter().filter_map(|s| s.speaker).max().map_or(0, |m| m + 1);
    if speakers == 0 {
        return 0;
    }
    if !fixed {
        // Small clusters first: their mean embedding is the least reliable.
        let total: f32 = segments.iter().map(|s| s.end - s.start).sum();
        let mut speech = vec![0.0f32; speakers];
        for s in segments.iter() {
            if let Some(sp) = s.speaker {
                speech[sp] += s.end - s.start;
            }
        }
        let keep: Vec<bool> = speech.iter().map(|&t| t >= total * min_share).collect();
        if keep.iter().any(|&k| k) {
            for s in segments.iter_mut() {
                if s.speaker.is_some_and(|sp| !keep[sp]) {
                    s.speaker = None;
                }
            }
        }
        // Then merge the most similar pair until no pair is similar enough.
        loop {
            let c = centroids(segments, embeddings, speakers);
            let mut best: Option<(usize, usize, f32)> = None;
            for a in 0..speakers {
                for b in a + 1..speakers {
                    if let (Some(ca), Some(cb)) = (&c[a], &c[b]) {
                        let sim = dot(ca, cb);
                        if sim >= merge_similarity && best.is_none_or(|(_, _, s)| sim > s) {
                            best = Some((a, b, sim));
                        }
                    }
                }
            }
            let Some((a, b, _)) = best else { break };
            for s in segments.iter_mut() {
                if s.speaker == Some(b) {
                    s.speaker = Some(a);
                }
            }
        }
    }
    assign(segments, embeddings, speakers);
    speakers = renumber(segments);
    score(segments, embeddings, speakers);
    speakers
}

/// Merges the most similar pair of speakers until at most `count` are left, for a count the user
/// chose when the speakers were found piece by piece. Returns how many are left.
pub fn merge_to(segments: &mut [Segment], embeddings: &[Option<Vec<f32>>], count: usize) -> usize {
    let mut speakers = renumber(segments);
    while speakers > count.max(1) {
        let c = centroids(segments, embeddings, speakers);
        let mut best: Option<(usize, usize, f32)> = None;
        for a in 0..speakers {
            for b in a + 1..speakers {
                // A speaker without a voice of their own goes first.
                let sim = match (&c[a], &c[b]) {
                    (Some(ca), Some(cb)) => dot(ca, cb),
                    _ => f32::INFINITY,
                };
                if best.is_none_or(|(_, _, s)| sim > s) {
                    best = Some((a, b, sim));
                }
            }
        }
        let Some((a, b, _)) = best else { break };
        for s in segments.iter_mut() {
            if s.speaker == Some(b) {
                s.speaker = Some(a);
            }
        }
        speakers = renumber(segments);
    }
    speakers
}

/// Gives each segment with an embedding its most similar speaker; the others take the speaker
/// of the nearest segment that has one.
fn assign(segments: &mut [Segment], embeddings: &[Option<Vec<f32>>], speakers: usize) {
    let c = centroids(segments, embeddings, speakers);
    for (s, e) in segments.iter_mut().zip(embeddings) {
        if let Some(e) = e {
            let sims = similarities(e, &c);
            s.speaker = sims.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i);
        }
    }
    let known: Vec<(usize, usize)> =
        segments.iter().enumerate().filter_map(|(i, s)| s.speaker.map(|sp| (i, sp))).collect();
    for i in 0..segments.len() {
        if segments[i].speaker.is_none() {
            segments[i].speaker = known.iter().min_by_key(|(j, _)| j.abs_diff(i)).map(|(_, sp)| *sp);
        }
    }
}

/// Numbers the speakers from 0 in the order they first speak, dropping unused numbers.
/// Returns how many there are.
pub fn renumber(segments: &mut [Segment]) -> usize {
    let mut order: Vec<usize> = Vec::new();
    for s in segments.iter_mut() {
        if let Some(sp) = s.speaker {
            let index = order.iter().position(|&o| o == sp).unwrap_or_else(|| {
                order.push(sp);
                order.len() - 1
            });
            s.speaker = Some(index);
        }
    }
    order.len()
}

/// Stores each segment's probability per speaker; segments without an embedding get none.
pub fn score(segments: &mut [Segment], embeddings: &[Option<Vec<f32>>], speakers: usize) {
    let c = centroids(segments, embeddings, speakers);
    for (s, e) in segments.iter_mut().zip(embeddings) {
        s.probabilities = match e {
            Some(e) if speakers > 1 => softmax(&similarities(e, &c), s.end - s.start),
            _ => Vec::new(),
        };
    }
}

/// Moves every segment of `from` to `into`; the speakers after `from` move down by one, so a
/// list of names stays in step by removing the name at `from`. Returns the number of speakers.
pub fn merge(
    segments: &mut [Segment],
    embeddings: &[Option<Vec<f32>>],
    from: usize,
    into: usize,
    speakers: usize,
) -> usize {
    let moved = |sp: usize| {
        let sp = if sp == from { into } else { sp };
        if sp > from { sp - 1 } else { sp }
    };
    for s in segments.iter_mut() {
        s.speaker = s.speaker.map(moved);
        s.overlap = s.overlap.map(moved).filter(|&o| Some(o) != s.speaker);
    }
    let speakers = speakers - 1;
    score(segments, embeddings, speakers);
    speakers
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Five-second sentences: `own` ones loud on the microphone only, the others loud on the
    /// computer's channel and faintly on the microphone (the speakers' echo).
    fn call(pattern: &[(bool, usize)]) -> (Vec<Segment>, Vec<f32>, Vec<f32>) {
        let (mut mic, mut sys, mut segments) = (Vec::new(), Vec::new(), Vec::new());
        for (i, &(own, speaker)) in pattern.iter().enumerate() {
            let n = 5 * 16_000;
            let wave = |a: f32| (0..n).map(move |k| a * (k as f32 * 0.05).sin());
            if own {
                mic.extend(wave(0.3));
                sys.extend(wave(0.0));
            } else {
                mic.extend(wave(0.05));
                sys.extend(wave(0.3));
            }
            let probabilities = vec![0.5, 0.5];
            segments.push(Segment { start: i as f32 * 5.0, end: i as f32 * 5.0 + 5.0, speaker: Some(speaker), probabilities, ..Segment::default() });
        }
        (segments, mic, sys)
    }

    #[test]
    fn finds_the_user_by_the_microphone() {
        // The user is speaker 1, but one of their sentences went to speaker 0 and one of the
        // other side's to speaker 1.
        let (mut segments, mic, sys) = call(&[(true, 1), (false, 0), (true, 1), (true, 0), (false, 1), (true, 1)]);
        assert_eq!(own_voice(&mut segments, &mic, &sys, 2), Some(1));
        let speakers: Vec<_> = segments.iter().map(|s| s.speaker.unwrap()).collect();
        assert_eq!(speakers, [1, 0, 1, 1, 0, 1]);
    }

    #[test]
    fn does_not_guess_without_the_microphone_alone() {
        // Everything came through the computer: nobody is the user.
        let (mut segments, mic, sys) = call(&[(false, 0), (false, 1), (false, 0)]);
        assert_eq!(own_voice(&mut segments, &mic, &sys, 2), None);
    }
    use std::io::Write as _;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    /// German unless `TRANSCRIBER_LANG` names another language.
    fn de() -> crate::transcribe::Decode {
        let language = match std::env::var("TRANSCRIBER_LANG").as_deref() {
            Ok("en") => "en",
            _ => "de",
        };
        crate::transcribe::Decode { language: Some(language), skip_silence: true, ..Default::default() }
    }

    /// Reads a cache written by `tune_on_recording`.
    fn read_cache(path: &str) -> (Vec<Segment>, Vec<Option<Vec<f32>>>) {
        let mut segments = Vec::new();
        let mut embeddings = Vec::new();
        for line in std::fs::read_to_string(path).unwrap().lines() {
            let f: Vec<&str> = line.splitn(4, ' ').collect();
            let speaker: i64 = f[2].parse().unwrap();
            segments.push(Segment {
                start: f[0].parse().unwrap(),
                end: f[1].parse().unwrap(),
                speaker: (speaker >= 0).then_some(speaker as usize),
                ..Segment::default()
            });
            embeddings.push(
                (!f[3].is_empty()).then(|| f[3].split(',').map(|x| x.parse().unwrap()).collect::<Vec<f32>>()),
            );
        }
        (segments, embeddings)
    }

    /// Counts the speakers each setting finds in several cached recordings of known speaker
    /// count, given as `TRANSCRIBER_EVAL=cache:count,cache:count`; run with `--ignored`.
    #[test]
    #[ignore]
    fn compare_settings() {
        let cases: Vec<(String, usize)> = std::env::var("TRANSCRIBER_EVAL")
            .unwrap()
            .split(',')
            .map(|c| {
                let (path, n) = c.rsplit_once(':').unwrap();
                (path.to_string(), n.parse().unwrap())
            })
            .collect();
        let data: Vec<_> = cases.iter().map(|(p, n)| (read_cache(p), *n)).collect();
        for share in [0.01, 0.015, 0.02, 0.025, 0.03] {
            for merge in [0.62, 0.65, 0.68, 0.7, 0.72, 0.75] {
                let mut found = Vec::new();
                let mut exact = 0;
                let mut error = 0;
                for ((segments, embeddings), truth) in &data {
                    let mut s = segments.clone();
                    let n = refine_with(&mut s, embeddings, false, merge, share);
                    exact += (n == *truth) as usize;
                    error += n.abs_diff(*truth);
                    found.push(n.to_string());
                }
                println!("share {share:.3} merge {merge:.2}: exact {exact}/{} off {error}  [{}]", data.len(), found.join(" "));
            }
        }
    }

    /// Runs the whole speaker search on `TRANSCRIBER_SAMPLE` once, caches the result in
    /// `TRANSCRIBER_CACHE` and prints how many speakers each setting leaves; run with
    /// `--ignored`.
    #[test]
    #[ignore]
    fn tune_on_recording() {
        let cache = std::env::var("TRANSCRIBER_CACHE").unwrap();
        if !std::path::Path::new(&cache).exists() {
            let sample = std::env::var("TRANSCRIBER_SAMPLE").unwrap();
            let audio = crate::transcribe::load_audio(std::path::Path::new(&sample)).unwrap();
            let model = crate::transcribe::MODELS[0];
            let callbacks = crate::transcribe::Callbacks {
                loading_model: Box::new(|| {}),
                progress: Box::new(|_| {}),
                segment: Box::new(|_| {}),
            };
            let cancel = Arc::new(AtomicBool::new(false));
            let engine = crate::transcribe::Engine::default();
            let mut segments = engine.transcribe(&audio, model, &de(), &cancel, callbacks).unwrap();
            crate::diarize::ensure_models(|_| {}).unwrap();
            let turns = crate::diarize::diarize(&audio, None, |_| {}).unwrap();
            for s in &mut segments {
                s.speaker = crate::diarize::speaker_at(&turns, s.start, s.end);
            }
            let embeddings =
                embed_segments(&audio, &segments, &crate::diarize::embedding_model(), |_| {}).unwrap();
            let mut out = std::io::BufWriter::new(std::fs::File::create(&cache).unwrap());
            for (s, e) in segments.iter().zip(&embeddings) {
                let e = e.as_ref().map(|e| e.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
                writeln!(out, "{} {} {} {}", s.start, s.end, s.speaker.map_or(-1, |x| x as i64), e.unwrap_or_default()).unwrap();
            }
        }
        let mut segments = Vec::new();
        let mut embeddings = Vec::new();
        for line in std::fs::read_to_string(&cache).unwrap().lines() {
            let f: Vec<&str> = line.splitn(4, ' ').collect();
            let speaker: i64 = f[2].parse().unwrap();
            segments.push(Segment {
                start: f[0].parse().unwrap(),
                end: f[1].parse().unwrap(),
                speaker: (speaker >= 0).then_some(speaker as usize),
                ..Segment::default()
            });
            embeddings.push((!f[3].is_empty()).then(|| f[3].split(',').map(|x| x.parse().unwrap()).collect::<Vec<f32>>()));
        }
        let raw = segments.iter().filter_map(|s| s.speaker).max().map_or(0, |m| m + 1);
        if std::env::var("VOICES").is_ok() {
            // Simulated learning: the first 30 s of each speaker against the rest.
            let mut s = segments.clone();
            let n = refine(&mut s, &embeddings, false);
            let mut learn = s.clone();
            let mut rest = s.clone();
            let mut taken = vec![0.0f32; n];
            for (i, x) in s.iter().enumerate() {
                let sp = x.speaker.unwrap();
                if embeddings[i].is_some() && taken[sp] < 30.0 {
                    taken[sp] += x.end - x.start;
                    rest[i].speaker = None;
                } else {
                    learn[i].speaker = None;
                }
            }
            let a = centroids(&learn, &embeddings, n);
            let b = centroids(&rest, &embeddings, n);
            for i in 0..n {
                let row: Vec<String> = (0..n)
                    .map(|j| format!("{:5.2}", dot(a[i].as_ref().unwrap(), b[j].as_ref().unwrap())))
                    .collect();
                println!("learned {i} vs rest: {}", row.join(" "));
            }
            return;
        }
        println!("{} segments, sherpa found {raw} speakers", segments.len());
        for share in [0.01, 0.02, 0.03] {
            for merge in [0.65, 0.68, 0.7, 0.72, 0.75, 0.8] {
                let mut s = segments.clone();
                let n = refine_with(&mut s, &embeddings, false, merge, share);
                let mut time = vec![0.0f32; n];
                let mut uncertain = 0.0;
                let mut total = 0.0;
                for x in &s {
                    time[x.speaker.unwrap()] += x.end - x.start;
                    total += x.end - x.start;
                    if x.probabilities.get(x.speaker.unwrap()).is_some_and(|&p| p < UNCERTAIN_BELOW) {
                        uncertain += x.end - x.start;
                    }
                }
                let minutes: Vec<String> = time.iter().map(|t| format!("{:.1}", t / 60.0)).collect();
                println!(
                    "share {share:.2} merge {merge:.2}: {n} speakers, minutes [{}], uncertain {:.0} %",
                    minutes.join(" "),
                    uncertain / total * 100.0
                );
            }
        }
    }

    fn segment(start: f32, speaker: usize) -> Segment {
        Segment { start, end: start + 2.0, speaker: Some(speaker), ..Segment::default() }
    }

    #[test]
    fn merges_similar_clusters_and_scores_segments() {
        // Speakers 0 and 2 have nearly the same voice; 1 is different.
        let mut segments = vec![segment(0.0, 0), segment(2.0, 1), segment(4.0, 2), segment(6.0, 1)];
        let embeddings = vec![
            Some(normalized(vec![1.0, 0.0, 0.1])),
            Some(normalized(vec![0.0, 1.0, 0.0])),
            Some(normalized(vec![1.0, 0.0, 0.0])),
            Some(normalized(vec![0.1, 1.0, 0.0])),
        ];
        let speakers = refine(&mut segments, &embeddings, false);
        assert_eq!(speakers, 2);
        let labels: Vec<_> = segments.iter().map(|s| s.speaker.unwrap()).collect();
        assert_eq!(labels, [0, 1, 0, 1]);
        for s in &segments {
            let p = s.probabilities[s.speaker.unwrap()];
            assert!(p > 0.99, "{p}");
        }
    }

    #[test]
    fn fixed_count_keeps_the_speakers() {
        let mut segments = vec![segment(0.0, 0), segment(2.0, 1)];
        let embeddings = vec![Some(vec![1.0, 0.0]), Some(normalized(vec![0.9, 0.1]))];
        assert_eq!(refine(&mut segments, &embeddings, true), 2);
    }

    #[test]
    fn merge_renumbers_and_rescores() {
        let mut segments = vec![segment(0.0, 0), segment(2.0, 1), segment(4.0, 2)];
        let embeddings =
            vec![Some(vec![1.0, 0.0]), Some(vec![0.0, 1.0]), Some(normalized(vec![1.0, 0.2]))];
        assert_eq!(merge(&mut segments, &embeddings, 1, 2, 3), 2);
        let labels: Vec<_> = segments.iter().map(|s| s.speaker.unwrap()).collect();
        assert_eq!(labels, [0, 1, 1]);
        assert_eq!(segments[2].probabilities.len(), 2);
    }
}
