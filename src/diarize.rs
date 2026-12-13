//! Speaker diarization with sherpa-onnx: pyannote segmentation, speaker embeddings, clustering.
//!
//! sherpa-rs' own wrapper fixes both models to one thread, which is far too slow for hour-long
//! recordings, so the C API is called directly.

use std::ffi::{CString, c_void};
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use sherpa_rs::sherpa_rs_sys as sys;

use crate::download::{data_dir, download};
use crate::transcribe::{Segment, Word};
use crate::tr;

/// A piece shorter than this, or with fewer words, stays with its neighbor when a segment is
/// split at a change of speaker: single words are too short to tell voices apart.
const MIN_PIECE_SECONDS: f32 = 1.0;
const MIN_PIECE_WORDS: usize = 3;
/// Two speakers talking at the same time for at least this long within a segment mark it.
pub const MIN_OVERLAP_SECONDS: f32 = 0.5;

const SEGMENTATION_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2";
const EMBEDDING_FILE: &str = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx";

/// A stretch of audio in which one speaker talks; times in seconds.
#[derive(Clone, Copy, Debug)]
pub struct Turn {
    pub start: f32,
    pub end: f32,
    pub speaker: usize,
}

/// Where onnxruntime runs the speaker models: "cuda" when the app runs with sherpa-onnx's GPU
/// libraries (see `gpu.rs`), else "cpu".
pub fn provider() -> &'static str {
    match std::env::var("TRANSCRIBER_SHERPA_PROVIDER").as_deref() {
        Ok("cuda") => "cuda",
        _ => "cpu",
    }
}

fn models_dir() -> PathBuf {
    data_dir().join("sprecher")
}

fn segmentation_model() -> PathBuf {
    models_dir().join("sherpa-onnx-pyannote-segmentation-3-0").join("model.onnx")
}

pub fn embedding_model() -> PathBuf {
    // For trying other models in the benchmark: a file name in the speaker models' folder.
    match std::env::var("TRANSCRIBER_EMBEDDING_MODEL") {
        Ok(file) => models_dir().join(file),
        Err(_) => models_dir().join(EMBEDDING_FILE),
    }
}

/// Downloads the two models (about 35 MB) unless they are present.
pub fn ensure_models(mut progress: impl FnMut(f32)) -> Result<()> {
    if !segmentation_model().is_file() {
        let archive = models_dir().join("segmentation.tar.bz2");
        let sha = "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488";
        download(SEGMENTATION_URL, &archive, Some(sha), |f| progress(f * 0.2))?;
        let unpacked = crate::download::unpack(&archive, &models_dir());
        if unpacked.is_err() || !segmentation_model().is_file() {
            bail!("{}", tr!("Segmentierungsmodell konnte nicht entpackt werden", "Could not unpack the segmentation model"));
        }
        let _ = std::fs::remove_file(archive);
    }
    if !embedding_model().is_file() {
        let url = format!(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/{EMBEDDING_FILE}"
        );
        let sha = "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b";
        download(&url, &embedding_model(), Some(sha), |f| progress(0.2 + f * 0.8))?;
    }
    Ok(())
}

/// Finds who speaks when in 16 kHz mono audio. `speakers` fixes their number; `None` estimates it.
/// Speakers are numbered from 0 in the order they first speak.
pub fn diarize(audio: &[f32], speakers: Option<u32>, progress: impl FnMut(f32)) -> Result<Vec<Turn>> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8) as i32;
    diarize_with(audio, speakers, threads, progress)
}

/// The shortest piece a long recording is cut into for `diarize_in_pieces`.
const MIN_PART_SECONDS: f32 = 180.0;

/// How many pieces `diarize_in_pieces` cuts `seconds` of audio into: one per two cores, each at
/// least `MIN_PART_SECONDS` long.
pub fn pieces_for(seconds: f32) -> usize {
    let workers = std::thread::available_parallelism().map_or(2, |n| n.get()) / 2;
    ((seconds / MIN_PART_SECONDS) as usize).clamp(1, workers.max(1))
}

/// Like `diarize` without a count, on pieces of the recording at once: sherpa-onnx uses hardly
/// more than one core however many threads it gets, and its time grows faster than the audio.
/// Each piece's speakers get numbers of their own; `speakers::refine` and `speakers::merge_to`
/// join those that are the same voice, and reach a count the user chose.
pub fn diarize_in_pieces(audio: &[f32], progress: impl FnMut(f32) + Send) -> Result<Vec<Turn>> {
    let pieces = pieces_for(audio.len() as f32 / 16_000.0);
    if pieces <= 1 {
        return diarize(audio, None, progress);
    }
    let length = audio.len().div_ceil(pieces);
    let done = std::sync::Mutex::new((vec![0.0f32; pieces], progress));
    let results: Vec<Result<Vec<Turn>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = audio
            .chunks(length)
            .enumerate()
            .map(|(i, piece)| {
                let done = &done;
                scope.spawn(move || {
                    diarize_with(piece, None, 2, |f| {
                        let mut guard = done.lock().unwrap();
                        guard.0[i] = f;
                        let mean = guard.0.iter().sum::<f32>() / guard.0.len() as f32;
                        (guard.1)(mean);
                    })
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| bail!("diarization thread"))).collect()
    });
    let mut turns = Vec::new();
    let mut base = 0;
    for (i, result) in results.into_iter().enumerate() {
        let offset = (i * length) as f32 / 16_000.0;
        let piece = result?;
        let count = piece.iter().map(|t| t.speaker + 1).max().unwrap_or(0);
        turns.extend(piece.into_iter().map(|t| Turn { start: t.start + offset, end: t.end + offset, speaker: base + t.speaker }));
        base += count;
    }
    Ok(turns)
}

fn diarize_with(audio: &[f32], speakers: Option<u32>, threads: i32, progress: impl FnMut(f32)) -> Result<Vec<Turn>> {
    let segmentation = path_cstring(segmentation_model())?;
    let embedding = path_cstring(embedding_model())?;
    let provider = CString::new(crate::diarize::provider()).unwrap();

    let config = sys::SherpaOnnxOfflineSpeakerDiarizationConfig {
        segmentation: sys::SherpaOnnxOfflineSpeakerSegmentationModelConfig {
            pyannote: sys::SherpaOnnxOfflineSpeakerSegmentationPyannoteModelConfig {
                model: segmentation.as_ptr(),
            },
            num_threads: threads,
            debug: 0,
            provider: provider.as_ptr(),
        },
        embedding: sys::SherpaOnnxSpeakerEmbeddingExtractorConfig {
            model: embedding.as_ptr(),
            num_threads: threads,
            debug: 0,
            provider: provider.as_ptr(),
        },
        clustering: sys::SherpaOnnxFastClusteringConfig {
            // A positive count fixes the number of speakers; otherwise the threshold decides.
            num_clusters: speakers.map_or(-1, |n| n as i32),
            // Deliberately low: sherpa splits a speaker into several clusters, which
            // `speakers::refine` merges by voice similarity. Higher values merged different
            // people already here (1.05 found 1 of the 4 speakers in sherpa's sample).
            threshold: 0.8,
        },
        min_duration_on: 0.3,
        min_duration_off: 0.5,
    };

    unsafe extern "C" fn on_progress(done: i32, total: i32, arg: *mut c_void) -> i32 {
        let progress = unsafe { &mut *(arg as *mut &mut dyn FnMut(f32)) };
        progress(done as f32 / total.max(1) as f32);
        0
    }

    let mut turns = Vec::new();
    // SAFETY: the config's strings outlive `sd`; the result and its segments are freed below.
    unsafe {
        let sd = sys::SherpaOnnxCreateOfflineSpeakerDiarization(&config);
        if sd.is_null() {
            bail!("{}", tr!("Sprechererkennung konnte nicht initialisiert werden", "Could not start the speaker recognition"));
        }
        let mut progress = progress;
        let mut progress: &mut dyn FnMut(f32) = &mut progress;
        let result = sys::SherpaOnnxOfflineSpeakerDiarizationProcessWithCallback(
            sd,
            audio.as_ptr(),
            audio.len() as i32,
            Some(on_progress),
            &mut progress as *mut &mut dyn FnMut(f32) as *mut c_void,
        );
        if !result.is_null() {
            let n = sys::SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(result);
            let segments = sys::SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(result);
            if !segments.is_null() && n > 0 {
                for s in std::slice::from_raw_parts(segments, n as usize) {
                    turns.push(Turn { start: s.start, end: s.end, speaker: s.speaker as usize });
                }
                sys::SherpaOnnxOfflineSpeakerDiarizationDestroySegment(segments);
            }
            sys::SherpaOnnxOfflineSpeakerDiarizationDestroyResult(result);
        }
        sys::SherpaOnnxDestroyOfflineSpeakerDiarization(sd);
    }

    // Renumber the speakers by their first appearance.
    let mut order: Vec<usize> = Vec::new();
    for turn in &mut turns {
        let index = match order.iter().position(|&s| s == turn.speaker) {
            Some(i) => i,
            None => {
                order.push(turn.speaker);
                order.len() - 1
            }
        };
        turn.speaker = index;
    }
    Ok(turns)
}

fn path_cstring(path: PathBuf) -> Result<CString> {
    Ok(CString::new(path.to_str().context(tr!("Pfad ist kein UTF-8", "Path is not UTF-8"))?)?)
}

/// The speaker who talks longest during `start..end`, or the nearest one if nobody does.
pub fn speaker_at(turns: &[Turn], start: f32, end: f32) -> Option<usize> {
    let mut overlap = [0.0f32; 64];
    for t in turns {
        let o = end.min(t.end) - start.max(t.start);
        if o > 0.0 && t.speaker < overlap.len() {
            overlap[t.speaker] += o;
        }
    }
    let best = overlap.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    if *best.1 > 0.0 {
        return Some(best.0);
    }
    let middle = (start + end) / 2.0;
    turns
        .iter()
        .min_by(|a, b| distance(a, middle).total_cmp(&distance(b, middle)))
        .map(|t| t.speaker)
}

/// Splits each segment where the speaker changes, judged word by word, and labels the pieces
/// with the speaker numbers of `turns`. Returns each segment with the index of the segment it
/// came from unchanged, or `None` for a new piece.
pub fn split_at_turns(segments: Vec<Segment>, turns: &[Turn]) -> Vec<(Segment, Option<usize>)> {
    let mut out = Vec::with_capacity(segments.len());
    for (index, mut segment) in segments.into_iter().enumerate() {
        let mut groups: Vec<(Option<usize>, Vec<Word>)> = Vec::new();
        for word in &segment.words {
            let speaker = speaker_at(turns, word.start, word.end);
            match groups.last_mut() {
                Some((s, words)) if *s == speaker => words.push(word.clone()),
                _ => groups.push((speaker, vec![word.clone()])),
            }
        }
        // Fold pieces that are too short into the piece before them, or after for the first.
        while groups.len() > 1 {
            let small = groups.iter().position(|(_, w)| {
                w.len() < MIN_PIECE_WORDS || w.last().unwrap().end - w[0].start < MIN_PIECE_SECONDS
            });
            let Some(i) = small else { break };
            let (_, words) = groups.remove(i);
            let into = i.saturating_sub(1).min(groups.len() - 1);
            if i == 0 {
                groups[into].1.splice(0..0, words);
            } else {
                groups[into].1.extend(words);
            }
            // Neighbors of the same speaker are one piece again.
            groups.dedup_by(|b, a| {
                if a.0 == b.0 {
                    a.1.append(&mut b.1);
                    true
                } else {
                    false
                }
            });
        }
        if groups.len() <= 1 {
            segment.speaker = speaker_at(turns, segment.start, segment.end);
            out.push((segment, Some(index)));
            continue;
        }
        for (speaker, words) in groups {
            let text = words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
            out.push((
                Segment {
                    start: words[0].start,
                    end: words.last().unwrap().end,
                    text,
                    speaker,
                    words,
                    ..Segment::default()
                },
                None,
            ));
        }
    }
    out
}

/// Marks segments in which another speaker talks at the same time. `raw` holds each segment's
/// speaker number from `turns`, before the speakers were merged into the final ones the
/// segments now carry.
pub fn mark_overlaps(segments: &mut [Segment], raw: &[Option<usize>], turns: &[Turn]) {
    // Which final speaker each of the raw speakers became, by most speech.
    let raw_count = turns.iter().map(|t| t.speaker + 1).max().unwrap_or(0);
    let mut votes: Vec<Vec<f32>> = vec![Vec::new(); raw_count];
    for (s, r) in segments.iter().zip(raw) {
        let (Some(r), Some(f)) = (*r, s.speaker) else { continue };
        let v = &mut votes[r];
        if v.len() <= f {
            v.resize(f + 1, 0.0);
        }
        v[f] += s.end - s.start;
    }
    let final_of: Vec<Option<usize>> = votes
        .iter()
        .map(|v| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i))
        .collect();

    for s in segments.iter_mut() {
        let active: Vec<&Turn> = turns.iter().filter(|t| t.end > s.start && t.start < s.end).collect();
        let mut together: Vec<(usize, f32)> = Vec::new();
        for (i, a) in active.iter().enumerate() {
            for b in &active[i + 1..] {
                if a.speaker == b.speaker {
                    continue;
                }
                let from = a.start.max(b.start).max(s.start);
                let to = a.end.min(b.end).min(s.end);
                if to <= from {
                    continue;
                }
                // The other speaker is the one that is not this segment's.
                for t in [a, b] {
                    if let Some(f) = final_of[t.speaker].filter(|&f| Some(f) != s.speaker) {
                        match together.iter_mut().find(|(o, _)| *o == f) {
                            Some((_, d)) => *d += to - from,
                            None => together.push((f, to - from)),
                        }
                    }
                }
            }
        }
        s.overlap = together
            .into_iter()
            .filter(|&(_, d)| d >= MIN_OVERLAP_SECONDS)
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(f, _)| f);
    }
}

fn distance(turn: &Turn, at: f32) -> f32 {
    if at < turn.start {
        turn.start - at
    } else if at > turn.end {
        at - turn.end
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(times: &[(f32, &str)]) -> Vec<Word> {
        times
            .iter()
            .map(|&(t, w)| Word { start: t, end: t + 0.4, text: w.into(), probability: 1.0 })
            .collect()
    }

    #[test]
    fn splits_a_segment_where_the_speaker_changes() {
        let turns = [
            Turn { start: 0.0, end: 2.6, speaker: 0 },
            Turn { start: 2.6, end: 6.0, speaker: 1 },
        ];
        let segment = Segment {
            start: 0.0,
            end: 5.0,
            text: "Ist das so? Ja, genau so ist es.".into(),
            words: words(&[
                (0.0, "Ist"), (0.5, "das"), (1.0, "so?"), (2.7, "Ja,"), (3.2, "genau"),
                (3.7, "so"), (4.2, "ist"), (4.6, "es."),
            ]),
            ..Segment::default()
        };
        let pieces = split_at_turns(vec![segment], &turns);
        let texts: Vec<_> = pieces.iter().map(|(s, _)| (s.speaker, s.text.as_str())).collect();
        assert_eq!(texts, [(Some(0), "Ist das so?"), (Some(1), "Ja, genau so ist es.")]);
        assert!(pieces.iter().all(|(_, from)| from.is_none()));
    }

    #[test]
    fn keeps_a_single_word_with_its_neighbor() {
        let turns = [
            Turn { start: 0.0, end: 2.0, speaker: 0 },
            Turn { start: 2.0, end: 2.5, speaker: 1 },
            Turn { start: 2.5, end: 5.0, speaker: 0 },
        ];
        let segment = Segment {
            start: 0.0,
            end: 4.0,
            text: "a b c d e f".into(),
            words: words(&[(0.0, "a"), (0.8, "b"), (1.5, "c"), (2.1, "d"), (3.0, "e"), (3.5, "f")]),
            ..Segment::default()
        };
        let pieces = split_at_turns(vec![segment], &turns);
        assert_eq!(pieces.len(), 1);
        assert_eq!(pieces[0].1, Some(0));
        assert_eq!(pieces[0].0.speaker, Some(0));
    }

    #[test]
    fn marks_two_speakers_talking_at_once() {
        // Raw speakers 0 and 2 are the same final person; 1 interrupts for a second.
        let turns = [
            Turn { start: 0.0, end: 4.0, speaker: 0 },
            Turn { start: 2.0, end: 3.0, speaker: 1 },
            Turn { start: 4.0, end: 8.0, speaker: 2 },
            Turn { start: 8.0, end: 9.0, speaker: 1 },
        ];
        let mut segments = vec![
            Segment { start: 0.0, end: 4.0, speaker: Some(0), ..Segment::default() },
            Segment { start: 4.0, end: 8.0, speaker: Some(0), ..Segment::default() },
            Segment { start: 8.0, end: 9.0, speaker: Some(1), ..Segment::default() },
        ];
        mark_overlaps(&mut segments, &[Some(0), Some(2), Some(1)], &turns);
        let overlaps: Vec<_> = segments.iter().map(|s| s.overlap).collect();
        assert_eq!(overlaps, [Some(1), None, None]);
    }

    /// Times diarization of `TRANSCRIBER_SAMPLE` and prints each progress report; run with
    /// `--ignored`.
    #[test]
    #[ignore]
    fn diarization_progress() {
        let sample = std::env::var("TRANSCRIBER_SAMPLE").unwrap();
        let audio = crate::transcribe::load_audio(std::path::Path::new(&sample)).unwrap();
        ensure_models(|_| {}).unwrap();
        let started = std::time::Instant::now();
        let turns = diarize(&audio, None, |f| println!("{:6.1}s {:.0}%", started.elapsed().as_secs_f32(), f * 100.0)).unwrap();
        let speakers = turns.iter().map(|t| t.speaker + 1).max().unwrap_or(0);
        println!("{} turns, {speakers} speakers in {:?}", turns.len(), started.elapsed());
    }
}
