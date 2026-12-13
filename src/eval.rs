//! The benchmark: transcribes conversations whose words and speakers are known and measures the
//! word error rate (WER), the diarization error rate (DER), the speaker count and the time.
//! The conversations come from `eval/voxpopuli_meetings.py`: `<name>.wav` with `<name>.json`.
//!
//! ```sh
//! LD_LIBRARY_PATH=target/release TRANSCRIBER_BENCH=eval/data/voxpopuli \
//!   ./build.sh test benchmark -- --ignored --nocapture
//! ```
//!
//! `TRANSCRIBER_MODEL` picks the Whisper model (default large-v3-turbo q5), `TRANSCRIBER_FIXED`
//! gives the pipeline the true speaker count, `TRANSCRIBER_BENCH_OUT` also writes the table to a
//! file.

use std::path::Path;

use serde::Deserialize;

use crate::transcribe::Segment;

/// One utterance of the reference.
#[derive(Deserialize)]
pub struct Utterance {
    pub start: f32,
    pub end: f32,
    pub speaker: String,
    pub text: String,
}

/// Lower-case words without punctuation, for comparing texts.
fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| w.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_lowercase())
        .filter(|w| !w.is_empty())
        .collect()
}

/// Word error rate: substitutions, insertions and deletions over the reference's words.
pub fn wer(reference: &str, hypothesis: &str) -> f32 {
    let (r, h) = (words(reference), words(hypothesis));
    let mut row: Vec<usize> = (0..=h.len()).collect();
    for (i, rw) in r.iter().enumerate() {
        let mut previous = row[0];
        row[0] = i + 1;
        for (j, hw) in h.iter().enumerate() {
            let next = (row[j + 1] + 1).min(row[j] + 1).min(previous + usize::from(rw != hw));
            previous = row[j + 1];
            row[j + 1] = next;
        }
    }
    row[h.len()] as f32 / r.len().max(1) as f32
}

/// Diarization error rate on 10 ms frames: missed speech, false alarms and confusion over the
/// reference's speech, with the hypothesis' speakers mapped to the reference's in the best way.
pub fn der(reference: &[Utterance], hypothesis: &[Segment]) -> f32 {
    let frame = |t: f32| (t * 100.0).round().max(0.0) as usize;
    let length = reference.iter().map(|u| frame(u.end)).chain(hypothesis.iter().map(|s| frame(s.end))).max().unwrap_or(0);
    let mut names: Vec<&str> = Vec::new();
    let mut truth: Vec<Option<usize>> = vec![None; length];
    for u in reference {
        let id = names.iter().position(|n| *n == u.speaker).unwrap_or_else(|| {
            names.push(&u.speaker);
            names.len() - 1
        });
        truth[frame(u.start)..frame(u.end).min(length)].fill(Some(id));
    }
    let mut guess: Vec<Option<usize>> = vec![None; length];
    for s in hypothesis {
        if let Some(sp) = s.speaker {
            guess[frame(s.start)..frame(s.end).min(length)].fill(Some(sp));
        }
    }
    let hyp_speakers = hypothesis.iter().filter_map(|s| s.speaker).max().map_or(0, |m| m + 1);
    // Frames each pair of reference and hypothesis speaker share.
    let mut shared = vec![vec![0usize; hyp_speakers]; names.len()];
    let (mut missed, mut false_alarm, mut speech) = (0, 0, 0);
    for (t, g) in truth.iter().zip(&guess) {
        match (t, g) {
            (Some(t), Some(g)) => shared[*t][*g] += 1,
            (Some(_), None) => missed += 1,
            (None, Some(_)) => false_alarm += 1,
            (None, None) => {}
        }
        speech += usize::from(t.is_some());
    }
    let overlapping: usize = shared.iter().flatten().sum();
    let confusion = overlapping - best_matching(&shared);
    (missed + false_alarm + confusion) as f32 / speech.max(1) as f32
}

/// The most frames a one-to-one mapping of reference to hypothesis speakers gets right.
fn best_matching(shared: &[Vec<usize>]) -> usize {
    fn go(shared: &[Vec<usize>], row: usize, used: &mut Vec<bool>) -> usize {
        if row == shared.len() {
            return 0;
        }
        // The reference speaker may also go unmatched.
        let mut best = go(shared, row + 1, used);
        for col in 0..used.len() {
            if !used[col] {
                used[col] = true;
                best = best.max(shared[row][col] + go(shared, row + 1, used));
                used[col] = false;
            }
        }
        best
    }
    let columns = shared.first().map_or(0, Vec::len);
    go(shared, 0, &mut vec![false; columns])
}

/// The language of the conversations, `TRANSCRIBER_LANGUAGE` (German by default).
pub fn language() -> &'static str {
    match std::env::var("TRANSCRIBER_LANGUAGE").as_deref() {
        Ok("en") => "en",
        _ => "de",
    }
}

/// Reads a conversation's reference.
pub fn reference(wav: &Path) -> anyhow::Result<Vec<Utterance>> {
    Ok(serde_json::from_slice(&std::fs::read(wav.with_extension("json"))?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utterance(start: f32, end: f32, speaker: &str, text: &str) -> Utterance {
        Utterance { start, end, speaker: speaker.into(), text: text.into() }
    }

    fn segment(start: f32, end: f32, speaker: usize) -> Segment {
        Segment { start, end, speaker: Some(speaker), ..Segment::default() }
    }

    #[test]
    fn counts_word_errors() {
        assert_eq!(wer("Guten Morgen, alle zusammen.", "guten morgen alle zusammen"), 0.0);
        assert_eq!(wer("eins zwei drei vier", "eins drei vier fünf"), 0.5);
    }

    #[test]
    fn counts_speaker_errors_under_the_best_mapping() {
        let reference = [utterance(0.0, 10.0, "a", ""), utterance(10.0, 20.0, "b", "")];
        // Speaker numbers swapped: no error.
        assert_eq!(der(&reference, &[segment(0.0, 10.0, 1), segment(10.0, 20.0, 0)]), 0.0);
        // Half of b given to a: a quarter of the speech confused.
        assert!((der(&reference, &[segment(0.0, 15.0, 0), segment(15.0, 20.0, 1)]) - 0.25).abs() < 1e-3);
        // Nothing found: all missed.
        assert_eq!(der(&reference, &[]), 1.0);
    }

    /// Writes each conversation's sentences to `TRANSCRIBER_EMBEDDINGS/<name>.json`: time,
    /// the pipeline's speaker, the true speaker and the voice embedding, for trying speaker
    /// models outside the app. Run with `--ignored`.
    #[test]
    #[ignore]
    fn export_embeddings() {
        use crate::pipeline::{Settings, Speakers, run};
        use crate::transcribe::{Decode, Engine, MODELS};
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let dir = std::env::var("TRANSCRIBER_BENCH").expect("TRANSCRIBER_BENCH");
        let out = std::path::PathBuf::from(std::env::var("TRANSCRIBER_EMBEDDINGS").expect("TRANSCRIBER_EMBEDDINGS"));
        std::fs::create_dir_all(&out).unwrap();
        let model = *MODELS.iter().find(|m| m.file == "ggml-large-v3-turbo-q5_0.bin").unwrap();
        let engine = Engine::default();
        for wav in std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "wav")) {
            let reference = reference(&wav).unwrap();
            let decode = Decode { language: Some(language()), skip_silence: true, ..Decode::default() };
            let t = run(&wav, Settings { model, decode, speakers: Speakers::Auto }, &engine, &Arc::new(AtomicBool::new(false)), |_| {}).unwrap();
            let rows: Vec<serde_json::Value> = t
                .segments
                .iter()
                .zip(&t.embeddings)
                .map(|(s, e)| {
                    let truth = reference
                        .iter()
                        .map(|u| (u.end.min(s.end) - u.start.max(s.start), u.speaker.clone()))
                        .filter(|(o, _)| *o > 0.0)
                        .max_by(|a, b| a.0.total_cmp(&b.0))
                        .map(|(_, sp)| sp);
                    serde_json::json!({"start": s.start, "end": s.end, "pipeline": s.speaker, "truth": truth, "embedding": e})
                })
                .collect();
            let name = wav.file_stem().unwrap().to_string_lossy().to_string();
            std::fs::write(out.join(format!("{name}.json")), serde_json::to_vec(&rows).unwrap()).unwrap();
            println!("{name}: {} sentences, {} speakers found", rows.len(), t.speakers);
        }
    }

    /// Writes `TRANSCRIBER_PAIRS` (CSV) for calibrating the voice similarity with credentia:
    /// the pipeline's sentences of every conversation in `TRANSCRIBER_BENCH`, each given its true
    /// speaker by overlap with the reference. Rows of kind `assign` compare a sentence with each
    /// speaker's mean voice without it; rows of kind `merge` compare half of a speaker's sentences
    /// with half of each speaker's. Run with `--ignored`.
    #[test]
    #[ignore]
    fn export_pairs() {
        use crate::pipeline::{Settings, Speakers, run};
        use crate::speakers::centroids;
        use crate::transcribe::{Decode, Engine, MODELS};
        use std::fmt::Write as _;
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let dir = std::env::var("TRANSCRIBER_BENCH").expect("TRANSCRIBER_BENCH");
        let model = *MODELS.iter().find(|m| m.file == "ggml-large-v3-turbo-q5_0.bin").unwrap();
        let engine = Engine::default();
        let mut csv = String::from("conversation,kind,sim,same,seconds\n");
        let mut wavs: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "wav")).collect();
        wavs.sort();
        for wav in &wavs {
            let name = wav.file_stem().unwrap().to_string_lossy().to_string();
            let reference = reference(wav).unwrap();
            let decode = Decode { language: Some(language()), skip_silence: true, ..Decode::default() };
            let t = run(wav, Settings { model, decode, speakers: Speakers::Auto }, &engine, &Arc::new(AtomicBool::new(false)), |_| {}).unwrap();
            // The true speaker of each sentence: the reference's with the most overlap.
            let mut names: Vec<&str> = Vec::new();
            let mut segments = t.segments.clone();
            for s in segments.iter_mut() {
                let best = reference
                    .iter()
                    .map(|u| (u.end.min(s.end) - u.start.max(s.start), u.speaker.as_str()))
                    .filter(|(o, _)| *o > 0.0)
                    .max_by(|a, b| a.0.total_cmp(&b.0));
                s.speaker = best.map(|(_, sp)| names.iter().position(|n| *n == sp).unwrap_or_else(|| {
                    names.push(sp);
                    names.len() - 1
                }));
            }
            let n = names.len();
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
            for (i, (s, e)) in segments.iter().zip(&t.embeddings).enumerate() {
                let (Some(e), Some(own)) = (e, s.speaker) else { continue };
                let mut without = segments.clone();
                without[i].speaker = None;
                for (k, c) in centroids(&without, &t.embeddings, n).iter().enumerate() {
                    if let Some(c) = c {
                        let _ = writeln!(csv, "{name},assign,{:.4},{},{:.2}", dot(e, c), u8::from(k == own), s.end - s.start);
                    }
                }
            }
            // Halves: alternate sentences of each speaker.
            let mut half = segments.clone();
            let mut count = vec![0usize; n];
            for s in half.iter_mut() {
                if let Some(sp) = s.speaker {
                    s.speaker = Some(2 * sp + count[sp] % 2);
                    count[sp] += 1;
                }
            }
            let c = centroids(&half, &t.embeddings, 2 * n);
            for a in 0..2 * n {
                for b in a + 1..2 * n {
                    if let (Some(ca), Some(cb)) = (&c[a], &c[b]) {
                        let _ = writeln!(csv, "{name},merge,{:.4},{},0", dot(ca, cb), u8::from(a / 2 == b / 2));
                    }
                }
            }
            println!("{name}: {} sentences, {n} speakers", segments.len());
        }
        std::fs::write(std::env::var("TRANSCRIBER_PAIRS").expect("TRANSCRIBER_PAIRS"), csv).unwrap();
    }

    /// Runs the pipeline on every conversation in `TRANSCRIBER_BENCH` and prints a table; run
    /// with `--ignored`.
    #[test]
    #[ignore]
    fn benchmark() {
        use crate::pipeline::{Settings, Speakers, run};
        use crate::transcribe::{Decode, Engine, MODELS};
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let dir = std::env::var("TRANSCRIBER_BENCH").expect("TRANSCRIBER_BENCH");
        let file = std::env::var("TRANSCRIBER_MODEL").unwrap_or("ggml-large-v3-turbo-q5_0.bin".into());
        let model = *MODELS.iter().find(|m| m.file == file).expect("model");
        let fixed = std::env::var("TRANSCRIBER_FIXED").is_ok();
        let engine = Engine::default();
        let mut wavs: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "wav")).collect();
        wavs.sort();
        let mut table = format!(
            "model {}, speakers {}\n\n| Conversation | Minutes | WER | DER | Speakers (true) | Seconds |\n|---|---|---|---|---|---|\n",
            model.file,
            if fixed { "fixed" } else { "automatic" }
        );
        let (mut total_wer, mut with_text, mut total_der, mut right, mut seconds_all) = (0.0, 0, 0.0, 0, 0.0);
        for wav in &wavs {
            let reference = reference(wav).unwrap();
            let truth = reference.iter().map(|u| u.speaker.as_str()).collect::<std::collections::BTreeSet<_>>().len();
            let speakers = if fixed { Speakers::Count(truth as u32) } else { Speakers::Auto };
            let decode = Decode { language: Some(language()), skip_silence: true, ..Decode::default() };
            let started = std::time::Instant::now();
            let transcript = run(wav, Settings { model, decode, speakers }, &engine, &Arc::new(AtomicBool::new(false)), |_| {}).unwrap();
            let seconds = started.elapsed().as_secs_f32();
            let said: String = reference.iter().map(|u| u.text.as_str()).collect::<Vec<_>>().join(" ");
            let heard: String = transcript.segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ");
            let (w, d) = (wer(&said, &heard), der(&reference, &transcript.segments));
            let minutes = reference.last().map_or(0.0, |u| u.end) / 60.0;
            if !said.trim().is_empty() {
                total_wer += w;
                with_text += 1;
            }
            total_der += d;
            right += usize::from(transcript.speakers == truth);
            seconds_all += seconds;
            let name = wav.file_stem().unwrap().to_string_lossy();
            // A reference without words (AMI's) has no word error rate.
            let w_text = if said.trim().is_empty() { "–".to_string() } else { format!("{:.1} %", w * 100.0) };
            table += &format!(
                "| {name} | {minutes:.1} | {w_text} | {:.1} % | {} ({truth}) | {seconds:.0} |\n",
                d * 100.0,
                transcript.speakers
            );
            println!("{name}: WER {:.1} %, DER {:.1} %, {} of {truth} speakers, {seconds:.0} s", w * 100.0, d * 100.0, transcript.speakers);
        }
        let n = wavs.len().max(1) as f32;
        let mean_wer = if with_text == 0 { "–".to_string() } else { format!("**{:.1} %**", total_wer / with_text as f32 * 100.0) };
        table += &format!(
            "| **Mean** | | {mean_wer} | **{:.1} %** | {right} of {} right | {seconds_all:.0} |\n",
            total_der / n * 100.0,
            wavs.len()
        );
        println!("\n{table}");
        if let Ok(out) = std::env::var("TRANSCRIBER_BENCH_OUT") {
            std::fs::write(out, &table).unwrap();
        }
    }
}
