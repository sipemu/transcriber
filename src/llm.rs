//! Language models for summaries and translations: a local one (llama.cpp's server on the
//! graphics card) or Claude through the Anthropic API.
//!
//! The local model runs as a separate `llama-server` process: llama.cpp and whisper.cpp both
//! bring the ggml library, which clash when linked into one program.

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};

use crate::download::{data_dir, download};

const LLAMA_BUILD: &str = "b13171";
const MODEL_FILE: &str = "qwen2.5-7b-instruct-q4_k_m.gguf";
const MODEL_URL: &str =
    "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf";
/// About the size of the download, for the first-use notice.
pub const LOCAL_DOWNLOAD_GB: f32 = 4.8;
/// Context of the local model in tokens: an hour of talk is about 15,000.
const CONTEXT: u32 = 32_768;

const CLAUDE_MODEL: &str = "claude-opus-5";

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum Provider {
    Local,
    Claude,
}

/// Which model to ask, and the API key for Claude.
#[derive(Clone, Debug)]
pub struct Backend {
    pub provider: Provider,
    /// The Anthropic API key; empty means `ANTHROPIC_API_KEY`.
    pub api_key: String,
}

impl Backend {
    /// Sends one request with instructions and text, and returns the answer. `status` hears
    /// what is going on, such as a download on first use.
    pub fn ask(&self, system: &str, user: &str, mut status: impl FnMut(String)) -> Result<String> {
        match self.provider {
            Provider::Local => {
                let port = ensure_local(&mut status)?;
                status("Sprachmodell schreibt…".into());
                ask_local(port, system, user)
            }
            Provider::Claude => {
                status("Claude schreibt…".into());
                ask_claude(&self.api_key, system, user)
            }
        }
    }
}

fn llm_dir() -> PathBuf {
    data_dir().join("llm")
}

fn server_path() -> PathBuf {
    llm_dir().join(format!("llama-{LLAMA_BUILD}")).join("llama-server")
}

/// The running server and its port; it ends with the app.
static SERVER: Mutex<Option<(Child, u16)>> = Mutex::new(None);

/// A port nothing listens on, from the system.
fn free_port() -> Result<u16> {
    Ok(std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}


/// Downloads llama.cpp and the model on first use and starts the server unless it runs.
fn ensure_local(status: &mut impl FnMut(String)) -> Result<u16> {
    if !server_path().is_file() {
        status("llama.cpp wird geladen…".into());
        let archive = llm_dir().join("llama.tar.gz");
        let url = format!(
            "https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/llama-{LLAMA_BUILD}-bin-ubuntu-vulkan-x64.tar.gz"
        );
        let sha = "40233e459624654c2d05cc4e43df51c3072be4ac255e3d83e69380fe1a2708b0";
        download(&url, &archive, Some(sha), |_| {})?;
        let ok = Command::new("tar").arg("xzf").arg(&archive).arg("-C").arg(llm_dir()).status()?.success();
        let _ = std::fs::remove_file(&archive);
        if !ok || !server_path().is_file() {
            bail!("llama.cpp konnte nicht entpackt werden");
        }
    }
    let model = llm_dir().join(MODEL_FILE);
    if !model.is_file() {
        let sha = "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423";
        download(MODEL_URL, &model, Some(sha), |f| status(format!("Sprachmodell wird geladen ({:.0} %)…", f * 100.0)))?;
    }
    let mut server = SERVER.lock().unwrap();
    if let Some((child, port)) = server.as_mut() {
        if child.try_wait().ok().flatten().is_none() && healthy(*port) {
            return Ok(*port);
        }
    }
    let port = free_port()?;
    status("Sprachmodell startet…".into());
    let dir = server_path().parent().unwrap().to_path_buf();
    let mut command = Command::new(server_path());
    command
        .args(["-m"])
        .arg(&model)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .args(["-c", &CONTEXT.to_string(), "-ngl", "99", "-fa", "on"])
        // A quantized cache leaves room on the card for Whisper.
        .args(["-ctk", "q8_0", "-ctv", "q8_0"])
        .env("LD_LIBRARY_PATH", &dir)
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // SAFETY: prctl only asks the kernel to end the server when the app ends.
    unsafe {
        use std::os::unix::process::CommandExt;
        command.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
            Ok(())
        });
    }
    *server = Some((command.spawn().context("llama-server konnte nicht gestartet werden")?, port));
    for _ in 0..240 {
        if healthy(port) {
            return Ok(port);
        }
        if let Some(code) = server.as_mut().and_then(|(c, _)| c.try_wait().ok().flatten()) {
            bail!("llama-server hat sich beendet ({code})");
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    bail!("llama-server antwortet nicht")
}

/// Whether llama-server answers on `port` and has its model loaded.
fn healthy(port: u16) -> bool {
    ureq::get(&format!("http://127.0.0.1:{port}/health"))
        .timeout(Duration::from_secs(2))
        .call()
        .ok()
        .and_then(|r| r.into_json::<Value>().ok())
        .is_some_and(|v| v["status"] == "ok")
}

fn ask_local(port: u16, system: &str, user: &str) -> Result<String> {
    let body = json!({
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.3,
        "max_tokens": 8192,
    });
    let response: Value = ureq::post(&format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .send_json(body)
        .map_err(|e| anyhow!("Lokales Sprachmodell: {}", http_error(e)))?
        .into_json()?;
    response["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.trim().to_string())
        .context("Lokales Sprachmodell: leere Antwort")
}

fn ask_claude(key: &str, system: &str, user: &str) -> Result<String> {
    let key = match key.trim() {
        "" => std::env::var("ANTHROPIC_API_KEY").unwrap_or_default(),
        key => key.to_string(),
    };
    if key.is_empty() {
        bail!("Kein API-Key für Claude: in den Einstellungen eintragen oder ANTHROPIC_API_KEY setzen");
    }
    let body = json!({
        "model": CLAUDE_MODEL,
        "max_tokens": 16000,
        // A request Claude declines is run again on a fallback model.
        "fallbacks": "default",
        "system": system,
        "messages": [{"role": "user", "content": user}],
    });
    // Overloaded and rate-limited requests are worth a second and third try.
    let mut wait = Duration::from_secs(2);
    for attempt in 0..3 {
        let result = ureq::post("https://api.anthropic.com/v1/messages")
            .set("x-api-key", &key)
            .set("anthropic-version", "2023-06-01")
            .set("anthropic-beta", "server-side-fallback-2026-07-01")
            .set("content-type", "application/json")
            .send_json(body.clone());
        match result {
            Ok(response) => return claude_text(&response.into_json()?),
            Err(ureq::Error::Status(code, response)) if (code == 429 || code >= 500) && attempt < 2 => {
                let retry = response.header("retry-after").and_then(|s| s.parse().ok()).map(Duration::from_secs);
                std::thread::sleep(retry.unwrap_or(wait));
                wait *= 2;
            }
            Err(e) => bail!("Claude: {}", http_error(e)),
        }
    }
    unreachable!("the last attempt returns")
}

/// The text of a Messages API response, or why there is none.
fn claude_text(response: &Value) -> Result<String> {
    match response["stop_reason"].as_str() {
        Some("refusal") => bail!("Claude hat die Anfrage abgelehnt"),
        Some("max_tokens") => bail!("Claude: Antwort zu lang, abgebrochen"),
        _ => {}
    }
    let text: Vec<&str> = response["content"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|b| b["type"] == "text")
        .filter_map(|b| b["text"].as_str())
        .collect();
    if text.is_empty() {
        bail!("Claude: leere Antwort");
    }
    Ok(text.join("").trim().to_string())
}

/// An HTTP error with the message from the body when it has one.
fn http_error(error: ureq::Error) -> String {
    match error {
        ureq::Error::Status(code, response) => {
            let message = response
                .into_json::<Value>()
                .ok()
                .and_then(|v| v["error"]["message"].as_str().map(str::to_string))
                .unwrap_or_default();
            match code {
                401 => "API-Key ungültig".into(),
                _ => format!("HTTP {code} {message}"),
            }
        }
        ureq::Error::Transport(t) => t.to_string(),
    }
}

/// The transcript as lines "[mm:ss] Name: text", the form the prompts refer to.
pub fn transcript_text(doc: &crate::doc::Doc) -> String {
    doc.paragraphs()
        .iter()
        .map(|p| {
            let who = p.speaker.map(|sp| format!("{}: ", doc.name(sp))).unwrap_or_default();
            format!("[{}] {who}{}", crate::transcribe::clock(p.start), doc.text_of(p))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub const SUMMARY_PROMPT: &str = "Du erstellst aus dem Transkript einer Besprechung ein \
Protokoll auf Deutsch, in genau diesen Abschnitten:\n\
## Zusammenfassung\n3 bis 6 Sätze zu Anlass, Themen und Ergebnis.\n\
## Themen\nJe besprochenes Thema eine Überschrift „### <Thema>“, darunter mit „- “ die \
Standpunkte (wer vertritt was, mit Namen) und zuletzt „- Ergebnis: …“.\n\
## Beschlüsse\nEine Liste mit „- “; was entschieden wurde.\n\
## Wer macht was\nEine Liste mit „- <Name>: <Aufgabe> (bis <Frist>)“, die Frist nur, wenn \
sie genannt wurde; nach Personen geordnet.\n\
## Offen und zu klären\nEine Liste mit „- “: Fragen ohne Antwort, Entscheidungen, die \
noch ausstehen, und was erst geprüft werden muss, möglichst mit wem.\n\
Setze hinter jeden Punkt die Stelle im Transkript als [mm:ss], immer in eckigen Klammern. \
Eine Frist ist ein Datum oder Termin, der im Gespräch genannt wird, nie eine Zeitmarke. Halte dich an das Gesagte und \
erfinde nichts; fehlt etwas für einen Abschnitt, schreibe „- Keine“. Antworte nur mit dem \
Protokoll.";

/// Instructions for translating numbered lines into `language`.
pub fn translation_prompt(language: &str) -> String {
    format!(
        "Übersetze die nummerierten Zeilen ins {language}. Antworte mit genau einer Zeile je \
         Eingabezeile in der Form „<Nummer>: <Übersetzung>“, mit denselben Nummern und ohne \
         weiteren Text. Übersetze sinngemäß und natürlich; Namen bleiben unverändert."
    )
}

/// Reads "<n>: text" lines back, by number.
pub fn parse_numbered(answer: &str) -> Vec<(usize, String)> {
    answer
        .lines()
        .filter_map(|line| {
            let (n, text) = line.trim().split_once(':')?;
            Some((n.trim().trim_start_matches(['[', '(']).trim_end_matches([']', ')']).parse().ok()?, text.trim().to_string()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_numbered_lines() {
        let answer = "1: Good morning.\n2: Yes: two questions.\nnoise\n[3]: Fine.";
        assert_eq!(
            parse_numbered(answer),
            [(1, "Good morning.".into()), (2, "Yes: two questions.".into()), (3, "Fine.".into())]
        );
    }

    #[test]
    fn reads_claude_text_and_refusals() {
        let ok = json!({"stop_reason": "end_turn", "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": " Hallo "}]});
        assert_eq!(claude_text(&ok).unwrap(), "Hallo");
        let refused = json!({"stop_reason": "refusal", "content": []});
        assert!(claude_text(&refused).is_err());
    }

    /// Translates the first lines of `TRANSCRIBER_TEXT` with the local model; run with `--ignored`.
    #[test]
    #[ignore]
    fn translates_locally() {
        let text = std::fs::read_to_string(std::env::var("TRANSCRIBER_TEXT").unwrap()).unwrap();
        let lines: Vec<String> = text.lines().take(12).enumerate().map(|(i, l)| format!("{}: {}", i + 1, l.split_once("] ").map_or(l, |x| x.1))).collect();
        let backend = Backend { provider: Provider::Local, api_key: String::new() };
        let answer = backend.ask(&translation_prompt("Englische"), &lines.join("\n"), |_| {}).unwrap();
        let parsed = parse_numbered(&answer);
        for (n, t) in &parsed {
            println!("{n}: {t}");
        }
        assert_eq!(parsed.len(), lines.len());
    }

    /// Summarizes `TRANSCRIBER_TEXT` (a text file) with the local model; run with `--ignored`.
    #[test]
    #[ignore]
    fn summarizes_locally() {
        let text = std::fs::read_to_string(std::env::var("TRANSCRIBER_TEXT").unwrap()).unwrap();
        let backend = Backend { provider: Provider::Local, api_key: String::new() };
        let started = std::time::Instant::now();
        let summary = backend.ask(SUMMARY_PROMPT, &text, |s| println!("{s}")).unwrap();
        println!("{summary}\n-- {:?}", started.elapsed());
    }
}

/// Instructions for suggesting what a misheard word may have been.
pub const ALTERNATIVES_PROMPT: &str = "Im Satz aus einem Gesprächstranskript wurde das Wort in \
»…« vermutlich falsch erkannt. Nenne bis zu vier Wörter oder Namen, die ähnlich klingen und in \
den Satz passen, das wahrscheinlichste zuerst; berücksichtige die genannten Fachbegriffe. \
Antworte nur mit den Wörtern, eines je Zeile, ohne Nummern oder Erklärungen.";

/// The terms of a vocabulary list that are spelled much like `word`, closest first.
pub fn similar_terms(word: &str, terms: &str) -> Vec<String> {
    let word = word.trim_end_matches(['.', ',', '?', '!', ':', ';']).to_lowercase();
    let mut close: Vec<(usize, String)> = terms
        .split([',', ';', '\n'])
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .filter_map(|t| {
            let d = edit_distance(&word, &t.to_lowercase());
            // Within about a third of the letters.
            (d * 3 <= word.chars().count().max(t.chars().count()) && d > 0).then(|| (d, t.to_string()))
        })
        .collect();
    close.sort();
    close.into_iter().map(|(_, t)| t).collect()
}

fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut previous = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let next = (row[j + 1] + 1).min(row[j] + 1).min(previous + usize::from(ca != *cb));
            previous = row[j + 1];
            row[j + 1] = next;
        }
    }
    row[b.len()]
}

#[cfg(test)]
mod similar_tests {
    #[test]
    fn finds_terms_spelled_alike() {
        let terms = "Kubernetes, Müller, ISO 27001";
        assert_eq!(super::similar_terms("Kubanetes.", terms), ["Kubernetes"]);
        assert_eq!(super::similar_terms("Miller", terms), ["Müller"]);
        assert!(super::similar_terms("Haus", terms).is_empty());
    }
}

#[cfg(test)]
mod alternatives_tests {
    use super::*;

    /// Asks the local model for alternatives to a misheard word; run with `--ignored`.
    #[test]
    #[ignore]
    fn suggests_alternatives_locally() {
        let backend = Backend { provider: Provider::Local, api_key: String::new() };
        let question = "Satz: Er ist seit 14 auf der ökologischen Liste.\nFraglich: »ökologischen«\nFachbegriffe: Ehrenamtsliste, DLV-Silber";
        let answer = backend.ask(ALTERNATIVES_PROMPT, question, |_| {}).unwrap();
        println!("{answer}");
        assert!(!answer.trim().is_empty());
    }
}
