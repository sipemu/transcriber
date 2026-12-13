//! Language models for summaries and translations: a local one (llama.cpp's server on the
//! graphics card) or Claude through the Anthropic API.
//!
//! The local model runs as a separate `llama-server` process: llama.cpp and whisper.cpp both
//! bring the ggml library, which clash when linked into one program.

use std::path::PathBuf;
use std::process::{Child, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};

use crate::download::{data_dir, download};
use crate::tr;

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
    /// Whether a request can start right away: Claude always, the local model once llama.cpp
    /// and the model are downloaded.
    pub fn ready(&self) -> bool {
        match self.provider {
            Provider::Local => server_path().is_file() && llm_dir().join(MODEL_FILE).is_file(),
            Provider::Claude => true,
        }
    }

    /// Sends one request with instructions and text, and returns the answer. `status` hears
    /// what is going on, such as a download on first use.
    pub fn ask(&self, system: &str, user: &str, mut status: impl FnMut(String)) -> Result<String> {
        match self.provider {
            Provider::Local => {
                use std::sync::atomic::Ordering;
                ASKING.fetch_add(1, Ordering::SeqCst);
                let answer = ensure_local(&mut status).and_then(|port| {
                    status(tr!("Sprachmodell schreibt…", "Language model is writing…").into());
                    ask_local(port, system, user)
                });
                *USED.lock().unwrap() = Some(std::time::Instant::now());
                ASKING.fetch_sub(1, Ordering::SeqCst);
                answer
            }
            Provider::Claude => {
                status(tr!("Claude schreibt…", "Claude is writing…").into());
                ask_claude(&self.api_key, system, user)
            }
        }
    }
}

fn llm_dir() -> PathBuf {
    data_dir().join("llm")
}

fn server_path() -> PathBuf {
    llm_dir().join(format!("llama-{LLAMA_BUILD}")).join(if cfg!(windows) { "llama-server.exe" } else { "llama-server" })
}

/// llama.cpp's build for this system (Vulkan, on macOS Metal), with its SHA256 from the release. The Windows
/// archive holds its files without a folder, so it is unpacked into one.
const LLAMA_ARCHIVE: (&str, &str) = if cfg!(windows) {
    ("win-vulkan-x64.zip", "71436f810fce3195ce5f90603184cc14da31f5401c60d1624ef8c723ff74a0cd")
} else if cfg!(target_os = "macos") {
    ("macos-arm64.tar.gz", "2aabc6be47f7287c30c734c6af2118a765b8e1db17bde84af3a34c134561d84b")
} else {
    ("ubuntu-vulkan-x64.tar.gz", "40233e459624654c2d05cc4e43df51c3072be4ac255e3d83e69380fe1a2708b0")
};

/// The running server and its port; it ends with the app.
static SERVER: Mutex<Option<(Child, u16)>> = Mutex::new(None);

/// When the local model last answered, and how many requests are under way.
static USED: Mutex<Option<std::time::Instant>> = Mutex::new(None);
static ASKING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Ends the local model's server when it has not answered for `idle`, which frees its memory on
/// the graphics card; the next request starts it again. Returns whether it did.
pub fn stop_if_idle(idle: Duration) -> bool {
    use std::sync::atomic::Ordering;
    if ASKING.load(Ordering::SeqCst) > 0 || USED.lock().unwrap().is_some_and(|t| t.elapsed() < idle) {
        return false;
    }
    let Ok(mut server) = SERVER.try_lock() else { return false };
    match server.take() {
        Some((mut child, _)) => {
            let _ = child.kill();
            let _ = child.wait();
            true
        }
        None => false,
    }
}

/// A port nothing listens on, from the system.
fn free_port() -> Result<u16> {
    Ok(std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}


/// Ends `child` when the app ends, even if it crashes: Windows closes the app's handle to a
/// job object then, which ends every process in it.
#[cfg(windows)]
fn end_with_app(child: &Child) {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation, SetInformationJobObject,
    };
    // SAFETY: plain Win32 calls with a zeroed structure of the right size; the job's handle
    // is kept open on purpose until the process ends.
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return;
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const _,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        AssignProcessToJobObject(job, child.as_raw_handle() as _);
    }
}

/// Ends `child` when the app ends, even if it crashes. macOS has no signal for a parent's
/// end, so a small shell waits for the app to be gone and then ends the server.
#[cfg(target_os = "macos")]
fn end_with_app(child: &Child) {
    let script = "while kill -0 \"$0\" 2>/dev/null; do sleep 2; done; kill \"$1\" 2>/dev/null";
    let _ = crate::platform::command("sh")
        .args(["-c", script, &std::process::id().to_string(), &child.id().to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

/// Downloads llama.cpp and the model on first use and starts the server unless it runs.
fn ensure_local(status: &mut impl FnMut(String)) -> Result<u16> {
    if !server_path().is_file() {
        status(tr!("llama.cpp wird geladen…", "Downloading llama.cpp…").into());
        let (kind, sha) = LLAMA_ARCHIVE;
        let archive = llm_dir().join(format!("llama-{kind}"));
        let url = format!("https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/llama-{LLAMA_BUILD}-bin-{kind}");
        download(&url, &archive, Some(sha), |_| {})?;
        let into = if cfg!(windows) { server_path().parent().unwrap().to_path_buf() } else { llm_dir() };
        let unpacked = crate::download::unpack(&archive, &into);
        let _ = std::fs::remove_file(&archive);
        if unpacked.is_err() || !server_path().is_file() {
            bail!("{}", tr!("llama.cpp konnte nicht entpackt werden", "Could not unpack llama.cpp"));
        }
    }
    let model = llm_dir().join(MODEL_FILE);
    if !model.is_file() {
        let sha = "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423";
        download(MODEL_URL, &model, Some(sha), |f| status(tr!("Sprachmodell wird geladen ({:.0} %)…", "Downloading language model ({:.0}%)…", f * 100.0)))?;
    }
    let mut server = SERVER.lock().unwrap();
    if let Some((child, port)) = server.as_mut() {
        if child.try_wait().ok().flatten().is_none() && healthy(*port) {
            return Ok(*port);
        }
    }
    let port = free_port()?;
    status(tr!("Sprachmodell startet…", "Starting language model…").into());
    let dir = server_path().parent().unwrap().to_path_buf();
    let mut command = crate::platform::command(server_path());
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
    #[cfg(target_os = "linux")]
    unsafe {
        use std::os::unix::process::CommandExt;
        command.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
            Ok(())
        });
    }
    let child = command.spawn().context(tr!("llama-server konnte nicht gestartet werden", "Could not start llama-server"))?;
    #[cfg(any(windows, target_os = "macos"))]
    end_with_app(&child);
    *server = Some((child, port));
    for _ in 0..240 {
        if healthy(port) {
            return Ok(port);
        }
        if let Some(code) = server.as_mut().and_then(|(c, _)| c.try_wait().ok().flatten()) {
            bail!("{}", tr!("llama-server hat sich beendet ({})", "llama-server exited ({})", code));
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    bail!("{}", tr!("llama-server antwortet nicht", "llama-server does not answer"))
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
        .map_err(|e| anyhow!("{}: {}", tr!("Lokales Sprachmodell", "Local language model"), http_error(e)))?
        .into_json()?;
    response["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.trim().to_string())
        .context(tr!("Lokales Sprachmodell: leere Antwort", "Local language model: empty answer"))
}

fn ask_claude(key: &str, system: &str, user: &str) -> Result<String> {
    let key = match key.trim() {
        "" => std::env::var("ANTHROPIC_API_KEY").unwrap_or_default(),
        key => key.to_string(),
    };
    if key.is_empty() {
        bail!(
            "{}",
            tr!(
                "Kein API-Key für Claude: in den Einstellungen eintragen oder ANTHROPIC_API_KEY setzen",
                "No API key for Claude: enter one in the settings or set ANTHROPIC_API_KEY"
            )
        );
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
        Some("refusal") => bail!("{}", tr!("Claude hat die Anfrage abgelehnt", "Claude declined the request")),
        Some("max_tokens") => bail!("{}", tr!("Claude: Antwort zu lang, abgebrochen", "Claude: answer too long, cut off")),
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
        bail!("{}", tr!("Claude: leere Antwort", "Claude: empty answer"));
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
                401 => tr!("API-Key ungültig", "Invalid API key").into(),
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

/// Instructions for minutes of a meeting, in the language in use.
pub fn summary_prompt() -> &'static str {
    tr!(
        "Du erstellst aus dem Transkript einer Besprechung ein \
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
Protokoll.",
        "You write minutes of a meeting from its transcript, in English, in exactly these \
sections:\n\
## Summary\n3 to 6 sentences on the occasion, the topics and the outcome.\n\
## Topics\nFor each topic discussed a heading \"### <Topic>\", below it with \"- \" the \
positions (who holds which view, with names) and last \"- Outcome: …\".\n\
## Decisions\nA list with \"- \"; what was decided.\n\
## Who does what\nA list with \"- <Name>: <Task> (by <deadline>)\", the deadline only if \
it was mentioned; ordered by person.\n\
## Open questions\nA list with \"- \": questions without an answer, decisions still \
pending, and what has to be checked first, if possible with whom.\n\
After each point put its place in the transcript as [mm:ss], always in square brackets. \
A deadline is a date or appointment mentioned in the conversation, never a timestamp. Stick to what was said and \
invent nothing; if a section has nothing, write \"- None\". Answer only with the \
minutes."
    )
}

/// How much transcript goes into one request: about 14 000 tokens for the local model, whose
/// context of 32 768 also holds the instructions and up to 8 192 tokens of answer; Claude takes
/// far more.
const PART_CHARS_LOCAL: usize = 50_000;
const PART_CHARS_CLAUDE: usize = 400_000;

/// Instructions for joining the minutes of consecutive parts of one meeting.
fn combine_prompt() -> String {
    let intro = tr!(
        "Statt eines Transkripts bekommst du die Protokolle aufeinanderfolgender Teile derselben Besprechung, getrennt durch „---“. Führe sie zu einem einzigen Protokoll zusammen: gleiche Themen, Beschlüsse und Aufgaben zusammenfassen, nichts doppelt nennen und nichts erfinden. Die Zusammenfassung beschreibt die ganze Besprechung. Übernimm die Zeitmarken in eckigen Klammern unverändert, etwa [12:34] oder [1:02:03], hinter jedem Punkt; schreibe sie nie anders.",
        "Instead of a transcript you get the minutes of consecutive parts of the same meeting, separated by \"---\". Join them into one set of minutes: merge the same topics, decisions and tasks, name nothing twice and invent nothing. The summary describes the whole meeting. Copy the timestamps in square brackets unchanged, such as [12:34] or [1:02:03], after each point; never write them differently."
    );
    format!("{intro}\n\n{}", summary_prompt())
}

/// The transcript's lines in parts of about equal length, each under `limit` characters, cut
/// between lines: a short last part gave the model too little to write minutes of.
fn parts(text: &str, limit: usize) -> Vec<String> {
    let count = text.len().div_ceil(limit).max(1);
    let target = text.len().div_ceil(count).min(limit);
    let mut parts: Vec<String> = Vec::new();
    for line in text.lines() {
        match parts.last_mut() {
            Some(part) if part.len() < target && part.len() + line.len() < limit => {
                part.push('\n');
                part.push_str(line);
            }
            _ => parts.push(line.to_string()),
        }
    }
    parts
}

/// The minutes of a transcript. A transcript too long for one request is done in parts, whose
/// minutes are then joined into one.
pub fn minutes(backend: &Backend, text: &str, mut status: impl FnMut(String)) -> Result<String> {
    let limit = match backend.provider {
        Provider::Local => PART_CHARS_LOCAL,
        Provider::Claude => PART_CHARS_CLAUDE,
    };
    if text.len() <= limit {
        return backend.ask(summary_prompt(), text, status);
    }
    let parts = parts(text, limit);
    let mut notes = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        let progress = tr!("Protokoll Teil {} von {}…", "Minutes, part {} of {}…", i + 1, parts.len());
        notes.push(backend.ask(summary_prompt(), part, |s| {
            status(if s.ends_with("schreibt…") || s.ends_with("writing…") { progress.clone() } else { s })
        })?);
    }
    let joining = tr!("Teile werden zusammengeführt…", "Joining the parts…").to_string();
    backend.ask(&combine_prompt(), &notes.join("\n\n---\n\n"), |s| {
        status(if s.ends_with("schreibt…") || s.ends_with("writing…") { joining.clone() } else { s })
    })
}

/// Instructions for translating numbered lines into `language`, named in English ("English",
/// "German", "French", "Spanish", "Italian", "Polish").
pub fn translation_prompt(language: &str) -> String {
    let german = match language {
        "English" => "Englische",
        "German" => "Deutsche",
        "French" => "Französische",
        "Spanish" => "Spanische",
        "Italian" => "Italienische",
        "Polish" => "Polnische",
        other => other,
    };
    if !crate::lang::english() {
        return format!(
            "Übersetze die nummerierten Zeilen ins {german}. Antworte mit genau einer Zeile je \
             Eingabezeile in der Form „<Nummer>: <Übersetzung>“, mit denselben Nummern und ohne \
             weiteren Text. Übersetze sinngemäß und natürlich; Namen bleiben unverändert."
        );
    }
    format!(
        "Translate the numbered lines into {language}. Answer with exactly one line per input \
         line in the form \"<number>: <translation>\", with the same numbers and no other \
         text. Translate the meaning naturally; names stay unchanged."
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

    /// Writes the minutes of the transcript in `TRANSCRIBER_TEXT` with the local model, in parts
    /// if it is long; run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn minutes_of_a_long_meeting() {
        let text = std::fs::read_to_string(std::env::var("TRANSCRIBER_TEXT").unwrap()).unwrap();
        let backend = Backend { provider: Provider::Local, api_key: String::new() };
        let started = std::time::Instant::now();
        let minutes = minutes(&backend, &text, |s| println!("{:6.1}s {s}", started.elapsed().as_secs_f32())).unwrap();
        println!("{} parts, {:.0} s\n\n{minutes}", parts(&text, PART_CHARS_LOCAL).len(), started.elapsed().as_secs_f32());
        assert!(minutes.contains("##"));
    }

    #[test]
    fn cuts_long_transcripts_between_lines() {
        let text = (0..10).map(|i| format!("[00:{i:02}] Anna: {}", "x".repeat(20))).collect::<Vec<_>>().join("\n");
        let p = parts(&text, 100);
        assert!(p.len() > 1 && p.iter().all(|part| part.len() < 100));
        assert_eq!(p.join("\n"), text);
        // Parts of about equal length rather than a full one and a small rest.
        let lines = vec!["y".repeat(9); 14].join("\n");
        let lengths: Vec<usize> = parts(&lines, 100).iter().map(String::len).collect();
        assert!(lengths.iter().max().unwrap() - lengths.iter().min().unwrap() <= 20, "{lengths:?}");
    }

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
        let answer = backend.ask(&translation_prompt("English"), &lines.join("\n"), |_| {}).unwrap();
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
        let summary = backend.ask(summary_prompt(), &text, |s| println!("{s}")).unwrap();
        println!("{summary}\n-- {:?}", started.elapsed());
    }
}

/// Instructions for suggesting what a misheard word may have been, in the language in use.
pub fn alternatives_prompt() -> &'static str {
    tr!(
        "Im Satz aus einem Gesprächstranskript wurde das Wort in \
»…« vermutlich falsch erkannt. Nenne bis zu vier Wörter oder Namen, die ähnlich klingen und in \
den Satz passen, das wahrscheinlichste zuerst; berücksichtige die genannten Fachbegriffe. \
Antworte nur mit den Wörtern, eines je Zeile, ohne Nummern oder Erklärungen.",
        "In the sentence from a conversation transcript, the word in »…« was probably misheard. \
Name up to four words or names that sound similar and fit the sentence, the most likely first; \
take the given terms into account. Answer only with the words, one per line, without numbers or \
explanations."
    )
}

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

pub(crate) fn edit_distance(a: &str, b: &str) -> usize {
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
        let answer = backend.ask(alternatives_prompt(), question, |_| {}).unwrap();
        println!("{answer}");
        assert!(!answer.trim().is_empty());
    }
}
