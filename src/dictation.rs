//! What happens to dictated text before it is pasted: filler words out, terms from the list
//! spelled right, optionally rewritten by the language model after a template, then the
//! user's own command. Each dictation is kept in a short history.

use serde::{Deserialize, Serialize};

use crate::download::data_dir;
use crate::tr;

/// The dictation settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Options {
    pub remove_fillers: bool,
    /// Filler words of one's own, separated by commas; empty means the built-in ones.
    pub filler_words: String,
    /// Words close to a term of the list become that term.
    pub correct_terms: bool,
    /// The language model's template: "" for none, or one of `TEMPLATES`, or "custom".
    pub template: String,
    /// The instructions of the template "custom".
    pub custom_prompt: String,
    /// Put back what the clipboard held before, after pasting.
    pub restore_clipboard: bool,
    pub append_space: bool,
    /// Press Enter after pasting, to send a chat message for example.
    pub press_enter: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            remove_fillers: true,
            filler_words: String::new(),
            correct_terms: true,
            template: String::new(),
            custom_prompt: String::new(),
            restore_clipboard: true,
            append_space: false,
            press_enter: false,
        }
    }
}

/// Filler words in German and English. "er" is left out: in German it is a word.
const FILLERS: [&str; 13] = ["äh", "ähm", "öh", "öhm", "hm", "hmm", "mhm", "uh", "uhm", "um", "umm", "erm", "mm"];

/// `text` without filler words, and without the comma that often follows one.
pub fn remove_fillers(text: &str, own: &str) -> String {
    let own: Vec<String> = own.split(',').map(|w| w.trim().to_lowercase()).filter(|w| !w.is_empty()).collect();
    let is_filler = |word: &str| {
        let bare = word.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
        if own.is_empty() { FILLERS.contains(&bare.as_str()) } else { own.contains(&bare) }
    };
    let mut out: Vec<String> = Vec::new();
    let mut capitalize = true;
    for word in text.split_whitespace() {
        if is_filler(word) {
            // A sentence ending on the filler still ends there.
            if word.ends_with(['.', '?', '!']) {
                if let Some(last) = out.last_mut() {
                    last.push(word.chars().last().unwrap());
                }
                capitalize = true;
            }
            continue;
        }
        let mut word = word.to_string();
        if capitalize && out.last().is_none_or(|w| w.ends_with(['.', '?', '!'])) {
            let mut chars = word.chars();
            if let Some(first) = chars.next() {
                word = first.to_uppercase().chain(chars).collect();
            }
        }
        capitalize = false;
        out.push(word);
    }
    out.join(" ")
}

/// `text` with each word that is a near miss of a single-word term replaced by the term, as
/// Whisper often writes a name almost right. Short words are left alone: too many look alike.
pub fn correct_terms(text: &str, terms: &str) -> String {
    let terms: Vec<&str> = terms
        .split([',', ';', '\n'])
        .map(str::trim)
        .filter(|t| !t.is_empty() && !t.contains(' '))
        .collect();
    if terms.is_empty() {
        return text.to_string();
    }
    text.split(' ')
        .map(|word| {
            let start = word.find(|c: char| c.is_alphanumeric()).unwrap_or(word.len());
            let end = word.rfind(|c: char| c.is_alphanumeric()).map_or(start, |i| i + word[i..].chars().next().unwrap().len_utf8());
            let core = &word[start..end];
            let letters = core.chars().count();
            if letters < 5 || terms.iter().any(|t| t.eq_ignore_ascii_case(core) || *t == core) {
                return word.to_string();
            }
            let best = terms
                .iter()
                .map(|t| (crate::llm::edit_distance(&core.to_lowercase(), &t.to_lowercase()), *t))
                .filter(|(d, t)| *d > 0 && *d * 4 <= letters.max(t.chars().count()))
                .min_by_key(|(d, _)| *d);
            match best {
                Some((_, term)) => format!("{}{}{}", &word[..start], term, &word[end..]),
                None => word.to_string(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// The built-in templates for the language model: key, name.
pub fn templates() -> [(&'static str, &'static str); 5] {
    [
        ("", tr!("Keine", "None")),
        ("clean", tr!("Aufräumen", "Clean up")),
        ("email", tr!("Als E-Mail", "As an email")),
        ("list", tr!("Als Stichpunkte", "As bullet points")),
        ("custom", tr!("Eigene Anweisung", "Own instructions")),
    ]
}

/// The instructions for a template, or `None` for no rewriting.
pub fn prompt(options: &Options) -> Option<String> {
    let common = tr!(
        "Du bekommst diktierten Text. Antworte nur mit dem überarbeiteten Text, ohne Einleitung, in derselben Sprache. Erfinde nichts dazu.",
        "You get dictated text. Answer only with the revised text, without any introduction, in the same language. Add nothing that was not said."
    );
    let task = match options.template.as_str() {
        "clean" => tr!(
            "Korrigiere Rechtschreibung, Zeichensetzung und Grammatik, entferne Wiederholungen und Versprecher, und lass Wortwahl und Sinn sonst unverändert.",
            "Fix spelling, punctuation and grammar, remove repetitions and slips, and otherwise keep the wording and meaning."
        )
        .to_string(),
        "email" => tr!(
            "Mach daraus eine kurze, höfliche E-Mail mit Anrede und Gruß; der Inhalt bleibt, wie er gesagt wurde.",
            "Turn it into a short, polite email with a greeting and a sign-off; the content stays as it was said."
        )
        .to_string(),
        "list" => tr!(
            "Fasse den Inhalt als knappe Stichpunkte zusammen, jeder mit „- “ am Anfang.",
            "Summarize the content as short bullet points, each starting with \"- \"."
        )
        .to_string(),
        "custom" if !options.custom_prompt.trim().is_empty() => options.custom_prompt.trim().to_string(),
        _ => return None,
    };
    Some(format!("{common}\n{task}"))
}

/// One dictation, as it was heard and as it was pasted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    /// When it was dictated, as "2026-12-12 18:30".
    pub time: String,
    pub heard: String,
    pub text: String,
}

/// How many dictations the history keeps.
const KEPT: usize = 100;

fn history_path() -> std::path::PathBuf {
    data_dir().join("diktate.json")
}

/// The dictations, newest first.
pub fn history() -> Vec<Entry> {
    std::fs::read(history_path()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

/// Adds a dictation to the front of the history.
pub fn remember(heard: &str, text: &str) -> anyhow::Result<()> {
    let mut entries = history();
    let time = chrono::Local::now().format("%Y-%m-%d %H:%M").to_string();
    entries.insert(0, Entry { time, heard: heard.to_string(), text: text.to_string() });
    entries.truncate(KEPT);
    std::fs::create_dir_all(data_dir())?;
    std::fs::write(history_path(), serde_json::to_vec(&entries)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_filler_words_and_their_commas() {
        assert_eq!(remove_fillers("Ähm, ich glaube, äh, das passt.", ""), "Ich glaube, das passt.");
        assert_eq!(remove_fillers("So um I think hmm.", ""), "So I think.");
        assert_eq!(remove_fillers("Er kommt morgen.", ""), "Er kommt morgen.");
        assert_eq!(remove_fillers("Also quasi fertig.", "also, quasi"), "Fertig.");
    }

    #[test]
    fn spells_near_misses_like_the_terms() {
        let terms = "Kubernetes, Müller, ISO 27001";
        assert_eq!(correct_terms("Wir nutzen Kubanetes, sagt Möller.", terms), "Wir nutzen Kubernetes, sagt Müller.");
        assert_eq!(correct_terms("Das Kubernetes-Cluster", terms), "Das Kubernetes-Cluster");
        assert_eq!(correct_terms("Kubernetis.", terms), "Kubernetes.");
        // Short words stay: "Müllr" is too short to be sure.
        assert_eq!(correct_terms("Haus Maus", terms), "Haus Maus");
    }

    #[test]
    fn templates_have_instructions_except_none() {
        let mut options = Options::default();
        assert!(prompt(&options).is_none());
        for key in ["clean", "email", "list"] {
            options.template = key.into();
            assert!(prompt(&options).is_some());
        }
        options.template = "custom".into();
        assert!(prompt(&options).is_none());
        options.custom_prompt = "Schreib wie ein Pirat.".into();
        assert!(prompt(&options).unwrap().ends_with("Schreib wie ein Pirat."));
    }
}
