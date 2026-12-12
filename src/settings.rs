//! The choices the app remembers between starts.

use serde::{Deserialize, Serialize};

use crate::download::data_dir;
use crate::pipeline::Speakers;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// File name of the Whisper model.
    pub model: String,
    pub language: String,
    /// Language of the interface, exports and minutes: "system", "de" or "en".
    pub interface: String,
    pub speakers: Speakers,
    /// The terms of a single list, before lists were kept; read once into `vocabularies`.
    #[serde(skip_serializing)]
    pub vocabulary: String,
    /// Named lists of names and terms, such as one per customer.
    pub vocabularies: Vec<Vocabulary>,
    /// The list in use, by index.
    pub vocabulary_list: usize,
    pub skip_silence: bool,
    /// "system", "light" or "dark".
    pub appearance: String,
    /// The language model for summaries and translations.
    pub llm: crate::llm::Provider,
    /// The Anthropic API key, kept in this file; empty means `ANTHROPIC_API_KEY`.
    pub api_key: String,
    /// Run the speaker recognition on the graphics card (see `gpu.rs`).
    pub gpu_speakers: bool,
    /// A chime when a recording starts and stops.
    pub sounds: bool,
    /// Mark unsure words, uncertain speakers and overlaps in exports.
    pub export_unsure: bool,
    /// A shell command that rewrites dictated text (text on its input, result on its output).
    pub dictation_hook: String,
    /// The folder kept in step with the cloud, where "Ablegen" puts a meeting; empty if unset.
    pub cloud_dir: String,
    /// What happens to dictated text before it is pasted.
    pub dictation: crate::dictation::Options,
    /// Minutes after which unused models leave memory; 0 keeps them.
    pub unload_minutes: u32,
    /// Record the computer's own sound beside the microphone, for online meetings.
    pub system_audio: bool,
    /// An iCalendar address or .ics file whose events give a meeting's title, place and people.
    pub calendar: String,
    /// The user's name, for their own speaker in online meetings; empty for "Ich" / "Me".
    pub own_name: String,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            model: String::new(),
            language: "de".into(),
            interface: "system".into(),
            speakers: Speakers::Auto,
            vocabulary: String::new(),
            vocabularies: Vec::new(),
            vocabulary_list: 0,
            skip_silence: true,
            appearance: "system".into(),
            llm: crate::llm::Provider::Local,
            api_key: String::new(),
            gpu_speakers: false,
            sounds: true,
            dictation_hook: String::new(),
            export_unsure: true,
            cloud_dir: String::new(),
            dictation: crate::dictation::Options::default(),
            unload_minutes: 10,
            system_audio: false,
            calendar: String::new(),
            own_name: String::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Vocabulary {
    pub name: String,
    pub terms: String,
}

impl Settings {
    /// At least one list, the old single list among them, and a valid selection.
    fn normalized(mut self) -> Settings {
        if self.vocabularies.is_empty() {
            let terms = std::mem::take(&mut self.vocabulary);
            self.vocabularies.push(Vocabulary { name: crate::tr!("Allgemein", "General").into(), terms });
        }
        self.vocabulary_list = self.vocabulary_list.min(self.vocabularies.len() - 1);
        self
    }
}

fn path() -> std::path::PathBuf {
    data_dir().join("einstellungen.json")
}

/// The saved settings, or the defaults if there are none or they cannot be read.
pub fn load() -> Settings {
    std::fs::read_to_string(path())
        .ok()
        .and_then(|text| serde_json::from_str::<Settings>(&text).ok())
        .unwrap_or_default()
        .normalized()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_terms_of_the_single_list() {
        let old: Settings = serde_json::from_str(r#"{"vocabulary": "Müller, ISO 27001"}"#).unwrap();
        let s = old.normalized();
        assert_eq!(s.vocabularies, [Vocabulary { name: "Allgemein".into(), terms: "Müller, ISO 27001".into() }]);
        assert!(!serde_json::to_string(&s).unwrap().contains("\"vocabulary\""));
    }
}

pub fn save(settings: &Settings) -> anyhow::Result<()> {
    std::fs::create_dir_all(data_dir())?;
    std::fs::write(path(), serde_json::to_string_pretty(settings)?)?;
    Ok(())
}
