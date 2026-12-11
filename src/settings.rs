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
    pub speakers: Speakers,
    pub vocabulary: String,
    pub skip_silence: bool,
    /// "system", "light" or "dark".
    pub appearance: String,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            model: String::new(),
            language: "de".into(),
            speakers: Speakers::Auto,
            vocabulary: String::new(),
            skip_silence: true,
            appearance: "system".into(),
        }
    }
}

fn path() -> std::path::PathBuf {
    data_dir().join("einstellungen.json")
}

/// The saved settings, or the defaults if there are none or they cannot be read.
pub fn load() -> Settings {
    std::fs::read_to_string(path())
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

pub fn save(settings: &Settings) -> anyhow::Result<()> {
    std::fs::create_dir_all(data_dir())?;
    std::fs::write(path(), serde_json::to_string_pretty(settings)?)?;
    Ok(())
}
