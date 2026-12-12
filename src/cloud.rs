//! Puts a meeting into the cloud folder: a folder per meeting with the minutes as a Word file,
//! the recording, and the transcript as Markdown and as the app's JSON. The cloud folder is any
//! folder a sync client keeps in step with the cloud (rclone mount, Nextcloud, kio-gdrive).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::doc::Doc;
use crate::tr;

/// What goes into a meeting's folder, made on the UI thread and written by a worker, since a
/// cloud folder can be slow.
pub struct Bundle {
    /// The folder of an earlier time, to update it rather than start a second one.
    earlier: Option<PathBuf>,
    name: String,
    files: Vec<(&'static str, Vec<u8>)>,
    audio: Option<PathBuf>,
}

pub fn bundle(doc: &Doc, marked: bool) -> Result<Bundle> {
    let audio = doc.source.is_file().then(|| doc.source.clone());
    Ok(Bundle {
        earlier: doc.stored.clone(),
        name: folder_name(doc),
        files: vec![
            (tr!("Protokoll.docx", "Minutes.docx"), crate::export::docx_bytes(doc, marked)?),
            (tr!("Transkript.md", "Transcript.md"), doc.export_marked("md", marked).into_bytes()),
            (tr!("Transkript.json", "Transcript.json"), serde_json::to_vec_pretty(doc)?),
        ],
        audio,
    })
}

/// "2026-12-11 1400 Abteilungssitzung": the start, or when the transcript was made, and the title.
fn folder_name(doc: &Doc) -> String {
    let when = doc
        .began()
        .map(|t| t.format("%Y-%m-%d %H%M").to_string())
        .unwrap_or_else(|| doc.id.get(..10).unwrap_or(&doc.id).to_string());
    let title: String = doc
        .title()
        .chars()
        .map(|c| if c == '/' || c == '\\' || c.is_control() { '-' } else { c })
        .collect();
    format!("{when} {}", title.trim().trim_start_matches('.'))
}

/// Writes the bundle into `root` and returns the meeting's folder. A folder from an earlier time
/// is updated in place if it is still there; the recording is copied only when it differs.
pub fn store(bundle: Bundle, root: &Path) -> Result<PathBuf> {
    anyhow::ensure!(
        root.is_dir(),
        "{}",
        tr!("Der Cloud-Ordner {} ist nicht da", "The cloud folder {} is not there", root.display())
    );
    let folder = bundle
        .earlier
        .filter(|f| f.parent() == Some(root) && f.is_dir())
        .unwrap_or_else(|| root.join(&bundle.name));
    std::fs::create_dir_all(&folder).with_context(|| tr!("{} anlegen", "Creating {}", folder.display()))?;
    for (name, bytes) in bundle.files {
        std::fs::write(folder.join(name), bytes).with_context(|| tr!("{} schreiben", "Writing {}", name))?;
    }
    if let Some(audio) = bundle.audio {
        let extension = audio.extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_default();
        let target = folder.join(tr!("Aufnahme", "Recording")).with_extension(extension);
        let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).ok();
        if size(&target) != size(&audio) {
            std::fs::copy(&audio, &target).context(tr!("Aufnahme kopieren", "Copying the recording"))?;
        }
    }
    Ok(folder)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn puts_minutes_recording_and_transcript_into_a_folder() {
        let dir = std::env::temp_dir().join(format!("transcriber-cloud-{}", std::process::id()));
        let root = dir.join("cloud");
        std::fs::create_dir_all(&root).unwrap();
        let audio = dir.join("aufnahme-2026-12-11-140000.ogg");
        std::fs::write(&audio, b"audio").unwrap();
        let mut doc = Doc { id: "2026-12-11-151500".into(), source: audio, duration: 60.0, finished: true, ..Doc::default() };
        doc.details.title = "Sitzung 1/2".into();

        let folder = store(bundle(&doc, false).unwrap(), &root).unwrap();
        assert_eq!(folder, root.join("2026-12-11 1400 Sitzung 1-2"));
        for name in ["Protokoll.docx", "Transkript.md", "Transkript.json", "Aufnahme.ogg"] {
            assert!(folder.join(name).is_file(), "{name} fehlt");
        }

        // Renamed later, it still goes into the same folder.
        doc.stored = Some(folder.clone());
        doc.details.title = "Sitzung Dezember".into();
        assert_eq!(store(bundle(&doc, false).unwrap(), &root).unwrap(), folder);
        let _ = std::fs::remove_dir_all(dir);
    }
}
