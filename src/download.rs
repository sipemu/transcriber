//! Downloads model files once and keeps them in the app's data directory.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use crate::tr;

/// Where models, recordings, voices, history and settings live; `TRANSCRIBER_DATA` moves it,
/// as tests do to keep out of the real history.
pub fn data_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("TRANSCRIBER_DATA") {
        return PathBuf::from(dir);
    }
    dirs::data_dir().unwrap_or_else(|| PathBuf::from(".")).join("transcriber")
}

/// The SHA256 of a file as lowercase hex, as Hugging Face, GitHub and PyPI list it.
#[cfg(test)]
pub fn file_sha256(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Downloads `url` to `target` through a `.part` file, reporting the fraction done. With
/// `sha256`, a file whose checksum differs is deleted and the download fails.
pub fn download(url: &str, target: &Path, sha256: Option<&str>, mut progress: impl FnMut(f32)) -> Result<()> {
    std::fs::create_dir_all(target.parent().context(tr!("Zielpfad ohne Ordner", "Target path without a folder"))?)?;
    let partial = target.with_extension("part");
    let response = ureq::get(url).call().with_context(|| tr!("Download von {}", "Download of {}", url))?;
    let total: Option<u64> = response.header("Content-Length").and_then(|v| v.parse().ok());
    let mut reader = response.into_reader();
    let mut file = std::io::BufWriter::new(std::fs::File::create(&partial)?);
    let mut buf = vec![0u8; 1 << 16];
    let (mut done, mut reported) = (0u64, 0u64);
    let mut hash = Sha256::new();
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        hash.update(&buf[..n]);
        done += n as u64;
        if let Some(total) = total.filter(|_| done - reported > 1 << 20) {
            reported = done;
            progress(done as f32 / total as f32);
        }
    }
    file.flush()?;
    drop(file);
    if let Some(total) = total.filter(|&t| done < t) {
        bail!("{}", tr!("Download unvollständig ({} von {} Bytes)", "Download incomplete ({} of {} bytes)", done, total));
    }
    if let Some(expected) = sha256 {
        let actual: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if actual != expected {
            let _ = std::fs::remove_file(&partial);
            bail!(
                "{}",
                tr!(
                    "Prüfsumme von {} stimmt nicht (beschädigt oder verändert); Datei verworfen",
                    "Checksum of {} does not match (damaged or changed); file discarded",
                    url
                )
            );
        }
    }
    std::fs::rename(&partial, target)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checksum of the tiny model, if downloaded, equals the one Hugging Face lists.
    #[test]
    fn hashes_like_hugging_face() {
        let tiny = data_dir().join("models").join("ggml-tiny.bin");
        if tiny.is_file() {
            let listed = crate::transcribe::MODELS.iter().find(|m| m.file == "ggml-tiny.bin").unwrap().sha256;
            assert_eq!(Some(file_sha256(&tiny).unwrap().as_str()), listed);
        }
    }
}
