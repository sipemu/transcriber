//! Downloads model files once and keeps them in the app's data directory.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

/// Where models, recordings, voices, history and settings live; `TRANSCRIBER_DATA` moves it,
/// as tests do to keep out of the real history.
pub fn data_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("TRANSCRIBER_DATA") {
        return PathBuf::from(dir);
    }
    dirs::data_dir().unwrap_or_else(|| PathBuf::from(".")).join("transcriber")
}

/// Downloads `url` to `target` through a `.part` file, reporting the fraction done.
pub fn download(url: &str, target: &Path, mut progress: impl FnMut(f32)) -> Result<()> {
    std::fs::create_dir_all(target.parent().context("Zielpfad ohne Ordner")?)?;
    let partial = target.with_extension("part");
    let response = ureq::get(url).call().with_context(|| format!("Download von {url}"))?;
    let total: Option<u64> = response.header("Content-Length").and_then(|v| v.parse().ok());
    let mut reader = response.into_reader();
    let mut file = std::io::BufWriter::new(std::fs::File::create(&partial)?);
    let mut buf = vec![0u8; 1 << 16];
    let (mut done, mut reported) = (0u64, 0u64);
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        done += n as u64;
        if let Some(total) = total.filter(|_| done - reported > 1 << 20) {
            reported = done;
            progress(done as f32 / total as f32);
        }
    }
    file.flush()?;
    drop(file);
    if let Some(total) = total.filter(|&t| done < t) {
        bail!("Download unvollständig ({done} von {total} Bytes)");
    }
    std::fs::rename(&partial, target)?;
    Ok(())
}
