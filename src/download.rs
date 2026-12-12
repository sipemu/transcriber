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
    // The local data folder: ~/.local/share on Linux, %LOCALAPPDATA% on Windows, where the
    // gigabytes of models stay out of a roaming profile.
    dirs::data_local_dir().unwrap_or_else(|| PathBuf::from(".")).join("transcriber")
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

/// Unpacks a `.tar.bz2`, `.tar.gz` or `.zip` archive into `into`, by its name. Done here
/// rather than by `tar`, which on Windows reads no bzip2.
pub fn unpack(archive: &Path, into: &Path) -> Result<()> {
    std::fs::create_dir_all(into)?;
    let name = archive.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    let file = std::fs::File::open(archive)?;
    let failed = || tr!("{} konnte nicht entpackt werden", "Could not unpack {}", name);
    if name.ends_with(".zip") {
        zip::ZipArchive::new(file)?.extract(into).with_context(failed)?;
    } else if name.ends_with(".tar.bz2") {
        tar::Archive::new(bzip2::read::BzDecoder::new(file)).unpack(into).with_context(failed)?;
    } else if name.ends_with(".tar.gz") {
        tar::Archive::new(flate2::read::GzDecoder::new(file)).unpack(into).with_context(failed)?;
    } else {
        bail!("{}", failed());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpacks_tar_bz2_tar_gz_and_zip() {
        use std::io::Write as _;
        let dir = std::env::temp_dir().join(format!("transcriber-unpack-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tar_of = |w: Box<dyn std::io::Write>| {
            let mut tar = tar::Builder::new(w);
            let mut header = tar::Header::new_gnu();
            header.set_size(5);
            header.set_mode(0o644);
            header.set_cksum();
            tar.append_data(&mut header, "model/tokens.txt", &b"hallo"[..]).unwrap();
            tar.into_inner().unwrap().flush().unwrap();
        };
        let bz2 = dir.join("a.tar.bz2");
        tar_of(Box::new(bzip2::write::BzEncoder::new(std::fs::File::create(&bz2).unwrap(), bzip2::Compression::fast())));
        let gz = dir.join("b.tar.gz");
        tar_of(Box::new(flate2::write::GzEncoder::new(std::fs::File::create(&gz).unwrap(), flate2::Compression::fast())));
        let zip_path = dir.join("c.zip");
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&zip_path).unwrap());
        zip.start_file("model/tokens.txt", zip::write::SimpleFileOptions::default()).unwrap();
        zip.write_all(b"hallo").unwrap();
        zip.finish().unwrap();
        for (archive, into) in [(bz2, "x"), (gz, "y"), (zip_path, "z")] {
            unpack(&archive, &dir.join(into)).unwrap();
            assert_eq!(std::fs::read(dir.join(into).join("model").join("tokens.txt")).unwrap(), b"hallo");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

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
