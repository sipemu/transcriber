//! A plain debug log in the data folder: jobs, errors and crashes with their time, for finding
//! out what went wrong after the fact.

use std::io::Write as _;

pub fn path() -> std::path::PathBuf {
    crate::download::data_dir().join("transcriber.log")
}

/// Appends a line with the time; logging never fails the app.
pub fn line(message: impl std::fmt::Display) {
    let _ = std::fs::create_dir_all(crate::download::data_dir());
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path()) {
        let _ = writeln!(file, "{} {message}", chrono::Local::now().format("%Y-%m-%d %H:%M:%S"));
    }
}

/// Writes panics to the log before the usual message.
pub fn catch_panics() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        line(format_args!("Absturz: {info}"));
        previous(info);
    }));
}

#[cfg(test)]
mod tests {
    /// Writes into a log of its own folder; run with `--ignored` (it moves the data folder).
    #[test]
    #[ignore]
    fn appends_lines() {
        let dir = std::env::temp_dir().join("transcriber-log-test");
        let _ = std::fs::remove_dir_all(&dir);
        // SAFETY: no other thread reads the environment yet.
        unsafe { std::env::set_var("TRANSCRIBER_DATA", &dir) };
        super::line("eins");
        super::line(format_args!("zwei {}", 2));
        let text = std::fs::read_to_string(super::path()).unwrap();
        assert!(text.lines().count() == 2 && text.contains("zwei 2"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
