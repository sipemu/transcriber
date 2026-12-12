//! What differs between Linux, Windows and macOS: starting helper programs, opening folders,
//! running the user's commands, and where ffmpeg is.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

/// A command for a helper program. On Windows it gets no console window of its own, which
/// would otherwise flash up for every ffmpeg or tar the app runs.
pub fn command(program: impl AsRef<OsStr>) -> Command {
    #[allow(unused_mut)]
    let mut command = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
}

/// A command line of the user's, run by the system's shell.
pub fn shell(line: &str) -> Command {
    if cfg!(windows) {
        let mut command = command("cmd");
        command.arg("/C").arg(line);
        command
    } else {
        let mut command = command("sh");
        command.arg("-c").arg(line);
        command
    }
}

/// Opens a folder or file with the desktop's own program for it.
pub fn open(path: &Path) {
    let program = if cfg!(windows) {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    let _ = command(program).arg(path).spawn();
}

/// ffmpeg: the one shipped beside the program if there is one, as in the Windows download,
/// else Homebrew's on macOS, whose folder an app started from the Finder does not have on
/// its path, else the one on the path.
pub fn ffmpeg() -> PathBuf {
    let name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    let beside = std::env::current_exe().ok().and_then(|exe| Some(exe.parent()?.join(name)));
    let homebrew = ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"].map(PathBuf::from);
    beside
        .into_iter()
        .chain(homebrew.into_iter().filter(|_| cfg!(target_os = "macos")))
        .find(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from(name))
}
