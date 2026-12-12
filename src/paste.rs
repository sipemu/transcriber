//! Pastes into whatever window has the keyboard by pressing Ctrl+V on a virtual keyboard
//! (Linux uinput). Works on Wayland and X11 alike and needs no extra program; the desktop
//! session usually grants the logged-in user access to /dev/uinput.

use std::fs::OpenOptions;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use crate::tr;

const UI_SET_EVBIT: libc::c_ulong = 0x4004_5564;
const UI_SET_KEYBIT: libc::c_ulong = 0x4004_5565;
const UI_DEV_SETUP: libc::c_ulong = 0x405c_5503;
const UI_DEV_CREATE: libc::c_ulong = 0x5501;
const UI_DEV_DESTROY: libc::c_ulong = 0x5502;
const EV_SYN: u16 = 0;
const EV_KEY: u16 = 1;
const KEY_LEFTCTRL: u16 = 29;
const KEY_V: u16 = 47;

/// `struct uinput_setup` from linux/uinput.h.
#[repr(C)]
struct Setup {
    bustype: u16,
    vendor: u16,
    product: u16,
    version: u16,
    name: [u8; 80],
    ff_effects_max: u32,
}

/// `struct input_event` on 64-bit Linux.
#[repr(C)]
struct Event {
    seconds: i64,
    microseconds: i64,
    kind: u16,
    code: u16,
    value: i32,
}

/// Presses and releases Ctrl+V once.
pub fn ctrl_v() -> Result<()> {
    let mut device = OpenOptions::new()
        .write(true)
        .open("/dev/uinput")
        .context(tr!("Kein Zugriff auf /dev/uinput; der Text liegt in der Zwischenablage", "No access to /dev/uinput; the text is on the clipboard"))?;
    let fd = device.as_raw_fd();
    let mut name = [0u8; 80];
    name[..15].copy_from_slice(b"transcriber-kbd");
    let setup = Setup { bustype: 0x06, vendor: 0x1, product: 0x1, version: 1, name, ff_effects_max: 0 };
    // SAFETY: the requests and structures follow linux/uinput.h; `fd` stays open meanwhile.
    unsafe {
        if libc::ioctl(fd, UI_SET_EVBIT, EV_KEY as libc::c_int) < 0
            || libc::ioctl(fd, UI_SET_KEYBIT, KEY_LEFTCTRL as libc::c_int) < 0
            || libc::ioctl(fd, UI_SET_KEYBIT, KEY_V as libc::c_int) < 0
            || libc::ioctl(fd, UI_DEV_SETUP, &setup as *const Setup) < 0
            || libc::ioctl(fd, UI_DEV_CREATE) < 0
        {
            bail!("{}", tr!("Virtuelle Tastatur konnte nicht angelegt werden", "Could not create the virtual keyboard"));
        }
    }
    // The compositor needs a moment to take the new keyboard in.
    std::thread::sleep(Duration::from_millis(250));
    let mut send = |kind: u16, code: u16, value: i32| -> Result<()> {
        let event = Event { seconds: 0, microseconds: 0, kind, code, value };
        // SAFETY: `Event` is plain data with the kernel's layout.
        let bytes = unsafe {
            std::slice::from_raw_parts(&event as *const Event as *const u8, std::mem::size_of::<Event>())
        };
        device.write_all(bytes)?;
        Ok(())
    };
    for (code, value) in [(KEY_LEFTCTRL, 1), (KEY_V, 1), (KEY_V, 0), (KEY_LEFTCTRL, 0)] {
        send(EV_KEY, code, value)?;
        send(EV_SYN, 0, 0)?;
        std::thread::sleep(Duration::from_millis(15));
    }
    std::thread::sleep(Duration::from_millis(100));
    // SAFETY: as above.
    unsafe { libc::ioctl(fd, UI_DEV_DESTROY) };
    Ok(())
}

/// Runs the user's command with the dictated text on its input and returns what it prints;
/// the text stays as it was if the command fails.
pub fn rewrite(command: &str, text: &str) -> String {
    let command = command.trim();
    if command.is_empty() {
        return text.to_string();
    }
    let run = || -> Result<String> {
        let mut child = std::process::Command::new("sh")
            .arg("-c")
            .arg(command)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()?;
        child.stdin.take().context("stdin")?.write_all(text.as_bytes())?;
        let output = child.wait_with_output()?;
        if !output.status.success() {
            bail!("{}", tr!("{} endete mit {}", "{} ended with {}", command, output.status));
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    };
    match run() {
        Ok(out) if !out.is_empty() => out,
        Ok(_) => text.to_string(),
        Err(e) => {
            crate::log::line(format_args!("Nachbearbeitung fehlgeschlagen: {e:#}"));
            text.to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_through_a_command() {
        assert_eq!(rewrite("tr a-z A-Z", "hallo welt"), "HALLO WELT");
        assert_eq!(rewrite("", "bleibt"), "bleibt");
        assert_eq!(rewrite("exit 3", "bleibt auch"), "bleibt auch");
    }

    #[test]
    fn has_the_kernel_layouts() {
        assert_eq!(std::mem::size_of::<Setup>(), 92);
        assert_eq!(std::mem::size_of::<Event>(), 24);
    }
}
