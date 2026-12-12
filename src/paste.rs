//! Pastes into whatever window has the keyboard by pressing Ctrl+V, and Enter after it if
//! asked. On Linux on a virtual
//! keyboard (uinput), which works on Wayland and X11 alike and needs no extra program; the
//! desktop session usually grants the logged-in user access to /dev/uinput. On Windows with
//! `SendInput`, on macOS with Cmd+V through System Events.

use std::io::Write;

use anyhow::{Context, Result, bail};
use crate::tr;

#[cfg(target_os = "linux")]
pub use linux::paste;
#[cfg(windows)]
pub use windows::paste;

/// Presses Cmd+V, and Return with `enter`, through System Events, which macOS allows once the
/// app has the Accessibility permission.
#[cfg(target_os = "macos")]
pub fn paste(enter: bool) -> Result<()> {
    let mut script = String::from("tell application \"System Events\"\nkeystroke \"v\" using command down\n");
    if enter {
        script.push_str("delay 0.05\nkey code 36\n");
    }
    script.push_str("end tell");
    let pressed = crate::platform::command("osascript")
        .args(["-e", &script])
        .status()
        .is_ok_and(|s| s.success());
    if !pressed {
        bail!(
            "{}",
            tr!(
                "Einfügen braucht die Freigabe unter Systemeinstellungen → Datenschutz & Sicherheit → Bedienungshilfen; der Text liegt in der Zwischenablage",
                "Pasting needs the permission under System Settings → Privacy & Security → Accessibility; the text is on the clipboard"
            )
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
pub fn paste(_enter: bool) -> Result<()> {
    bail!("{}", tr!("Einfügen geht hier nicht; der Text liegt in der Zwischenablage", "Pasting does not work here; the text is on the clipboard"))
}

#[cfg(target_os = "linux")]
mod linux {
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
    const KEY_ENTER: u16 = 28;

    /// `struct uinput_setup` from linux/uinput.h.
    #[repr(C)]
    pub(super) struct Setup {
        bustype: u16,
        vendor: u16,
        product: u16,
        version: u16,
        name: [u8; 80],
        ff_effects_max: u32,
    }

    /// `struct input_event` on 64-bit Linux.
    #[repr(C)]
    pub(super) struct Event {
        seconds: i64,
        microseconds: i64,
        kind: u16,
        code: u16,
        value: i32,
    }

    /// Presses and releases Ctrl+V once, then Enter with `enter`.
    pub fn paste(enter: bool) -> Result<()> {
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
                || libc::ioctl(fd, UI_SET_KEYBIT, KEY_ENTER as libc::c_int) < 0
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
        let mut keys = vec![(KEY_LEFTCTRL, 1), (KEY_V, 1), (KEY_V, 0), (KEY_LEFTCTRL, 0)];
        if enter {
            keys.extend([(KEY_ENTER, 1), (KEY_ENTER, 0)]);
        }
        for (code, value) in keys {
            send(EV_KEY, code, value)?;
            send(EV_SYN, 0, 0)?;
            std::thread::sleep(Duration::from_millis(15));
        }
        std::thread::sleep(Duration::from_millis(100));
        // SAFETY: as above.
        unsafe { libc::ioctl(fd, UI_DEV_DESTROY) };
        Ok(())
    }
}

#[cfg(windows)]
mod windows {
    use anyhow::{Result, bail};
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, SendInput,
    };

    use crate::tr;

    const VK_CONTROL: u16 = 0x11;
    const VK_V: u16 = 0x56;
    const VK_RETURN: u16 = 0x0D;

    /// Presses and releases Ctrl+V once, then Enter with `enter`.
    pub fn paste(enter: bool) -> Result<()> {
        let key = |vk: u16, up: bool| INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT { wVk: vk, wScan: 0, dwFlags: if up { KEYEVENTF_KEYUP } else { 0 }, time: 0, dwExtraInfo: 0 },
            },
        };
        let mut inputs = vec![key(VK_CONTROL, false), key(VK_V, false), key(VK_V, true), key(VK_CONTROL, true)];
        if enter {
            inputs.extend([key(VK_RETURN, false), key(VK_RETURN, true)]);
        }
        // SAFETY: `inputs` is an array of initialized INPUT structures of the given size.
        let sent = unsafe { SendInput(inputs.len() as u32, inputs.as_ptr(), std::mem::size_of::<INPUT>() as i32) };
        if sent as usize != inputs.len() {
            bail!("{}", tr!("Tastendruck konnte nicht gesendet werden; der Text liegt in der Zwischenablage", "Could not send the key press; the text is on the clipboard"));
        }
        Ok(())
    }
}

/// Runs the user's command with the dictated text on its input and returns what it prints;
/// the text stays as it was if the command fails.
pub fn rewrite(command: &str, text: &str) -> String {
    let command = command.trim();
    if command.is_empty() {
        return text.to_string();
    }
    let run = || -> Result<String> {
        let mut child = crate::platform::shell(command)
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
    #[cfg(unix)]
    fn rewrites_through_a_command() {
        assert_eq!(rewrite("tr a-z A-Z", "hallo welt"), "HALLO WELT");
        assert_eq!(rewrite("", "bleibt"), "bleibt");
        assert_eq!(rewrite("exit 3", "bleibt auch"), "bleibt auch");
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn has_the_kernel_layouts() {
        assert_eq!(std::mem::size_of::<linux::Setup>(), 92);
        assert_eq!(std::mem::size_of::<linux::Event>(), 24);
    }
}
