//! The language of the interface, the exports and the language model's answers: German or
//! English. Texts are written in place with both languages, `tr!("Speichern", "Save")`.

use std::sync::atomic::{AtomicBool, Ordering};

/// German until `set` says otherwise, as in tests.
static ENGLISH: AtomicBool = AtomicBool::new(false);

pub fn english() -> bool {
    ENGLISH.load(Ordering::Relaxed)
}

/// Chooses the language from the setting: "de", "en", or "system" for the desktop's own,
/// German if it comes first there and English otherwise.
pub fn set(setting: &str) {
    let english = match setting {
        "de" => false,
        "en" => true,
        _ => !cpui::preferred_languages().first().is_some_and(|l| l.to_lowercase().starts_with("de")),
    };
    ENGLISH.store(english, Ordering::Relaxed);
}

/// The choices of the setting, each named in its own language.
pub const CHOICES: [(&str, &str); 3] = [("system", "System"), ("de", "Deutsch"), ("en", "English")];

/// The German or the English text, by the language in use; with arguments, formatted as by
/// `format!`.
#[macro_export]
macro_rules! tr {
    ($de:literal, $en:literal $(,)?) => {
        if $crate::lang::english() { $en } else { $de }
    };
    ($de:literal, $en:literal, $($arg:tt)*) => {
        if $crate::lang::english() { format!($en, $($arg)*) } else { format!($de, $($arg)*) }
    };
}

/// A date as "11.12.2026" or "11 Dec 2026".
pub fn date(t: chrono::NaiveDateTime) -> String {
    t.format(if english() { "%-d %b %Y" } else { "%d.%m.%Y" }).to_string()
}

/// The framework's own texts: buttons of alerts, the edit menu, file dialog titles.
pub fn locale() -> cpui::Locale {
    let mut locale = cpui::Locale::en();
    if english() {
        return locale;
    }
    locale.ok = "OK";
    locale.cancel = "Abbrechen";
    locale.cut = "Ausschneiden";
    locale.copy = "Kopieren";
    locale.paste = "Einfügen";
    locale.select_all = "Alles auswählen";
    locale.decrease = "Weniger";
    locale.increase = "Mehr";
    locale.clear = "Leeren";
    locale.close = "Schließen";
    locale.show_password = "Passwort zeigen";
    locale.hide_password = "Passwort verbergen";
    locale.search = "Suchen…";
    locale.no_results = "Keine Treffer";
    locale.months = [
        "Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober", "November",
        "Dezember",
    ];
    locale.weekdays = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"];
    locale.week_starts_on_sunday = false;
    locale.previous_month = "Voriger Monat";
    locale.next_month = "Nächster Monat";
    locale.twelve_hour_clock = false;
    locale.hour = "Stunde";
    locale.minute = "Minute";
    locale.open_file = "Datei öffnen";
    locale.open_folder = "Ordner wählen";
    locale.save_file = "Speichern unter";
    locale
}
