//! The meeting in the user's calendar: read from an iCalendar address (Google's secret iCal
//! address, a published Outlook or Nextcloud calendar) or an .ics file, the event around a
//! recording gives its title, place and the people invited.

use std::str::FromStr;

use anyhow::{Context, Result};
use chrono::{Duration, NaiveDateTime, TimeZone};

use crate::tr;

/// A calendar event at local time.
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub title: String,
    pub place: String,
    /// Names of the people invited and of the organizer, as the calendar gives them.
    pub attendees: Vec<String>,
    pub start: NaiveDateTime,
    pub end: NaiveDateTime,
}

/// The calendar's text, from a web address (webcal:// too) or a file.
pub fn load(source: &str) -> Result<String> {
    let source = source.trim();
    if source.starts_with("http://") || source.starts_with("https://") || source.starts_with("webcal://") {
        let url = source.replacen("webcal://", "https://", 1);
        let response = ureq::get(&url)
            .timeout(std::time::Duration::from_secs(20))
            .call()
            .with_context(|| tr!("Kalender nicht erreichbar", "Calendar not reachable"))?;
        Ok(response.into_string()?)
    } else {
        std::fs::read_to_string(source).with_context(|| tr!("Kalenderdatei {} nicht lesbar", "Calendar file {} not readable", source))
    }
}

/// The events that a recording starting at `at` may belong to, best first: those running at
/// that time or starting up to 30 minutes later, the one starting closest to `at` first.
pub fn around(text: &str, at: NaiveDateTime) -> Vec<Event> {
    let mut events: Vec<Event> = events(text, at - Duration::days(1), at + Duration::days(1))
        .into_iter()
        .filter(|e| e.start - Duration::minutes(30) <= at && at < e.end)
        .collect();
    events.sort_by_key(|e| (e.start - at).num_seconds().abs());
    events.dedup_by(|a, b| a.title == b.title && a.start == b.start);
    events
}

/// One property line: name, parameters and value.
struct Property {
    name: String,
    params: Vec<(String, String)>,
    value: String,
}

impl Property {
    fn param(&self, name: &str) -> Option<&str> {
        self.params.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }

    /// The line as it was, for the recurrence rules.
    fn line(&self) -> String {
        let params: String = self.params.iter().map(|(k, v)| format!(";{k}={v}")).collect();
        format!("{}{params}:{}", self.name, self.value)
    }
}

/// The lines of the calendar with continuation lines joined.
fn unfolded(text: &str) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for line in text.lines() {
        match (line.strip_prefix([' ', '\t']), lines.last_mut()) {
            (Some(rest), Some(last)) => last.push_str(rest),
            _ => lines.push(line.to_string()),
        }
    }
    lines
}

fn property(line: &str) -> Option<Property> {
    // The value starts at the first colon outside quotes.
    let mut quoted = false;
    let colon = line.char_indices().find(|&(_, c)| {
        quoted ^= c == '"';
        c == ':' && !quoted
    })?.0;
    let (head, value) = (&line[..colon], &line[colon + 1..]);
    let mut parts = head.split(';');
    let name = parts.next()?.to_ascii_uppercase();
    let params = parts
        .filter_map(|p| p.split_once('='))
        .map(|(k, v)| (k.to_ascii_uppercase(), v.trim_matches('"').to_string()))
        .collect();
    Some(Property { name, params, value: value.to_string() })
}

/// "Müller, Ben" as "Ben Müller", as directories write names; others as they are.
fn natural_order(name: &str) -> String {
    match name.split_once(", ") {
        Some((last, first)) if !last.contains(',') && !first.contains(',') && !name.contains('@') => format!("{first} {last}"),
        _ => name.to_string(),
    }
}

fn unescape(text: &str) -> String {
    text.replace("\\n", "\n").replace("\\N", "\n").replace("\\,", ",").replace("\\;", ";").replace("\\\\", "\\")
}

/// A DTSTART or DTEND at local time; `None` for whole days, which are no meetings.
fn local_time(p: &Property) -> Option<NaiveDateTime> {
    let value = p.value.trim();
    if p.param("VALUE") == Some("DATE") || value.len() < 15 {
        return None;
    }
    let naive = NaiveDateTime::parse_from_str(value.trim_end_matches('Z'), "%Y%m%dT%H%M%S").ok()?;
    if value.ends_with('Z') {
        return Some(chrono::Utc.from_utc_datetime(&naive).with_timezone(&chrono::Local).naive_local());
    }
    // Zones by name; others (Outlook's Windows names) and floating times count as local.
    match p.param("TZID").and_then(|z| chrono_tz::Tz::from_str(z).ok()) {
        Some(zone) => zone.from_local_datetime(&naive).earliest().map(|t| t.with_timezone(&chrono::Local).naive_local()),
        None => Some(naive),
    }
}

/// A DURATION such as PT1H30M, in its simple forms.
fn duration(value: &str) -> Option<Duration> {
    let rest = value.trim().strip_prefix('P')?;
    let (days, time) = rest.split_once('T').unwrap_or((rest, ""));
    let mut total = Duration::zero();
    let mut number = String::new();
    for (part, units) in [(days, "DW"), (time, "HMS")] {
        for c in part.chars() {
            if c.is_ascii_digit() {
                number.push(c);
                continue;
            }
            let n: i64 = number.parse().ok()?;
            number.clear();
            total += match (c, units) {
                ('W', _) => Duration::weeks(n),
                ('D', _) => Duration::days(n),
                ('H', "HMS") => Duration::hours(n),
                ('M', "HMS") => Duration::minutes(n),
                ('S', "HMS") => Duration::seconds(n),
                _ => return None,
            };
        }
    }
    Some(total)
}

/// The events between `from` and `to` at local time, recurring ones expanded.
fn events(text: &str, from: NaiveDateTime, to: NaiveDateTime) -> Vec<Event> {
    let lines = unfolded(text);
    let mut blocks: Vec<Vec<Property>> = Vec::new();
    let mut current: Option<Vec<Property>> = None;
    for line in &lines {
        match line.trim() {
            "BEGIN:VEVENT" => current = Some(Vec::new()),
            "END:VEVENT" => blocks.extend(current.take()),
            _ => {
                if let (Some(block), Some(p)) = (current.as_mut(), property(line)) {
                    block.push(p);
                }
            }
        }
    }
    // Moved or changed occurrences of a series replace the series' own occurrence then.
    let replaced: Vec<(String, NaiveDateTime)> = blocks
        .iter()
        .filter_map(|b| {
            let uid = b.iter().find(|p| p.name == "UID")?.value.clone();
            Some((uid, local_time(b.iter().find(|p| p.name == "RECURRENCE-ID")?)?))
        })
        .collect();
    let mut out = Vec::new();
    for block in &blocks {
        let get = |name: &str| block.iter().find(|p| p.name == name);
        if get("STATUS").is_some_and(|p| p.value.eq_ignore_ascii_case("CANCELLED")) {
            continue;
        }
        let Some(dtstart) = get("DTSTART") else { continue };
        let Some(start) = local_time(dtstart) else { continue };
        let length = get("DTEND")
            .and_then(local_time)
            .map(|end| end - start)
            .or_else(|| get("DURATION").and_then(|p| duration(&p.value)))
            .unwrap_or(Duration::hours(1));
        let title = get("SUMMARY").map(|p| unescape(&p.value)).unwrap_or_default();
        let place = get("LOCATION").map(|p| unescape(&p.value)).unwrap_or_default();
        let mut attendees: Vec<String> = block
            .iter()
            .filter(|p| p.name == "ATTENDEE" || p.name == "ORGANIZER")
            .filter_map(|p| {
                let name = p.param("CN").map(str::to_string).or_else(|| {
                    let mail = p.value.trim_start_matches("mailto:").trim_start_matches("MAILTO:");
                    mail.split('@').next().map(str::to_string)
                })?;
                Some(natural_order(name.trim())).filter(|n| !n.is_empty())
            })
            .collect();
        attendees.dedup();
        let uid = get("UID").map(|p| p.value.clone()).unwrap_or_default();
        let starts = match get("RRULE").filter(|_| get("RECURRENCE-ID").is_none()) {
            Some(_) => occurrences(block, from, to)
                .into_iter()
                .filter(|s| !replaced.iter().any(|(u, at)| *u == uid && at == s))
                .collect(),
            None => vec![start],
        };
        for start in starts.into_iter().filter(|s| *s + length >= from && *s <= to) {
            out.push(Event { title: title.clone(), place: place.clone(), attendees: attendees.clone(), start, end: start + length });
        }
    }
    out
}

/// The starts of a recurring event between `from` and `to`, at local time.
fn occurrences(block: &[Property], from: NaiveDateTime, to: NaiveDateTime) -> Vec<NaiveDateTime> {
    let rule_lines: Vec<String> = block
        .iter()
        .filter(|p| matches!(p.name.as_str(), "DTSTART" | "RRULE" | "EXDATE" | "RDATE"))
        .map(Property::line)
        .collect();
    let set = rrule::RRuleSet::from_str(&rule_lines.join("\n")).or_else(|_| {
        // A zone name rrule does not know: read the times as local.
        let floating: Vec<String> = block
            .iter()
            .filter(|p| matches!(p.name.as_str(), "DTSTART" | "RRULE"))
            .map(|p| if p.name == "RRULE" { p.line() } else { format!("DTSTART:{}", p.value.trim_end_matches('Z')) })
            .collect();
        rrule::RRuleSet::from_str(&floating.join("\n"))
    });
    let Ok(set) = set else { return Vec::new() };
    let utc = |t: NaiveDateTime| {
        let local = chrono::Local.from_local_datetime(&t).earliest().unwrap_or_else(|| chrono::Local.from_utc_datetime(&t));
        rrule::Tz::UTC.from_utc_datetime(&local.naive_utc())
    };
    set.after(utc(from)).before(utc(to))
        .all(500)
        .dates
        .into_iter()
        .map(|d| d.with_timezone(&chrono::Local).naive_local())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(text: &str) -> NaiveDateTime {
        NaiveDateTime::parse_from_str(text, "%Y-%m-%d %H:%M").unwrap()
    }

    const CALENDAR: &str = "BEGIN:VCALENDAR\r
BEGIN:VEVENT\r
UID:board\r
DTSTART;TZID=Europe/Berlin:20261211T140000\r
DTEND;TZID=Europe/Berlin:20261211T153000\r
SUMMARY:Vorstandssitzung Dezember\r
LOCATION:Vereinsheim\\, Saal 2\r
ORGANIZER;CN=Anna Schmidt:mailto:anna@example.org\r
ATTENDEE;CN=\"Müller, Ben\";ROLE=REQ-PARTICIPANT:mailto:ben@example.org\r
ATTENDEE:mailto:cara@example.org\r
END:VEVENT\r
BEGIN:VEVENT\r
UID:weekly\r
DTSTART;TZID=Europe/Berlin:20261201T090000\r
DURATION:PT30M\r
RRULE:FREQ=WEEKLY;BYDAY=TU\r
EXDATE;TZID=Europe/Berlin:20261215T090000\r
SUMMARY:Team-Runde\r
END:VEVENT\r
BEGIN:VEVENT\r
UID:weekly\r
RECURRENCE-ID;TZID=Europe/Berlin:20261208T090000\r
DTSTART;TZID=Europe/Berlin:20261208T100000\r
DTEND;TZID=Europe/Berlin:20261208T103000\r
SUMMARY:Team-Runde (verschoben)\r
END:VEVENT\r
BEGIN:VEVENT\r
UID:holiday\r
DTSTART;VALUE=DATE:20261211\r
SUMMARY:Urlaub\r
END:VEVENT\r
END:VCALENDAR\r
";

    /// The tests run in the test machine's zone; these times are in Berlin's.
    fn berlin(text: &str) -> NaiveDateTime {
        chrono_tz::Europe::Berlin
            .from_local_datetime(&at(text))
            .unwrap()
            .with_timezone(&chrono::Local)
            .naive_local()
    }

    #[test]
    fn finds_the_meeting_of_a_recording() {
        let found = around(CALENDAR, berlin("2026-12-11 14:03"));
        assert_eq!(found.len(), 1);
        let board = &found[0];
        assert_eq!(board.title, "Vorstandssitzung Dezember");
        assert_eq!(board.place, "Vereinsheim, Saal 2");
        assert_eq!(board.attendees, ["Anna Schmidt", "Ben Müller", "cara"]);
        assert_eq!((board.start, board.end), (berlin("2026-12-11 14:00"), berlin("2026-12-11 15:30")));
        // A recording begun a little early belongs to it too; one hours later does not.
        assert_eq!(around(CALENDAR, berlin("2026-12-11 13:40")).len(), 1);
        assert!(around(CALENDAR, berlin("2026-12-11 16:00")).is_empty());
    }

    #[test]
    fn expands_series_with_exceptions_and_moves() {
        assert_eq!(around(CALENDAR, berlin("2026-12-22 09:05"))[0].title, "Team-Runde");
        // Left out on the 15th, moved to ten on the 8th.
        assert!(around(CALENDAR, berlin("2026-12-15 09:05")).is_empty());
        assert!(around(CALENDAR, berlin("2026-12-08 09:05")).is_empty());
        assert_eq!(around(CALENDAR, berlin("2026-12-08 10:05"))[0].title, "Team-Runde (verschoben)");
    }

    #[test]
    fn reads_durations() {
        assert_eq!(duration("PT1H30M"), Some(Duration::minutes(90)));
        assert_eq!(duration("P1D"), Some(Duration::days(1)));
        assert_eq!(duration("PT45M"), Some(Duration::minutes(45)));
    }
}
