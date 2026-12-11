//! Word and PDF exports in the layout of minutes: title, date, length, participants with their
//! share of the talk, the summary if there is one, then the transcript by speaker.

use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::doc::Doc;
use crate::transcribe::clock;

/// Where the PDF looks for a font family with regular, bold, italic and bold italic files.
const FONT_DIRS: [(&str, &str); 2] =
    [("/usr/share/fonts/noto", "NotoSans"), ("/usr/share/fonts/TTF", "DejaVuSans")];

/// The minutes' header lines: date, length and participants.
fn header(doc: &Doc) -> Vec<String> {
    let mut lines = Vec::new();
    if let Ok(made) = chrono::NaiveDateTime::parse_from_str(&doc.id, "%Y-%m-%d-%H%M%S") {
        lines.push(format!("Datum: {}", made.format("%d.%m.%Y %H:%M")));
    }
    lines.push(format!("Dauer: {}", clock(doc.duration)));
    lines.extend(doc.details.lines());
    let stats = doc.statistics();
    if !stats.is_empty() {
        let people: Vec<String> = stats
            .iter()
            .enumerate()
            .map(|(i, s)| format!("{} ({:.0} %)", doc.name(i), s.share * 100.0))
            .collect();
        lines.push(format!("Teilnehmende: {}", people.join(", ")));
    }
    lines
}

/// Each paragraph as its time, its speaker if known, and its text.
fn paragraphs(doc: &Doc) -> Vec<(String, Option<String>, String)> {
    doc.paragraphs()
        .iter()
        .map(|p| (clock(p.start), p.speaker.map(|sp| doc.name(sp).to_string()), doc.text_of(p)))
        .collect()
}

pub fn docx(doc: &Doc, path: &Path, marked: bool) -> Result<()> {
    use docx_rs::{Docx, Paragraph, Run};
    let heading = |text: &str, size: usize| Paragraph::new().add_run(Run::new().add_text(text).bold().size(size));
    let mut file = Docx::new().add_paragraph(heading(&doc.title(), 36));
    for line in header(doc) {
        file = file.add_paragraph(Paragraph::new().add_run(Run::new().add_text(line).color("555555")));
    }
    if let Some(summary) = doc.summary.as_deref().filter(|s| !s.trim().is_empty()) {
        file = file.add_paragraph(heading("Zusammenfassung", 28));
        for line in summary.lines().filter(|l| !l.trim().is_empty()) {
            file = file.add_paragraph(Paragraph::new().add_run(Run::new().add_text(line.trim())));
        }
    }
    file = file.add_paragraph(heading("Transkript", 28));
    if marked {
        let note = Run::new().add_text("Gelb hinterlegt: nicht sicher erkannte Wörter.").italic().color("777777");
        file = file.add_paragraph(Paragraph::new().add_run(note));
    }
    for (p, (time, speaker, text)) in doc.paragraphs().iter().zip(paragraphs(doc)) {
        let mut head = Paragraph::new().add_run(Run::new().add_text(format!("{time}  ")).color("777777"));
        if let Some(speaker) = speaker {
            head = head.add_run(Run::new().add_text(speaker).bold());
        }
        if let Some(note) = doc.paragraph_notes(p).filter(|_| marked) {
            head = head.add_run(Run::new().add_text(format!("  ({note})")).italic().color("B45309"));
        }
        let mut body = Paragraph::new();
        if marked {
            for (i, (word, unsure)) in doc.marked_words(p).into_iter().enumerate() {
                if i > 0 && !word.starts_with(['.', ',', '?', '!', ':', ';']) {
                    body = body.add_run(Run::new().add_text(" "));
                }
                let run = Run::new().add_text(word);
                body = body.add_run(if unsure { run.highlight("yellow") } else { run });
            }
        } else {
            body = body.add_run(Run::new().add_text(text));
        }
        file = file.add_paragraph(head).add_paragraph(body);
    }
    let out = std::fs::File::create(path)?;
    file.build().pack(out).context("Word-Datei konnte nicht geschrieben werden")?;
    Ok(())
}

pub fn pdf(doc: &Doc, path: &Path, marked: bool) -> Result<()> {
    use genpdf::{Element as _, elements, fonts, style};
    let Some(family) = FONT_DIRS
        .iter()
        .find_map(|(dir, name)| fonts::from_files(dir, name, None).ok())
    else {
        bail!("Keine Schrift für das PDF gefunden (Noto Sans oder DejaVu Sans)");
    };
    let mut pdf = genpdf::Document::new(family);
    pdf.set_title(doc.title());
    pdf.set_line_spacing(1.3);
    let mut decorator = genpdf::SimplePageDecorator::new();
    decorator.set_margins(18);
    pdf.set_page_decorator(decorator);

    let grey = style::Style::new().with_color(style::Color::Rgb(100, 100, 100));
    pdf.push(elements::Paragraph::new(doc.title()).styled(style::Style::new().bold().with_font_size(18)));
    pdf.push(elements::Break::new(0.5));
    for line in header(doc) {
        pdf.push(elements::Paragraph::new(line).styled(grey.with_font_size(10)));
    }
    let section = |title: &str| elements::Paragraph::new(title).styled(style::Style::new().bold().with_font_size(13));
    if let Some(summary) = doc.summary.as_deref().filter(|s| !s.trim().is_empty()) {
        pdf.push(elements::Break::new(1.0));
        pdf.push(section("Zusammenfassung"));
        for line in summary.lines().filter(|l| !l.trim().is_empty()) {
            pdf.push(elements::Paragraph::new(line.trim()));
        }
    }
    pdf.push(elements::Break::new(1.0));
    pdf.push(section("Transkript"));
    let orange = style::Style::new().with_color(style::Color::Rgb(180, 83, 9));
    if marked {
        pdf.push(elements::Paragraph::new("Orange und kursiv: nicht sicher erkannte Wörter.").styled(grey.italic().with_font_size(9)));
    }
    for (p, (time, speaker, text)) in doc.paragraphs().iter().zip(paragraphs(doc)) {
        pdf.push(elements::Break::new(0.4));
        let mut head = elements::Paragraph::default().styled_string(format!("{time}  "), grey);
        if let Some(speaker) = speaker {
            head = head.styled_string(speaker, style::Style::new().bold());
        }
        if let Some(note) = doc.paragraph_notes(p).filter(|_| marked) {
            head = head.styled_string(format!("  ({note})"), orange.italic());
        }
        pdf.push(head);
        if marked {
            let mut body = elements::Paragraph::default();
            for (i, (word, unsure)) in doc.marked_words(p).into_iter().enumerate() {
                if i > 0 && !word.starts_with(['.', ',', '?', '!', ':', ';']) {
                    body = body.string(" ");
                }
                body = if unsure { body.styled_string(word, orange.italic()) } else { body.string(word) };
            }
            pdf.push(body);
        } else {
            pdf.push(elements::Paragraph::new(text));
        }
    }
    pdf.render_to_file(path).context("PDF konnte nicht geschrieben werden")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcribe::Segment;

    fn doc() -> Doc {
        Doc {
            id: "2026-12-11-120000".into(),
            duration: 8.0,
            segments: vec![
                Segment { start: 0.0, end: 3.0, text: "Grüß Gott, wir fangen an.".into(), speaker: Some(0), ..Segment::default() },
                Segment { start: 3.0, end: 6.0, text: "Gut, ich übernehme Punkt eins.".into(), speaker: Some(1), ..Segment::default() },
            ],
            names: vec!["Anna".into(), "Ben".into()],
            summary: Some("Punkt eins übernimmt Ben.".into()),
            finished: true,
            ..Doc::default()
        }
    }

    #[test]
    fn writes_word_and_pdf() {
        let dir = std::env::temp_dir();
        let (word, pdf_path) = (dir.join("transcriber-test.docx"), dir.join("transcriber-test.pdf"));
        docx(&doc(), &word, true).unwrap();
        pdf(&doc(), &pdf_path, true).unwrap();
        assert!(std::fs::read(&word).unwrap().starts_with(b"PK"));
        assert!(std::fs::read(&pdf_path).unwrap().starts_with(b"%PDF"));
        if std::env::var("TRANSCRIBER_KEEP").is_err() {
            let _ = (std::fs::remove_file(word), std::fs::remove_file(pdf_path));
        }
    }
}
